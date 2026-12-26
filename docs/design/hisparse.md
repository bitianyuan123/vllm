# HiSparse local KV offload architecture

Status: experimental

## The short version

There are three different jobs:

1. The normal KV cache system manages GPU block pools and tables.
2. `HiSparseCoordinator` manages logical host blocks, host-prefix identity, and
   host/GPU residency transitions.
3. `HiSparseConnector` carries residency work between scheduler and worker;
   `HiSparseConnectorWorker` coordinates transfers, while per-cache
   `HiSparseRuntime` objects own host/hot views and GPU replacement state.

Neither worker-side object allocates or frees logical blocks. HMA provides the
GPU allocation shared by the device and hot groups; it does not manage CPU
memory or KV identity.

```text
request ────► HiSparseCoordinator ── host blocks + residency policy
                    │
                    ├──► KV cache manager ── device/hot GPU leases (HMA)
                    │
                    └──► HiSparseConnector ── host bytes + copies + GPU LRU
```

## Enabling HiSparse

Set the total host memory budget on `hisparse_config`:

```bash
vllm serve DSA_MODEL --attention-config.hisparse_config.auto_total_host_mem_gib 64
```

vLLM then configures the KV connectors: `HiSparseConnector`, and with prefix
caching an `OffloadingConnector` for the indexer cache, splitting the budget
between them (see [Indexer KV offloading](#indexer-kv-offloading)). The split
depends on the model's page sizes and is reported at startup. For example, a
GLM-5.3 deployment logs 60.22 GiB for the HiSparse host pool and 3.77 GiB for
the indexer tier, so the flag above is roughly equivalent to:

```bash
vllm serve DSA_MODEL --kv-transfer-config '{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {"connectors": [
    {"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"host_pool_gib": 60.22}},
    {"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"cpu_bytes_to_use": 4048000000}}
  ]}
}'
```

The flag sizes the indexer tier by token count rather than bytes, so the two
pools always cover the same tokens. It also counts the tier's copies: one per
node when the TP ranks share it (MLA on CUDA or XPU), otherwise one per rank,
which an explicit `cpu_bytes_to_use` must include.

For P/D, keep the NIXL `--kv-transfer-config` and add the same flag; vLLM
composes its connectors with yours through `MultiConnector`:

```bash
vllm serve DSA_MODEL \
    --attention-config.hisparse_config.auto_total_host_mem_gib 64 \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
```

A `--kv-transfer-config` that already contains `HiSparseConnector` or a KV
offloading connector is used as written, without
`hisparse_config.auto_total_host_mem_gib`: set `host_pool_gib` on
`HiSparseConnector`, and add an `OffloadingConnector` with its own
`cpu_bytes_to_use` to keep prefix caching effective.

`host_pool_gib` is the usable host-cache capacity per data-parallel replica,
not a node-wide memory budget.
MLA tensor-parallel ranks hold replicated views of that logical cache, using
private per-rank backing or one shared physical allocation. QSA stores full K/V
heads in private per-rank pools, with each rank writing its own shard. Its
logical capacity counts each unique K/V head once; heads replicated when TP
exceeds the K/V head count still consume physical memory in each rank's pool.
Padding also contributes to physical allocation, not logical capacity. Physical
host memory consumption is therefore topology- and implementation-dependent. The
realized capacity may be slightly smaller because the budget is rounded down
to complete host blocks.

Startup logs report two concurrency bounds at `max_model_len`. The generic
`Maximum concurrency` line charges each request its full admission footprint,
including the in-flight window of every device group. The `HiSparse
steady-state maximum concurrency` line charges running requests that read from
host only their active tail pages, plus one request being admitted at its full
footprint. Host-pool metrics are listed in
[Metrics](../usage/metrics.md#hisparse-kv-connector-metrics).

## Nomenclature

| Term | Meaning |
| --- | --- |
| Host block / host page | A block of the separate CPU pool and the KV page it holds. The host pages are the authoritative copy of a request's sparse-attention KV. |
| Host group | The cache group whose blocks come from the host pool (`HiSparseHostManager`, `host_resident=True`). |
| Host leader | The TP rank that creates, writes and imports into a node's shared host pool (`get_hisparse_host_leader_rank`); its peers only read it. |
| Device page / device group | A request's KV page held in a GPU block, and the cache group holding those blocks (`HiSparseDeviceManager`). Hot rows are also in GPU memory but are not device pages. |
| Device pool groups | Every GPU group sharing the device pool: the indexer, device and hot groups, plus ordinary groups. |
| Indexer group | The indexer's KV (`KVCacheGroupRole.HISPARSE_INDEXER`). It stays in an ordinary prefix-cacheable GPU group; HiSparse never offloads it. |
| Hot cache | The GPU cache group, and its tensor, that holds every request's hot buffer. |
| Hot buffer / hot row | A request's fixed set of GPU blocks that hold host pages fetched for attention, and one row within it. |
| Write-back | Copying a device page to its host page. Happens eagerly, not only under memory pressure. |
| Page transfer | One tracked write-back or restore of a page, identified by its transfer ID. |
| Mirror | Copying each step's newly written KV rows to their host pages, rather than waiting to write back whole pages. |
| Host-synced | A page whose write-back (or import) has completed, so its device block can be released. |
| Publish | Registering host-synced pages in the prefix cache so later requests can hit them. |
| Resolve residency | Mapping attention's top-k positions to physical rows: device pages directly, hot rows on a hit, and host rows copied into the hot buffer on a miss (`resolve_residency`). |
| Prefill staging | Gathering a prefill's selected rows from device pages and host pages into a contiguous buffer before attention (`HiSparsePrefillStagingPlan`). |
| Group prefetch | The indexer layer resolving top-k once for every layer sharing it and queuing their host misses ahead of their attention. |
| Restore | Copying a host page back into a device page. |
| Import | KV arriving from a P/D prefill node into host pages. |
| Promote | Restoring an import's earlier pages into new device pages while the pool has room above the read-from-host watermark. |
| Import reservation | Host pages held back for an admitted import's remaining sequence, so later admissions cannot take them. |
| Pin / release | Holding or dropping a device page's allocation reference. Releasing (`BlockPool.unpin_blocks` in core) keeps the block readable until the pool evicts it. |
| Lease / free | An extra block reference a page transfer or pending publication holds (`BlockPool.touch`) so the block outlives the copy, and dropping it (`BlockPool.free_blocks`). |
| Active tail | The last `ACTIVE_TAIL_PAGES` pages of a request, which stay pinned because an in-flight step may still write them. |
| Read-from-host watermark | The free device-pool block count below which requests ask for a hot buffer, so they can read from host and release their host-synced pages (`read_from_host_watermark`). |
| GPU copy | A host-synced device page whose reference was released but whose contents stay readable until the pool evicts its block. |
| Revive | A host-prefix hit taking back a released GPU copy the pool has not yet evicted, re-pinning it instead of reading the page from host. |
| Evict | The pool handing a released block to another allocation, which destroys any GPU copy it held. |
| Residency update | The scheduler telling the worker which GPU block, if any, each of a request's pages is read from (`take_residency_updates`). The block table stays append-only. |

## DataSystem source for sparse MLA

The optional DataSystem source keeps historical KV in the pool. The worker
leases a page and gathers the selected rows into its GPU hot slots. Configure
`hisparse_source_store` under `HiSparseConnector.kv_connector_extra_config`
alongside `host_pool_gib`. The latter sets logical history capacity.
`window_bytes` bounds active SDK read/write leases on the host and must fit
the largest required page.

Set `rh2d_mode` in the same source configuration to choose the worker's read
path. The default `staged` gathers from a host lease. With `required`, the
worker needs a verified device-read provider for its CUDA allocations and fails
if it cannot deliver the selected rows directly. In joint prefix mode, the
scheduler opens a host-only session for directory lookups. Both modes use the same
publication and writeback APIs.

Start with one CUDA rank, eager execution, single-token decode and
a standalone `HiSparseConnector`. Install `hisparse-onload` and a
Yuanrong DataSystem SDK that supplies `HiSparseStore.prefix_candidate` on
both the scheduler and the worker. Example connector options for a local
reader and a separate write owner:

```json
{
  "kv_connector": "HiSparseConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "host_pool_gib": 8,
    "hisparse_source_store": {
      "local": {"host": "127.0.0.1", "port": 31501},
      "owner": {"host": "192.0.2.10", "port": 31501},
      "namespace": "mla-revision-1",
      "window_bytes": 67108864
    }
  }
}
```

Replace the endpoints and namespace for your deployment. For cross-request
prefix caching, keep `attention_config.hisparse_config.eager_host_mirror`
enabled (the default). A complete prefix includes its indexer state. Concurrent
requests with different computed bytes keep their own versions. Newly decoded
rows stay private. Set `durable` in the source configuration to require
write-through confirmation from a configured DataSystem L2 backend.
To reclaim a producer's partial uploads after a process crash, configure
`candidate_journal_dir` on persistent storage local to that producer. Once
the writer and its outstanding requests have stopped, use the same DataSystem
owner and namespace to reconcile its candidate records.

### One-shot prefill to decode handoff

For a compatible single-rank MLA producer and decoder, enable prefix caching,
eager host mirrors and the standalone joint connector on both workers. Add
`"hisparse_pd_handoff": true` next to `hisparse_source_store`. Use the same
authenticated DataSystem owner, namespace and model identity on P and D.
This experimental path excludes mapped history, speculative decoding,
multimodal inputs, adapters and resumable requests. Partial indexer blocks
require the DeepSeek V3.2 FP8 layout with 128 value bytes and 4 scale bytes
per token. Tail export zeros unused rows in both planes.

A trusted router can set the prefill request's `max_tokens` to 1 and pass
the following request field.

```json
{"kv_transfer_params": {"hisparse_pd": {"role": "prefill"}}}
```

Use the returned `kv_transfer_params` unchanged on D. The response carries
`hisparse_pd.role="decode"`, a one-time ticket and the KV length. Keep the
ticket private. Send the exact same prompt token IDs and cache salt. If the
router already emitted P's first generated token, append its ID to the D
input and reduce the remaining generation budget accordingly. For an
unchanged prompt vLLM recomputes its last token to produce logits. Do not
emit the prefill token twice. A ticket carries KV history only. Sampling
state and other request state remain the router's responsibility.

P publishes after the final prompt mirror, outstanding seals and joint
prefix publication. It reuses the verified public prefix and moves
exclusively owned immutable private objects into the offer. For shared
or cache-owned private blocks the producer creates a separate copy.
Worker counters report moved, copied and locally sealed tail bytes
separately. Existing initial public publication can also copy data.
Indexer payloads are written separately for the private portion.

D validates the prompt and layout against the immutable request root,
checks the complete set of layer roles and any local joint-prefix hit,
and binds the snapshot to its own host block IDs. D restores the indexer,
adopts the private scopes, confirms the receipt, installs the main KV
references and reports load completion. The normal coordinator can then
restore the tail and promote earlier pages. No bulk main-KV copy is needed
to populate the logical table. Subsequent misses use ordinary staged or
GPU READ capabilities. A first tail update follows the existing copy-on-write
path. Unconfirmed DMA quarantines the affected worker. Logical ownership
survives P's exit after a confirmed receipt and follows the last local
binding, including aliases.

P checks outstanding offers in one background thread every 250 ms and
attempts cancellation of unclaimed offers after 120 s. Worker shutdown
also attempts cancellation. A claimed offer requires a terminal receipt.
There is no timeout takeover or automatic recovery from decoder death.

Run the connector regression in an environment with the matching
`hisparse_onload` and DataSystem SDK. Set `HISPARSE_DS_CONFIG` only for an
isolated authenticated test namespace. Leaving it unset uses the in-process
KV fixture. The regression exercises the scheduler and worker adapters
without starting a model server.

```bash
HISPARSE_TEST_DEVICE=cpu HISPARSE_PRIVATE_TAIL_BYTES=0 \
  python -m pytest -q -rs tests/v1/kv_connector/unit/test_hisparse_external_source.py -k pd_
```

#### Admission cost and grant lifetime

On the producer, a multi-block mirror in one layer can commit the
payloads first and prepare their client READs together. P can still
read those versions during chunked prefill. The optimization applies
to client READ with materialized immutable pages. A partially writable
local tail uses the regular write protocol. Handoff retires the grants
of exclusive pages together before sealing their sources. Keep
`HISPARSE_WRITE_PIPELINE` at zero for the synchronous control or select
2 or 4 to overlap private indexer writeback. The request root becomes
visible only after all these writes have completed.

On D, the main KV references use one admission plan, with independently
releasable groups for each public prefix binding and a separate group
for the private history. These groups can share one physical grant if
they refer to the same authorized version. A temporary group holds the
indexer during restoration. D orders indexer blocks by their local
destination within each layer and uses explicit row offsets into a
bounded tensor view. This lets the issuer join an indexer READ across
public and private sources without copying the holes between blocks.

| Setting | Effect on the client READ path |
| --- | --- |
| `HISPARSE_PD_INDEX_BATCH` | At most 1–1024 indexer blocks per temporary group, default 128. The SDK byte window also bounds each group. |
| `HISPARSE_PD_GRANT_KEYS` | Limit keys per grant call, up to 1024. Defaults to the client transport batch size. |
| `HISPARSE_PD_PIPELINE=0` | Default. A single indexer group can join main KV admission. Several groups are loaded and released before admitting the full main KV set. |
| `HISPARSE_PD_PIPELINE=1` | With preauthorized client READ, start the KV plan after preparing the first indexer batch. Overlap subsequent KV chunks with indexer restoration. Wait for the plan before confirming ownership. |
| `HISPARSE_PD_LAYER_KEYS` | Size of each pipeline chunk in distinct references. This is a count limit, independent of model layer boundaries. |
| `HISPARSE_PD_JOIN_READS=0` | Disable cross-scope data transfer grouping for comparison. Authorization and visibility rules stay unchanged. |

Set `HISPARSE_PD_EXTENT_PAGES` to a maximum of 1–256 complete private
source pages per immutable object (default 1). Configure the same
`HISPARSE_PD_PUBLIC_PAGES` on P and D if only a leading part of the
prompt should be reusable. An unset limit retains all joint prefix
candidates. Zero selects a private history. The limit applies only to
P/D requests. It bounds both host prefix lookup and delayed publication.
The scheduler discounts only a write-back pin that belongs to the exact
request, page and block being transferred.

The worker writes eligible new pages together within a layer and a
scheduled chunk. Aliased pages keep their ownership and use the copy
path. D checks the directory, restores the indexer separately and points
each logical page at the corresponding offset in the original object.
Copy-on-write materializes one logical page. Removing a logical page
does not revoke the hardware grant for its siblings. Keep width 1 when
individual physical reclamation or distinct access rights are required.
The request must have enough window space for its largest object.

Both the SDK and Worker have their own RPC and capacity limits.
The number of live grants scales with the number of retained objects.
For example, 10 GiB of separate 36 KiB pages requires at least 291,272 main KV
objects, before indexer, tail padding, duplicate versions or per-port
registration charges. A 128-key limit requires at least 2,276 prepare
calls for a cold set of that size. An 8,192-entry budget cannot hold
the full set. Size for the main KV and the largest overlapping temporary
indexer group. If the initial combined reservation does not fit, D can
restore the indexer serially and retry the main KV separately. If the
main set does not fit, the request cannot run with this policy. The
implementation never publishes a partially authorized page table.

With `HISPARSE_PROFILE=1`, compare `claim_ns`, `plan_ns`,
`grant_and_index_ns`, `confirm_ns` and `install_ns` in the receiver
log. Check client counters for grant calls, registration bytes, active
grants, READ bytes and time waiting for the background job. Count the
overlap once. Report the first user-visible token separately from the
delay between the token emitted by P and the next token emitted by D.
If the router streams P's token immediately, D admission can be visible
in that gap even when it does not affect time to first token.

### External source and indexer ownership

The scheduler keeps its existing host blocks, device leases, residency
updates and hot-slot policy. A worker binds one `HiSparseSource` per layer
through `PageSourcePool`. The normal pinned path continues to use the native
resolver and gather. A logical host block in the external configuration can
refer to a private tail, a sealed object or a shared prefix page.

With prefix caching, choose one owner for the indexer.

- `joint` is the default for a standalone `HiSparseConnector`. A manifest
  covers the complete host page and its indexer group. A pending full tail
  must finish sealing before comparison against an existing manifest.
  A mismatch keeps the local version private. This is the cross-worker path.
- `offloader` requires a `MultiConnector` containing a single built-in
  `HiSparseConnector` and a single built-in `OffloadingConnector`. Both use
  `kv_both`. Use the default load policy and explicit budgets. The native
  offloader restores only the missing indexer suffix within the contiguous
  locally indexed host prefix. A lost host mapping shortens that prefix.
  No joint manifest is published or imported in this mode.
- With prefix caching disabled, the standalone source keeps private pages
  and still receives block releases. No prefix service is opened.

For example, the following split configuration uses an explicit logical
history size and an independent CPU budget for the indexer. Enable prefix
caching and eager host mirrors. Replace the endpoint and namespace before use.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 8,
          "hisparse_indexer_mode": "offloader",
          "hisparse_plan_export": "auto",
          "hisparse_device_fast_path": true,
          "hisparse_graph_mode": "eager",
          "hisparse_source_store": {
            "local": {"host": "127.0.0.1", "port": 31501},
            "namespace": "mla-local-index",
            "window_bytes": 67108864
          }
        }
      },
      {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": 1073741824}
      }
    ]
  }
}
```

### Plan export and CUDA graphs

All four `hisparse_*` policy options belong beside `hisparse_source_store`.
When the coordinator proves the whole batch resident, the device resolver
still computes physical attention indices. A device assertion checks that
the miss counts are zero. Disable `hisparse_device_fast_path` for a control run.

For other batches, `packed` copies the resolver's contiguous row and count
views into one pinned snapshot. Request affinity adds the request and state
tables before this copy. Followers share the resulting host plan within their
microbatch. `compact` keeps the device filtering path. `auto` selects packed
up to 128 KiB of metadata, then compact. Large, sparse plans can favor compact.
The threshold is a tuning parameter for experiments. Use `HISPARSE_PROFILE=1`
to inspect resolver counters. Host-mediated misses and nonempty write mirrors
still require synchronization.

External sources default to eager execution. The experimental
`hisparse_graph_mode="piecewise"` requires one CUDA rank, an unmodified
built-in MLA model with `index_topk`, no speculative decoding, no DBO,
`enforce_eager=False`, `cudagraph_mode="PIECEWISE"` and
`use_inductor_graph_partition=False`.

- For generic DeepSeek V2/V3, disable breakable graphs, use `VLLM_COMPILE`
  with the standard Dynamo splits for the indexer, MLA cache update and
  attention, and disable `fuse_attn_quant` and `fuse_rope_kvcache_cat_mla`.
- For DeepSeek V3.2, enable breakable graphs and set compilation mode to
  `NONE`. The existing eager break uses the current metadata and valid rows
  for the main KV update and mirror on each replay.

The host scheduler, network reads and publication remain outside captured
segments. Full capture and other model implementations are rejected. Validate
the effective backend and replay behavior on the target GPU before deployment.

### Mapped local pages and the remote miss queue

Two opt-in experiments use the same native residency resolver as the
standard pinned source. Both consume only the first `counts[b]` entries in
the physical source and destination rows for token `b`. Top-k selection,
HBM residency and attention indices remain under the indexer's control.

For immutable local DataSystem pages, omit the remote `owner` above and add
`"mapped_history_bytes": 33554432` beside `hisparse_source_store`. This example
allows up to 32 MiB each of live payload and page-aligned registrations.
Use `staged`, shared-memory objects, and the CUDA host registration library.
Disable private tails, pull, pipelining and extra read caches. Size the SDK
window for all bound pages plus outstanding reads and writes. Reserve space
for old and new versions during CoW. The worker rejects missing SHM, an
exhausted budget or a conflicting transport. Zero disables mapping.

1. After prefix load and CoW, the worker leases changed pages, registers
   their backing and prepares updates for one fixed GPU table per layer.
   A table row stores the CUDA address and one validity mask per 32 rows.
   A clone shares the lease until its last logical user releases the page.
2. The copy stream installs pending updates before consuming the miss plan.
   For source row `s`, the kernel loads the entry at `s // page_rows`, checks
   bit `s % page_rows`, then copies exactly one row to the strided hot block.
   The normal ready event orders attention after the copy. This decode path
   exports no plan to the CPU. Prefill, new page binding and mirror writes
   still use host control.
3. With `hisparse_graph_mode="piecewise"`, the copy stream warms up one stable
   shape and captures just the gather and device assertion on its next use.
   Replay reads current counts, rows and table contents. Changed pointers or
   shapes use the eager kernel. Table updates and all I/O stay outside this
   graph. The last reader's event must complete before unregister and lease
   release. Retired pages share a fence until the next gather. On binding
   pressure, drain pending retirements across layers and retry once. Allow
   8 bytes per hot slot for conflict checks. Each replay increments a device
   generation and claims only the destinations in the current plan.
   A missing row, conflicting target or invalid count triggers a device assertion.
   Treat replay, assertion or drain errors as worker failures. Discard that
   output and restart the worker before further requests.

For dynamic local or remote reads, leave mapping off. With
`HISPARSE_INDEXER_QUEUE=1` and a matching CUDA copy library the resolver writes
a 16-byte header per token and a 16-byte record per miss into a bounded
pinned queue. Request affinity uses `states[requests[b]]`. Followers share the
export. Eager host I/O waits for completion before using the records. The
optional `_hisparse_read_plan` extension unpacks them in C++. Dense plans may
favor the default packed snapshot. Compare them on identical traces.

With the shared onload checkout on `PYTHONPATH`, a built vLLM CUDA resolver
and the current onload CUDA library, run the synthetic GPU checks first.

```bash
HISPARSE_TEST_DEVICE=cuda HISPARSE_PROFILE=1 python -m pytest -q \
  tests/v1/kv_connector/unit/test_hisparse_external_source.py \
  -k 'cuda_mapped_indexer or cross_worker_prefix_indexer'
```

The mapped test uses a synthetic SHM fixture and replaces a page between
replays. Then repeat the same prefix, sparse decode and release sequence
against the local worker in eager and piecewise modes. Compare every
attention index, selected row, padding byte and generated token to the pinned
reference. Verify `resolver.device_plans`, `captures` and `replays`, no host
decode export on the mapped run, and zero live mapping leases after drain.
For remote staged and required runs, compare queue off/on with the same seed
and inspect `resolver.indexer_queue_*` bytes, submit, wait and unpack times,
p99 and CPU cost. Check that the intended transport actually carried bytes.
Do not infer throughput or full-model graph support from the fixture.

## QSA models

For Qwen4Exp QSA models, HiSparse offloads the main K/V cache.

```bash
vllm serve QSA_MODEL --attention-config.hisparse_config.auto_total_host_mem_gib 8
```

The device layout resolves to `BLNHC`, so one copy row holds a token's K and V
for every local K/V head. HiSparse leaves compressed indexer keys, raw-key rings
and recurrent state in their normal GPU cache groups. With prefix caching,
prefixes are reused at whole scheduler-page boundaries; matching tokens past
the boundary are recomputed.

QSA does not yet implement decode context parallelism, even without HiSparse.
The current HiSparse configuration also rejects DCP.

QSA P/D with HiSparse requires a separate NIXL integration for mixed host/GPU
cache registration and transfer-group mapping across P and D. It is not yet
supported by this implementation.

## Ownership

| Thing | Owner | What “owner” means |
| --- | --- | --- |
| HiSparse host-prefix identity | `HiSparseCoordinator` | maps tokens to logical host blocks |
| Device block leases | normal KV cache manager | allocates and frees HMA blocks |
| Device block tables | normal KV cache manager | append-only record of a request's device allocations |
| Per-page residency | `HiSparseCoordinator` | decides which pages attention reads from GPU and sends residency updates |
| Residency transitions | `HiSparseCoordinator` | plans write-back-before-release transactions |
| Logical host block allocation | `HiSparseCoordinator` | owns the separate CPU block pool and its lifecycle |
| Pinned host-pool lifecycle | `HiSparseHostPool` | per-process backing, registration and teardown, shared by the node's TP ranks when the pool is shared |
| Per-cache host view and hot contents | `HiSparseRuntime` | binds host/hot storage and fills cache-manager-provided hot leases |
| Hot row map and LRU | `HiSparseRuntime` | resolves hits and chooses victims on GPU |
| Device-cache route | `HiSparseCacheHandle` | exposes device or host/hot resolution to attention |
| Sparse attention | attention backend | consumes a device cache and physical row IDs |
| HMA | allocator | provides GPU capacity; owns no KV meaning |

The key distinction is logical allocation versus contents. `HiSparseCoordinator`
owns host block IDs and their request/prefix associations.
`HiSparseConnectorWorker` and its per-cache runtimes own the corresponding
bytes. The normal cache manager sees only device pools.
The host group has `block_pool_id=None`; device-pool consumers must narrow it
before indexing, so host ownership cannot masquerade as a numeric GPU pool.

For MLA with MP tensor parallelism, every TP worker on a node maps the same
pinned host pool and uses the same block and layer offsets. MLA KV is replicated
across TP ranks, so this stores one physical copy per node instead of one copy per
rank. The host leader, the lowest TP rank on each node, writes that node's pool; its peers wait on
its IPC events before reading it. Other executor and parallel layouts retain
private per-rank pools.

The shared layout backs the per-replica logical capacity with one physical pool
per node; the private layout allocates one physical pool per rank. Physical pool
size includes block-stride alignment.

## Code boundary

```text
scheduler process                           worker process

HiSparseConnector                          HiSparseConnector
  └─ HiSparseCoordinator                         └─ HiSparseConnectorWorker
       │                                          │
       │ connector metadata                       ├─ host bytes
       │ - page transfers                         ├─ copy scheduling
       │ - residency updates                      └─ per-layer hot state
       └───────────────────────────────────────────────►│
       ◄──────── connector worker metadata ─────────────┘
                    enqueued and completed transfer IDs
```

The command travels in `kv_connector_metadata`; transfer updates return in
`KVConnectorOutput.kv_connector_worker_meta`. The model runner does not
interpret page transfers. Enqueue acknowledgements let the scheduler free
device leases in stream order; completion acknowledgements make the copied
pages host-synced and publish them.

## Device pages

Device pages are intentionally outside `HiSparseRuntime`.

KV-cache initialization binds cache-manager allocations to the attention-facing
`HiSparseCacheHandle` before constructing `HiSparseConnectorWorker`. That same
handle's runtime retains the device group index needed by a transfer plan.
There is no second device object or registration wrapper.

```text
KV cache setup
   │
   ├─ bind device allocation ──► HiSparseCacheHandle
   │                               cache + block table + slot mapping
   │
   ├─ bind host/hot allocation ──► HiSparseRuntime
   │                               host + hot + GPU LRU
   │
   └─ register cache handles ────► HiSparseConnectorWorker
                                   step-level transfers

HiSparseConnectorWorker registers the same HiSparseCacheHandle objects directly
```

Attention construction links each layer to the most recent layer that actually
owns an indexer. This releases a follower's duplicate LRU tensors before GPU
memory profiling. Cache binding only attaches storage; it does not infer
semantic groups from the physical packed-tensor order. The construction cursor
is discarded with the worker's pinned state.

Every HiSparse decode batch uses the same fused resolver. It checks device
pages first, then hot rows, then pinned host memory. A device hit exits inside
the kernel before hot-LRU lookup or host copying; there is no framework-level
residency route or separate CUDA graph. No CPU decision is added to the decode
path. The resolver consumes the existing graph-stable request mapping from
attention metadata; neither the worker nor individual cache handles keep a
duplicate mapping.

Speculative decoding resolves all verification rows of a request in one pass:
one block resolves the union of the rows' top-k against the request's hot-buffer
state, so rows that select the same host row share its hot row and no row
evicts a hot row another row of the step still reads. Draft layers write their
rows after the target forward, so their host mirror runs at the start of the
next step, after the drafter, and the step's page transfers are submitted
behind it.

## P/D import target

For supported P/D configurations, NIXL and Mooncake import offloaded main KV
into the host tier; under a shared host pool, each node's host leader receives
it. Admission reserves the import's host pages for its full sequence. After an
import completes, the coordinator restores the tail page and promotes earlier
imported pages using free GPU blocks above the read-from-host watermark.
Promoted pages keep their host backing and follow the normal residency policy.
A cancelled import still publishes its host prefix but restores nothing.
Indexer KV is transferred to its GPU cache group.

## Indexer KV offloading

The native pinned path and the external offloader mode use the following
indexer policy. Joint external manifests are described above.

HiSparse does not keep a private CPU copy of indexer KV. The indexer remains a
normal prefix-cacheable GPU cache group. `OffloadingConnector` stores and
restores that group through the generic KV offloading path; HiSparse continues
to own only the main sparse-attention host tier.

Every prefix hit needs both its host pages and its indexer KV. Without an
offload tier, a prefix is lost as soon as its indexer blocks are evicted from
the GPU pool, long before the host pool fills. With
`hisparse_config.auto_total_host_mem_gib`, vLLM adds an `OffloadingConnector` under prefix
caching and splits the budget between the HiSparse host pool and the indexer
tier so that both hold the same tokens.

An explicit `--kv-transfer-config` is used as written, and `host_pool_gib` on
`HiSparseConnector` then sizes only the HiSparse host pool. vLLM warns when it
runs with prefix caching but without an `OffloadingConnector` or
`MooncakeStoreConnector`.

The two prefix sources can have different hit lengths. When the HiSparse host
prefix extends beyond the device indexer prefix, the scheduler asks
`OffloadingConnector` to restore only the missing indexer suffix, capped at the
host prefix boundary. If that suffix is unavailable, all groups fall back to
the shorter prefix they share.

## Write-back transaction

A device page cannot be released until its write-back has completed.

```text
HiSparseCoordinator                            HiSparseConnectorWorker
          │                                     │
          │ lease device and host blocks        │
          │── HiSparsePageTransfer ────────────►│
          │                                     │ enqueue GPU-to-host copy
          │◄── enqueued transfer ID ────────────│
          │                                     │ copy reaches its event
          │◄── completed transfer ID ───────────│
          │ free device leases after all reports│
          │ mark page host-synced               │
          │ release it if the request can       │
          │   read from host                    │
          │ free host lease; publish            │
```

The enqueue report establishes the expected worker count. The coordinator
keeps the device leases until that count is known and all completions have
arrived. It then marks a still-current write host-synced, releases the
eligible device block, publishes eligible host pages and frees the host
lease. A host-write
event separately protects direct CPU readers from writes already queued on the
accelerator.

The worker transfer contains only its transfer ID and physical copy
coordinates. Request identity and logical page state remain in the scheduler.

## Hot lookup and LRU

### Speculative decode group prefetch

HiSparse prefetches historical KV for layers sharing an indexer during pure
decode batches, including multi-token verification with speculative decoding
such as MTP. It uses the existing speculative-decoding configuration and swap
capacity; no additional switch or backend capability flag is required.

The index-producing layer resolves the current top-k once and queues each
layer's missing rows on the group's copy stream. Each layer waits on its own
completion event before consuming those rows, allowing later layers' copies to
overlap earlier layers' computation. Prefill and mixed prefill/decode batches
retain per-layer staging.

This prefetch eligibility is separate from single-token device-write and host
mirror policy. Current verification tokens remain in device pages, are excluded
from the historical host-row swap plan, and are written by each layer before
its attention runs. Prefetching does not publish rejected draft tokens as
host-synced KV. The benefit depends on host misses, shared-index group size,
and how much copy work can overlap computation.

The CUDA compact gather uses at most 64 thread blocks per launch. Workers loop
over additional rows when verification expands the batch beyond that limit;
the existing column parallelism is retained for smaller batches. This bounds
copy-kernel occupancy while later layers are prefetched, without reading miss
counts back to the CPU or launching a separate compaction kernel. Actual copy
bandwidth and end-to-end latency must be measured together, since bounding the
grid can trade peak copy throughput for compute overlap.

### Row resolution

The NVIDIA CUDA path keeps replacement entirely on the accelerator:

```text
top-K logical positions
        │
        ▼
device page? ── yes ──► device physical row
        │ no
        ▼
hot row? ──────── yes ──► existing hot physical row + update GPU LRU
        │ no
        ▼
choose GPU LRU victim ──► copy pinned host row ──► hot physical row
```

Device operations are selected by `Platform.get_hisparse_backend_cls()`. The base
platform returns `None`; CUDA selects `CUDAHiSparseBackend` in `platforms/cuda.py`.
Hardware plugins can provide a `HiSparseBackend` for host registration, cache
operations, IPC events, capture queries, and transfers while reusing the common
runtime and connector. HiSparse validates availability and cache formats before
allocation. Streams, ordinary events, current-stream queries, and synchronization
use `torch.Stream`, `torch.Event`, and `torch.accelerator` directly. The backend
provides IPC event creation/import/export only for shared host pools.
Without HiSparse, sparse attention keeps its normal stream and event path.
ROCm selects `ROCmHiSparseBackend` (gfx950 only) through
`ROCM_AITER_MLA_SPARSE`, for bfloat16 models with the 512 + 64 MLA head layout,
`auto`/`bfloat16`/`fp8` KV caches (not `fp8_ds_mla`) and no attention sinks.
ROCm keeps one private host pool per tensor-parallel rank, so physical host
memory is `host_pool_gib` times the local TP size. HIP does provide interprocess
events, but on ROCm 10 (HIP 7.15) a stream wait on one returns before an
earlier asynchronous device-to-host copy on the recording stream has completed;
an ordinary event orders the same copy correctly. Peers waiting on rank 0's IPC
events could therefore read partially mirrored rows, so `ROCmHiSparseBackend`
leaves `supports_shared_host_pool` off until HIP orders copies behind them.

## Main classes

| Class | Inherits / implements | Responsibility |
| --- | --- | --- |
| `HiSparseCoordinator` | plain scheduler component | host allocation, host prefixes, device leases, and page-transfer state machine |
| `HiSparseConnector` | `KVConnectorBase_V1`, `SupportsHMA` | scheduler/worker metadata and lifecycle boundary |
| `HiSparseHostManager` | `FullAttentionManager` | host-group allocation from the private host pool and prefix publication once host-synced |
| `HiSparseDeviceManager` | `SingleTypeKVCacheManager` | normal block-pool bookkeeping with host-backed holes |
| `HiSparseHotManager` | `SingleTypeKVCacheManager` | allocates a request's hot buffer once it must read from host |
| `PagedCacheView` | immutable data object | shared device/hot HMA tensor binding |
| `HiSparseConnectorWorker` | connector-owned worker component | worker-wide transfer scheduling |
| `HiSparseHostPool` | plain worker component | pinned host backing and its registration |
| `HiSparseBackend` | platform plugin | host registration, cache operations, IPC events and transfers |
| `HiSparseRuntime` | plain worker-owned component | per-cache host/hot tensors, GPU LRU, and fused resolution |
| `HiSparseCacheHandle` | plain attention component | device view and fused cache resolution |
| `HiSparseTransferCommand` | dataclass | opaque scheduler-to-worker work |

## Performance invariants

These invariants describe the native pinned implementation. External storage
keeps the scheduler and resolver contracts. Its host-mediated miss handling
and device-only consistency check have separate costs. Measure them against
the native path using identical residency and top-k traces.

- Device hits bypass hot-LRU lookup and host copies inside the fused resolver.
- Hot lookup, victim selection, and LRU updates stay on the GPU.
- A hot miss still copies directly from registered pinned host memory.
- Top-K resolution stays inside the attention invocation and remains graph
  capturable.
- Compatible layers still share one miss plan.
- Index-sharing followers release their private LRU state before memory sizing.
- Indexer KV is untouched by HiSparse unless a generic KV offloader is configured.
- Device and hot leases can still share one packed HMA allocation.
- No device scalar readback or CPU/device metadata round trip is added.
- The abstraction wraps the fused kernel; it does not add another kernel
  launch.
- When HiSparse is disabled, the scheduler does not construct an offload
  command or empty update table.

## What remains platform-specific

The command/result and attention-layer boundaries can be shared. The host
allocator, copy implementation, hot layout, and replacement policy should stay
platform-specific. NVIDIA uses the current accelerator LRU and fused host/hot
kernel. Other accelerators can implement `HiSparseBackend` and return its class
path from their platform override without changing the shared control flow.
