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

## External page sources and DataSystem READ

The pinned host path remains the default. The external path needs an explicit
`hisparse_source_store` object on `HiSparseConnector.kv_connector_extra_config`.
The connector owns block lifetimes. The residency code selects missing rows.
The source resolves those rows and keeps the bytes alive through completion.
Neither the scheduler nor model code opens a transport.

```text
source_options → open_source_pool → HiSparseSourceProvider.bind_layer
scheduler blocks → mirror / clone / release → per-layer logical page table
residency misses → prepare_misses → gather → attention
layer.close → pool.close → release_native_reads
```

The logical host tensor for a bound external layer is on the meta device.
It supplies the block count, rows per block and row stride. Passing it to host
registration or a physical host-copy kernel is an error. The original pinned
path still registers its physical allocation. The provider should use the
same physical row numbering, including the null block, for both reads and
writes.

### Provider contract

The default provider, `pages`, opens one `PageSourcePool` per worker instance.
It imports the joint-prefix implementation only when needed. A custom
provider can expose a trusted package entry point under the
`vllm.hisparse_sources` group and set `hisparse_source_provider` to its name.
The name must be a Python identifier. The factory receives `config` and
`settings` as keyword arguments. It returns a
`vllm.v1.hisparse.source.HiSparseSourceProvider` implementing `bind_layer`,
`check`, `stats` and `close`. Each bound layer implements `HiSparseSource`.
Missing or duplicate registrations and incompatible providers fail at
startup. This experimental extension does not guarantee a stable plugin ABI.

Joint prefix publication requires the built-in provider, eager host mirroring
and a store with candidate publication support. With an independent indexer,
configure the built-in `HiSparseConnector` and `OffloadingConnector` as the two
children of `MultiConnector`, set both roles to `kv_both`, enable prefix caching
and set `hisparse_indexer_mode` to `offloader` on the HiSparse child. Keep the
default load policy. A custom provider still has to satisfy the execution and
topology checks in `source_config.py` and `graph_policy.py`.

### DataSystem configuration

In the built-in provider's store dictionary, `local` and `owner` identify
DataSystem Workers A and B. No third service is required. Use the matching
DataSystem SDK and `hisparse_onload` package in the worker environment.

| Store setting | Behavior |
| --- | --- |
| `native_read_mode="off"` | Preserve the existing store path. |
| `native_read_mode="worker"` | A Worker issues the READ to B and exposes the completed buffer to the SDK. |
| `native_read_mode="client"` | The SDK issues the READ under a remote lease. Requires distinct explicit endpoints, trusted deployment and `native_read_trusted=true`. |
| `rh2d_mode="staged"` | Required for the two native modes. The store must be volatile and support packed intervals. |

The local window is bounded by `window_bytes`. For an exact-interval experiment
set `HISPARSE_READ_POLICY=exact` and explicitly choose the intended integrity
policy. The store validates leases and owns all device registration. The root
pool drains pending seals and the host cache before releasing native readers.
An unconfirmed drain must not recycle storage.

The external path currently targets single-rank CUDA MLA without speculative
decoding. Use eager execution for general testing. The separate piecewise
policy only allows the model and compilation combinations validated in
`graph_policy.py`. Host-side I/O cannot run inside a captured graph. The
graph and no-round-trip properties of the original pinned path do not extend
to arbitrary providers or device misses.

### Batching across requests and layers

A layer already passes the misses of all active requests to
`gather_scoped`. In an index group, the leader and its followers can still
issue successive reads for the same plan. Set
`HISPARSE_BATCH_SHARED_LAYERS=1` before worker startup to let the built-in
provider combine these layer reads. The default is 0. This requires
`HISPARSE_SCOPED_READS=1` (the native READ default), a common transfer and
guard, compatible row geometry and no host or staged page cache.

During `prefetch_decode_group`, the runtime can call
`gather_layers(destination, pairs, followers)` on the leader. Each follower
supplies a source and destination. Only an explicit True indicates that the
provider staged the whole group. Other providers can omit this method.
When declining a group the provider must leave every destination untouched.
Exceptions invalidate the shared residency plan. An undrained DMA still
requires worker restart.

The page source validates each layer's page and mask before I/O, retains
each request's read scope and uses the active copy stream. Distinct or
interleaved hot tensors keep their own offsets and block strides. Each
layer's ready event is recorded after the group succeeds. Bounded windows,
private tails and backend limits may split a group. No background thread
launches CUDA work.

Compare 0 and 1 with at least two requests and two layers sharing one
index. Keep the same miss positions, acquired bytes and output checks.
With `HISPARSE_PROFILE=1`, inspect `read_scoped_multi_target_chunks` and
`read_scoped_multi_targets` alongside actual SDK call counts, native READ
posts, per-layer submission time and p99. A single-layer replay does not
exercise this optimization. The CPU regression
`test_shared_layer_batch_preserves_per_request_rows` covers both submission
modes, distinct scope contents, interleaved targets and a missing page.

### DataSystem P/D request snapshots

Set `hisparse_pd=true` next to `hisparse_source_store` in the standalone
`HiSparseConnector` extra config. Use staged DataSystem, the pages provider, joint
indexer, eager host mirroring and `kv_load_failure_policy="fail"`. P and D
must use the same fixed DS writer, namespace, model, layout and prompt salt.
Use single-rank text-only MLA, with no speculation, adapters or prompt scoring.
The CUDA indexer exporter supports the DeepSeek layout with 128 value bytes
and 4 scale bytes per position. The connector checks the source and indexer
page dimensions before binding. Ordinary requests retain their existing path.
The two supported cache settings exercise different ownership rules.

| Setting | Behavior |
| --- | --- |
| Prefix caching enabled | Joint public units reuse their source and index references. Local D hits must end at a joint unit boundary and their KV and indexer contents must match P. Locally shareable private blocks require an isolated copy. |
| Prefix caching disabled | Private full pages can transfer their references directly. P writes unsealed tails and the indexer before committing the request root. |

#### Request protocol

The router creates a fresh, unpredictable ticket per attempt. It sends P a
single-output request with these sampling parameters.

```python
from uuid import uuid4
from vllm import SamplingParams

ticket = uuid4().hex
params = {"hisparse_pd": {"mode": "publish", "ticket": ticket, "generation": 1}}
prefill = SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": params})
```

The last prefill step sends a `HandoffPlan` to the worker. After mirror and
seal completion, the worker checks source coverage, writes private indexer
pages in bounded batches, and calls `publish_request`. The router must wait
for successful P completion and the returned `kv_transfer_params`. A scheduled
plan alone provides no delivery guarantee. The response has this shape.

```json
{"hisparse_pd":{"mode":"claim","ticket":"<same ticket>","generation":1,"length":214}}
```

Pass this dictionary unchanged under D's `extra_args["kv_transfer_params"]`.
D receives either the original prompt, with the last position recomputed by
vLLM, or the prompt plus P's first sampled token. The latter has no KV entry
in the snapshot. The router must ensure that it delivers that sampled token
once and associates it with the correct ticket. Other suffixes are rejected.

`PrefixScheduler.match` computes the external span after any joint local
prefix. It defers the authoritative check until D's worker claims the
ticket. The expected request metadata is checked before competing for
the claim, so a wrong prompt or stale generation leaves the ticket offered.
`update_state_after_alloc` records **D's own** source/indexer block
IDs. `start_step` calls `PrefixWorker.load` before restore and attention.
The worker checks the digest of model layout, salt and the first N token
IDs, generation, all roles, dimensions, and local overlap. It acquires an
independent read capability with `claim.adopt()`, gathers index pages and
builds a temporary list of source page bindings. Only after `claim.ack()`
succeeds does it expose them through `SourceLayer.pages`. A failed asynchronous
import reports `failed_recving`. For an entirely local hit the synchronous
validation fails closed. An ambiguous ACK is retried with the same identity.
An unresolved ACK or undrained transfer quarantines the claim and stops the
worker. Do not reassign the ticket on a timeout.

For a source block of B rows the valid bit mask is
`(1 << min(B, length - q*B)) - 1`. Unwritten indexer values and scales are
cleared independently. A restore clears invalid GPU destinations. Subsequent
decode uses the existing sparse gather and the snapshot's reader. No request
manifest lookup is issued per token. A previously unbound object still
needs a physical grant. Worker proxy reads retain their local RPC. An append
uses CoW on the adopted tail. The final alias of the last installed source releases
local cache guards and the adoption, including private object cleanup.

P can retire its metadata after ACK while D still reads. P checks up to two
previous tickets on each new publication and checks pending tickets at worker
shutdown. A cancelled prefill without a returned receipt queues cancellation
on the producer worker. After a router failure, inspect `request_status` on
the original namespace and writer. Cancel a known unused offered ticket with
`cancel_request`. Call `finish_request` only for an acked, aborted or
cancelled ticket. A claimed ticket with an unknown D outcome requires
reconciliation. This one-winner protocol provides no automatic failover,
periodic decode checkpoints or output/sampler recovery.

#### Physical read leases at admission

Configure these options in D's `hisparse_source_store`. Keep
`native_commit_bind=false` on P. P and D need a matching adapter and SDK.

| Option | Effect |
| --- | --- |
| `request_index_format="compact"` | The SDK writes HSP4 for extent slices and HSP2 otherwise. Use `"hsp3"` for legacy extent readers and `"json"` only for single objects. No physical address or CUDA pointer crosses the P/D boundary. |
| `native_read_prebind="lazy"` | Default. Bind previously unseen objects on demand. |
| `native_read_prebind="prefetch"` | Prepare grants for recent source pages within a positive `native_read_prebind_bytes` limit. This budget accounts for the full sizes of unique objects. It does not materialize their KV on D. |
| `native_read_prebind="all"` | Prepare every imported main KV object before ACK. A nonzero byte limit is a hard admission check. A failure aborts the import. |
| `native_commit_bind=true` | Trusted `native_read_mode="client"` only. Request a read grant with each private commit. Check installation counters. A committed object whose grant was declined still needs first-read binding. |

`_prepare` validates source sizes, indexer layouts and overlapping local bytes.
It restores the indexer before offering `source/{name}/{q}` to
`adoption.prepare_native_reads`, newest page first across layers. It skips
local D blocks and all indexers. A fully local request confirms an empty set.
The SDK resolves each role to an immutable key and opens grants in D's own
session. P's client ID, grant tokens and segment handles never transfer.
The grant group survives an ambiguous ACK and source cloning. Abort or the
last installed page alias releases it after reads have drained.

On a miss, `SourceLayer.gather` resolves `(block, offset)` in `pages`.
The trusted client can issue URMA READ on a valid binding without a local
Worker RPC. Cold misses outside the budget can still bind. The Worker proxy
always submits through A. Neither case removes index restoration, writes,
reclamation or session recovery from accounting.

Set `HISPARSE_PRIVATE_TAIL_BYTES` to cover the active mutable tails and
`HISPARSE_ASYNC_SEAL_DEPTH` to bound outstanding seals. A D-local tail serves
new rows until a complete page commits. The completion callback replaces
the page reference. Releasing the last reference, publishing a public
page or handing off a completed tail waits for the owning store via
`DeferredSeals.drain_store`. A different private store may still be
committing. Worker shutdown, old adapters and observed seal failures
retain full draining. With one seal worker an earlier slow commit can
still delay later jobs. Compare `HISPARSE_ASYNC_SEAL_WORKERS=1` and
`2` at fixed depth, including backpressure and final close time.

The single-layer gather checks conflicting destination rows before allowing the shared
adapter to batch inherited and sealed reads across intervening private tails
(`HISPARSE_SCOPED_READS=1`, `HISPARSE_MERGE_TAILS=1`). Set the latter to
zero for comparison.

#### Component tests

```bash
HISPARSE_PD_SDK_ROOT=/path/to/datasystem \
  python -m pytest --noconftest -q tests/v1/kv_connector/unit/test_hisparse_pd.py
HISPARSE_PD_CONFIG=/path/to/store.json HISPARSE_TEST_DEVICE=cuda \
  python -m pytest --noconftest -q -s tests/v1/kv_connector/unit/test_hisparse_pd.py \
  -k 'connector_request_handoff or pd_grants_cold_and_seal'
```

The first command uses CPU tensors and a memory transport with the specified
SDK source. The second needs the matching installed SDK and DS Workers. It
uses two independent connections, real connector scheduling and page I/O in
one process. Use a test namespace. Retained public prefixes follow the normal
store policy. Neither command measures model TTFT or substitutes for a run
with two engine processes.

For the field check use B089 only. Compare lazy, budgeted and full binding
with identical endpoints and `HISPARSE_READ_POLICY=exact`. The cold test
imports 128 private KV pages of 64 rows × 584 bytes. Step `i` reads a new
page `(37*i) % 128`, the latest appended row and, after step zero, a fixed
row across the intervening tail. Steps 64 and 128 drain the seal before
immediate readback. Use a tail budget of 1048576 bytes and seal depth 2.
Each run prints admission, decoded and released counters. Full prebind plus
trusted commit binding must install both grants without new native BIND
or READ RPCs during the loop. This excludes the two write publications.
Releasing the layer must leave zero grant sets. The forced drains and
per-row checks make this a correctness test, unsuitable for latency claims.

#### Request leases over grouped source pages

Set `extent_pages` in `hisparse_source_store` on P and D. The default
`1` keeps a separate object for each page. Grouping requires
`hisparse_pd=true`, staged DataSystem and either the default compact or legacy HSP3 format.
For a private-history measurement, disable prefix caching in both engines.
With prefix caching enabled the connector continues to publish reusable
pages independently. A public manifest must never expose other pages from
a private extent.

| Call | Input | Output and lifetime |
| --- | --- | --- |
| `HiSparseConnectorWorker.start_step` and `PageSourcePool.set_mirror_requests` | Scheduler's per-request row mirrors | The guard associates host blocks with the request that owns the written range. A block with ambiguous ownership stays independent. |
| `SourceLayer.mirror` | Device row runs, including scattered physical blocks | The layer holds one range per aligned page. Only new complete pages from the same request and layer in this call can share an extent. |
| `PageTransfer.write_extent` | A group of row-pair lists and one page stride | One immutable parent and a `PageSlice(parent,offset,size)` per block. The layer changes its table after the group and all other writes have succeeded. |
| `request_handoff.publish` | Private source slices and indexer batches | An exclusive, complete, private extent transfers by reference. A partially shared or replaced extent exports only the selected bytes as independent objects. After padding invalid rows with zeros, a capable private writer borrows the drained indexer batch for `commit_extent`. Other writers retain `put_extent`. |
| `_prepare` | Claimed role table and D block IDs | D validates local overlaps, restores indexers and prepares one grant per distinct required source parent. Local overlap may share a parent with an imported page. |
| `SourceLayer.gather` | Misses as host row and hot-slot pairs | The SDK adds the slice offset to each page-relative interval. Several misses in a parent can use one physical binding. Client mode can skip local Worker submission after prebinding. Worker mode retains the local submission RPC. |

With HSP4, a private slice has no content digest. At admission,
`matches_sources` accepts identical references or equal immutable parent
contents at the same offset and length. For other overlapping pages it
compares existing digests or reads just the missing content through the
authorized store. Batches fit D's read window. Each lease is released
before comparing the next batch. Local indexer bytes are packed in P's
layout before comparison. A mismatch or failed read stops installation
before ACK. Nonlocal KV blocks only acquire a reference at this step.

Upgrade readers and cleanup processes first. Use
`request_index_format="hsp3"` on new writers while legacy readers remain.
Drain outstanding HSP4 tickets before reverting reader versions. Keep
the format fixed across retries of a single ticket.

The actual group size is bounded by the prefill chunk, the requested page
count, the write window and 64 MiB. A single remaining page uses the
ordinary write API. A D append never waits to fill an extent. It retains
the existing private tail and seal protocol. A clone increments
`Page.users`. When the last alias of one slice retires, the extent owner
drops one logical page. Only the last page closes the private scope. The
adopted request lease survives through the final D alias and DMA drain.

The live report records host elapsed time for `mirror_ns`,
`publish_pd_snapshot_ns` and `accept_pd_snapshot_ns`. Compare
`prefill_sdk` with the D-side `admission_sdk` counters before attributing
a difference to steady-state READs. Mirror submission may overlap later
work. These intervals exclude model prefill computation.

Run `test_pd_grants_cold_and_seal` above with
`HISPARSE_PD_COLD_KIND=page` to visit 128 distinct logical pages.
Set `HISPARSE_PD_COLD_KIND=parent` to visit 128 distinct physical
history objects in 128 steps. The latter uses `128 * extent_pages` pages
and requires `window_bytes >= 37376 * extent_pages`. Both variants accept
1 to 128 pages per extent. For 128 the second variant allocates 584 MiB
of main KV plus indexers and working storage. Check `logical_pages`,
`history_objects`, `read_prebind_keys`, grants at release and both seal
readbacks before taking a timing sample. Keep the logical workload fixed
when comparing throughput. The parent sweep changes the working set.

#### Confirmed writes and private decode seals

With a capable SDK, `HISPARSE_CONFIRM_CREATED=1` allows standard volatile
private writes to trust a positive per-object creation result. A duplicate
or unknown result still requires confirmation. Keep the packed indexer
batch alive and immutable from the D2H completion and padding pass until
all of its extent commits finish. A failed commit releases its lease and
stops publication.

On a fully upgraded stack, test `HISPARSE_DECODE_IDENTITY=1` with native
READ, `HISPARSE_SEAL_BORROW=1`, asynchronous private tails and
`HISPARSE_PRIVATE_DATA_RECEIPT=0`. A completed private tail can use a
unique object identity without a content digest. Chunked prefill can
also complete a tail through this path. Before exporting such a page, P
reads it into a digest-bearing private object. D compares overlapping
local pages without digests by reading the authorized bytes. Public
indexers still require a content digest.

For a matched comparison, begin with all three optimization switches
disabled, then enable creation results, borrowing and private identities
in turn. Compare `prefill_sdk.write_confirm_bytes`,
`sdk.write_decode_identity_keys` and `decode_transfer.seal_borrowed_bytes`.
The 128-step private-tail test expects two identity seals when enabled.
Keep identity mode disabled on mixed deployments and drain private pages
before rollback.
