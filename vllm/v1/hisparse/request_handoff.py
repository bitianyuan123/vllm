# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-rank handoff of immutable source pages and the indexer cache."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.hisparse.external_prefix import PrefixLayout, PrefixWorker


@dataclass(frozen=True)
class RequestSnapshot:
    ticket: str
    generation: int
    length: int
    digest: str
    publish: bool

    @classmethod
    def parse(cls, layout: PrefixLayout, request):
        params = getattr(request, "kv_transfer_params", None)
        if not params or "hisparse_pd" not in params:
            return None
        if not layout.pd:
            raise ValueError("Enable hisparse_pd on the joint pages connector")
        args = params["hisparse_pd"]
        if not isinstance(args, dict) or args.get("mode") not in ("publish", "claim"):
            raise ValueError("Invalid HiSparse P/D parameters")
        fields = {"mode", "ticket", "generation"}
        if args["mode"] == "claim":
            fields.add("length")
        if args.keys() - fields:
            raise ValueError("Unknown HiSparse P/D request fields")
        ticket, generation = args.get("ticket"), args.get("generation", 1)
        if not isinstance(ticket, str) or not ticket or len(ticket) > 256:
            raise ValueError("Expected a unique HiSparse P/D ticket")
        if type(generation) is not int or generation <= 0:
            raise ValueError("Expected a positive snapshot generation")
        if (
            request.resumable
            or request.lora_request
            or request.has_encoder_inputs
            or request.prompt_token_ids is None
            or request.prompt_embeds is not None
            or request.skip_reading_external_kv
        ):
            raise ValueError("HiSparse P/D requires an unbounded text-only KV request")
        publish = args["mode"] == "publish"
        n = request.num_prompt_tokens
        length = n if publish else args.get("length")
        if publish and request.max_tokens != 1:
            raise ValueError("HiSparse P must stop after the first token")
        if type(length) is not int or length <= 0 or n - length not in (0, 1):
            raise ValueError("D expects the P prompt, optionally with its first output")
        digest = hashlib.sha256(layout.identity)
        salt = json.dumps(request.cache_salt).encode()
        digest.update(len(salt).to_bytes(8, "little"))
        digest.update(salt)
        digest.update(np.asarray(request.prompt_token_ids[:length], dtype="<u4"))
        return cls(ticket, generation, length, digest.hexdigest(), publish)

    def receipt(self):
        return {
            "hisparse_pd": dict(
                mode="claim",
                ticket=self.ticket,
                generation=self.generation,
                length=self.length,
            )
        }

    def plan(self, layout, request_id, ids, local_tokens=0):
        def blocks(group, rows):
            count = (self.length + rows - 1) // rows
            values = tuple(ids[group][:count])
            if len(set(values)) != count or any(b <= 0 for b in values):
                raise ValueError("Invalid HiSparse P/D block assignment")
            return values

        return HandoffPlan(
            self,
            request_id,
            local_tokens,
            blocks(layout.source_id, layout.source_rows),
            blocks(layout.index_id, layout.index_rows),
            uuid4().hex,
        )


@dataclass(frozen=True)
class HandoffPlan:
    snapshot: RequestSnapshot
    request_id: str
    local_tokens: int
    sources: tuple[int, ...]
    indexers: tuple[int, ...]
    nonce: str

    def roles(self, worker: PrefixWorker):
        for name in worker.layout.sources:
            for q, block in enumerate(self.sources):
                yield f"source/{name}/{q}", name, q, block, True
        for name in worker.layout.indexers:
            for q, block in enumerate(self.indexers):
                yield f"index/{name}/{q}", name, q, block, False

    def metadata(self, worker: PrefixWorker):
        return {
            "schema": "vllm.hisparse.pd/1",
            "generation": self.snapshot.generation,
            "computed_tokens": self.snapshot.length,
            "digest": self.snapshot.digest,
            "source_rows": worker.layout.source_rows,
            "index_rows": worker.layout.index_rows,
            "source_bytes": {k: v.row_bytes for k, v in worker.sources.items()},
            "index_shape": {
                k: [v.shape[0] // worker.num_device_blocks, *v.shape[1:], str(v.dtype)]
                for k, v in worker.indexers.items()
            },
        }


def _index_batches(worker, name, tasks):
    import torch
    from hisparse_onload import write_blocks

    if not tasks:
        return
    _, physical, packed, pairs, size = worker._index(name, tasks[0][1])
    tensor = worker.indexers[name]
    span = (tensor.shape[0] - 1) * tensor.stride(0) + tensor[0].numel()
    raw = torch.as_strided(tensor, (span,), (1,)).view(torch.uint8)
    rows = worker.layout.index_rows
    ratio = len(pairs)
    n, rem = divmod(rows, ratio)
    width, extra = divmod(size, rows)
    if rem or extra or not n or (tensor.is_cuda and width != 132):
        raise ValueError("Unsupported HiSparse P/D indexer layout")
    planes = (128, 4) if width == 132 else (width,)
    limit = max(1, min(256, worker.transfer.store.window_bytes // size))
    for start in range(0, len(tasks), limit):
        batch = tasks[start : start + limit]
        mapping = []
        for t, (_, block, _) in enumerate(batch):
            if not 0 < block < worker.num_device_blocks:
                raise ValueError("Invalid P/D physical indexer block")
            mapping.extend((block * ratio + i, t * ratio + i) for i in range(ratio))
        payload = memoryview(bytearray(size * len(batch)))
        write_blocks(
            raw, payload, physical, packed, mapping, mapped=worker.transfer.mapped
        ).wait()
        items = []
        for t, (role, _, valid) in enumerate(batch):
            data = payload[t * size : (t + 1) * size]
            # CUDA stores the 128-byte value plane before its 4-byte scales.
            if valid < rows:
                for chunk in range(ratio):
                    offset = chunk * n * width
                    keep = max(0, min(n, valid - chunk * n))
                    for stride in planes:
                        end = offset + n * stride
                        data[offset + keep * stride : end] = bytes((n - keep) * stride)
                        offset = end
            items.append((role, data))
        yield items, payload.toreadonly()


def _put_index_extent(scratch, group, packed):
    store = scratch.store
    if not getattr(store, "confirm_created", False):
        return scratch.put_extent(group[0][0], [data for _, data in group])

    # The D2H batch and padding writes are complete. No alias writes until commit.
    lease = store.begin_sealed_write(group[0][0], packed)
    try:
        return store.commit_extent(lease, len(group[0][1]))
    except BaseException:
        store.abort(lease)
        raise


def _put_index_groups(scratch, batch, packed, extent_pages):
    size = len(batch[0][1])
    limit = min(extent_pages, max(1, (64 << 20) // size))
    cap = getattr(scratch.store, "extent_batch", 0)
    pending = []
    refs = []
    for i in range(0, len(batch), limit):
        group = batch[i : i + limit]
        if len(group) == 1:
            if pending:
                refs.extend(scratch.put_extents(pending, size))
                pending.clear()
            refs.extend(scratch.put_batch(group))
            continue
        span = packed[i * size : (i + len(group)) * size]
        if not cap:
            refs.extend(_put_index_extent(scratch, group, span))
            continue
        pending.append((group[0][0], span))
        if len(pending) == cap or (len(pending) + 1) * size * limit > 64 << 20:
            refs.extend(scratch.put_extents(pending, size))
            pending.clear()
    if pending:
        refs.extend(scratch.put_extents(pending, size))
    return refs


def publish(worker: PrefixWorker, plan: HandoffPlan):
    from hisparse_onload.private_tail import PrivateTail

    from vllm.v1.hisparse.external_prefix import PrefixBinding
    from vllm.v1.hisparse.external_source import _ExtentOwner

    worker.guard.poll_seals()
    store, layout = worker.transfer.store, worker.layout
    entries = {}
    pending_index = {name: [] for name in layout.indexers}
    extent_pages = getattr(store, "extent_pages", 1)
    complete = Counter()
    drained = set()
    if extent_pages > 1 and not layout.cache_prefixes:
        for layer in worker.sources.values():
            for block in plan.sources:
                page = layer.pages[block]
                if isinstance(page.owner, _ExtentOwner) and page.users == 1:
                    complete[page.owner] += 1
    scratch = None
    try:
        for role, name, q, block, source in plan.roles(worker):
            rows = layout.source_rows if source else layout.index_rows
            valid = min(rows, plan.snapshot.length - q * rows)
            unit, part = divmod(q, layout.rows // rows)
            if source:
                layer = worker.sources[name]
                page = layer.pages[block]
                if isinstance(page.ref, PrivateTail) and page.ref.complete:
                    layer.guard.poll_seals(store=page.transfer.store)
                if page.valid != (1 << valid) - 1:
                    raise ValueError("HiSparse P/D page has missing or excess rows")
                if page.owner is None and page.transfer is layer.public:
                    entries[role] = store, page.ref
                    continue
                exclusive = page.users == 1 and (
                    not layout.cache_prefixes or valid < rows
                )
                if isinstance(page.owner, _ExtentOwner):
                    exclusive = complete[page.owner] == page.owner.pages
                elif isinstance(page.ref, PrivateTail) or page.ref.digest is None:
                    # A chunked producer can seal a local tail before P/D publication.
                    exclusive = False
                if exclusive and page.owner:
                    if not isinstance(page.owner, _ExtentOwner):
                        page.transfer.discard_host_cache()
                    elif page.owner not in drained:
                        page.transfer.discard_host_cache()
                        drained.add(page.owner)
                    entries[role] = page.transfer.store, page.ref
                    continue
            elif unit < (worker.verified_pages.get(plan.request_id) or 0):
                first = next(iter(worker.sources.values()))
                p = first.pages[
                    plan.sources[unit * (layout.rows // layout.source_rows)]
                ]
                if isinstance(p.binding, PrefixBinding) and p.transfer is first.public:
                    entries[role] = store, p.binding.shards[f"index/{name}/{part}"]
                    continue
            if scratch is None:
                scratch = store.private_request()
            if not source:
                pending_index[name].append((role, block, valid))
                continue
            if isinstance(page.ref, PrivateTail):
                data = page.ref.data
            else:
                # A locally cacheable private block may outlive the transfer.
                with page.transfer.store.acquire_read(page.ref) as lease:
                    data = bytes(lease.view)
            entries[role] = scratch.store, scratch.put(role, data)
        if scratch is not None:
            for name, tasks in pending_index.items():
                for batch, packed in _index_batches(worker, name, tasks):
                    if extent_pages == 1:
                        refs = scratch.put_batch(batch)
                        for (role, _), ref in zip(batch, refs, strict=True):
                            entries[role] = scratch.store, ref
                        continue
                    refs = _put_index_groups(scratch, batch, packed, extent_pages)
                    for (role, _), ref in zip(batch, refs, strict=True):
                        entries[role] = scratch.store, ref
        metadata = plan.metadata(worker)
        try:
            store.publish_request(plan.snapshot.ticket, entries, metadata)
        except (TimeoutError, ConnectionError):
            store.publish_request(plan.snapshot.ticket, entries, metadata)
    finally:
        if scratch is not None:
            scratch.close()


class _InstalledSnapshot:
    def __init__(self, adoption, transfer):
        self.adoption = adoption
        self.transfer = transfer
        self.readers = 1
        self.transfers = {}

    def for_role(self, role):
        store = self.adoption.reader(role)
        if store not in self.transfers:
            self.transfers[store] = self.transfer.for_store(store)
        return self.transfers[store]

    def drain(self):
        for transfer in self.transfers.values():
            transfer.discard_host_cache()

    def drop(self):
        if self.readers == 1:
            self.drain()
            self.adoption.close()
        self.readers -= 1


def _content_digests(items):
    """Only read overlapping slices without a digest, one extent at a time."""

    def extent(item):
        store, ref = item
        return None if ref.digest is not None else (store, getattr(ref, "parent", ref))

    for key, group in groupby(items, extent):
        if key is None:
            yield from (ref.digest for _, ref in group)
            continue
        store, _ = key
        refs = [ref for _, ref in group]
        limit = max(1, store.window_bytes // refs[0].size)
        for start in range(0, len(refs), limit):
            leases = store.acquire_reads(refs[start : start + limit])
            try:
                digests = [hashlib.sha256(lease.view).hexdigest() for lease in leases]
            finally:
                for lease in leases:
                    lease.release()
            yield from digests


def matches_sources(pages, incoming):
    from hisparse_onload.private_tail import PrivateTail

    compare = []
    for page, ref in pages:
        if isinstance(page.ref, PrivateTail) or page.ref.size != ref.size:
            return False
        if page.ref == ref:
            continue
        local_parent = getattr(page.ref, "parent", None)
        parent = getattr(ref, "parent", None)
        if (
            local_parent is not None
            and parent is not None
            and page.ref.offset == ref.offset
            and local_parent.size == parent.size
            and local_parent.digest
            and local_parent.digest == parent.digest
        ):
            continue
        compare.append((page, ref))
    local = _content_digests((p.transfer.store, p.ref) for p, _ in compare)
    remote = _content_digests((incoming, ref) for _, ref in compare)
    return all(a == b for a, b in zip(local, remote, strict=True))


def _prepare(worker, plan, claim, binding):
    from hisparse_onload.batch_groups import gather_scoped

    from vllm.v1.hisparse.external_source import Page

    layout = worker.layout
    expected = len(layout.sources) * len(plan.sources) + len(layout.indexers) * len(
        plan.indexers
    )
    if len(claim.shards) != expected:
        raise ValueError("Incomplete HiSparse P/D role table")
    reads, installed = [], []
    local_sources = []

    def check_local_sources():
        if local_sources and not matches_sources(local_sources, binding.adoption):
            raise ValueError("D local source differs from P")
        local_sources.clear()

    pending_index = {name: [] for name in worker.layout.indexers}
    for role, name, q, block, source in plan.roles(worker):
        ref = claim.shards[role]
        rows = worker.layout.source_rows if source else worker.layout.index_rows
        valid = min(rows, plan.snapshot.length - q * rows)
        local = q * rows < plan.local_tokens
        if source:
            layer = worker.sources[name]
            layer._check_page(block)
            if ref.size != layer.page_bytes:
                raise ValueError("HiSparse P/D source size mismatch")
            mask = (1 << valid) - 1
            if local:
                page = layer.pages[block]
                if page.valid != mask:
                    raise ValueError("D local source differs from P")
                local_sources.append((page, ref))
                if len(local_sources) == 256:
                    check_local_sources()
            else:
                if block in layer.pages:
                    raise ValueError("HiSparse P/D target block still in use")
                page = Page(ref, binding.for_role(role), mask, binding=binding)
                installed.append((layer, block, page))
        else:
            raw, physical, packed, pairs, size = worker._index(name, block)
            if size != ref.size:
                raise ValueError("HiSparse P/D indexer size mismatch")
            if local:
                pending_index[name].append((role, block, valid))
            else:
                reads.append(
                    (
                        binding.for_role(role),
                        plan.request_id,
                        (ref, raw, packed, physical, pairs),
                    )
                )
    check_local_sources()
    for name, tasks in pending_index.items():
        for batch, _ in _index_batches(worker, name, tasks):
            digests = _content_digests(
                (binding.adoption, claim.shards[role]) for role, _ in batch
            )
            for (_, data), digest in zip(batch, digests, strict=True):
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("D local indexer differs from P")
    gather_scoped(reads)
    if getattr(worker.transfer.store, "native_read_prebind", "lazy") != "lazy":
        first = (plan.local_tokens + layout.source_rows - 1) // layout.source_rows
        binding.adoption.prepare_native_reads(
            f"source/{name}/{q}"
            for q in reversed(range(first, len(plan.sources)))
            for name in layout.sources
        )
    return installed


def install(worker: PrefixWorker, plan: HandoffPlan):
    from hisparse_onload import DrainError

    store = worker.transfer.store
    metadata = plan.metadata(worker)
    try:
        claim = store.claim_request(
            plan.snapshot.ticket, plan.nonce, expected_metadata=metadata
        )
    except (TimeoutError, ConnectionError):
        claim = store.claim_request(
            plan.snapshot.ticket, plan.nonce, expected_metadata=metadata
        )
    binding = None
    try:
        if claim.metadata != metadata:
            raise ValueError("HiSparse P/D prompt, generation or layout mismatch")
        binding = _InstalledSnapshot(claim.adopt(), worker.transfer)
        pages = _prepare(worker, plan, claim, binding)
    except Exception as error:
        if getattr(error, "host_cache_drain_unknown", False) or getattr(
            error, "device_gather_drain_unknown", False
        ):
            worker.pd_quarantine.append((claim, binding))
            raise DrainError("HiSparse P/D transfer failed to drain") from error
        try:
            if binding is not None:
                binding.drain()
            claim.abort()
        except Exception:
            worker.pd_quarantine.append((claim, binding))
            raise
        raise

    try:
        claim.ack()
    except Exception:
        # Retry the same decision. An ambiguous ACK must never turn into abort.
        try:
            claim.ack()
        except Exception:
            worker.pd_quarantine.append((claim, binding))
            raise
    index = getattr(pages[0][0], "_row_index", None) if pages else None
    if getattr(index, "batch_history", False) is True:
        for (layer, _), group in groupby(
            pages, lambda item: (item[0], id(item[2].transfer))
        ):
            entries = []
            for _, block, page in group:
                page.users = 1
                entries.append((block, page))
            binding.readers += len(entries)
            layer.install_history(entries)
    else:
        for layer, block, page in pages:
            page.users = 1
            binding.readers += 1
            layer.install_page(block, page)
    try:
        binding.drop()
    except Exception:
        worker.pd_quarantine.append((claim, binding))
        raise
    worker.verified_pages[plan.request_id] = None
