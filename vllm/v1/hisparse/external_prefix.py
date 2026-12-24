# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-rank text-prefix exchange between compatible HiSparse workers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.v1.hisparse.external_source import SourceLayer
from vllm.v1.hisparse.request_handoff import (
    HandoffPlan,
    RequestSnapshot,
    install,
    matches_sources,
    publish,
)
from vllm.v1.hisparse.source_config import source_options, uses_external_prefix

if TYPE_CHECKING:
    from hisparse_onload import PageTransfer
    from yr.datasystem.hisparse import HiSparseStore, LogicalRef

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.hisparse.source import HiSparseSource
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrefixPage:
    key: str
    source_blocks: tuple[int, ...]
    index_blocks: tuple[int, ...]
    request_id: str
    position: int
    verify_only: bool = False


class PrefixLayout:
    def __init__(
        self, source_group, index_group, identity, *, pd=False, cache_prefixes=True
    ):
        self.pd, self.cache_prefixes = pd, cache_prefixes
        self.source_id, self.source_rows, self.sources = source_group
        self.index_id, self.index_rows, self.indexers = index_group
        self.rows = math.lcm(self.source_rows, self.index_rows)
        self.shards = {
            f"{kind}/{layer}/{i}"
            for kind, layers, rows in [
                ("source", self.sources, self.source_rows),
                ("index", self.indexers, self.index_rows),
            ]
            for layer in layers
            for i in range(self.rows // rows)
        }
        self.identity = json.dumps(
            (identity, self.source_rows, self.index_rows, sorted(self.shards)),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()

    @classmethod
    def from_config(cls, config: VllmConfig, caches: KVCacheConfig) -> PrefixLayout:
        model = config.model_config
        identity = (
            "vllm-hisparse-v1",
            model.model,
            model.revision,
            model.quantization,
            str(model.dtype),
            config.cache_config.cache_dtype,
            model.hf_config.to_json_string(use_diff=False),
            config.cache_config.get_resolved_kv_cache_layout().value,
        )
        groups = caches.kv_cache_groups
        sources = [(i, g) for i, g in enumerate(groups) if g.host_resident]
        indexers = [
            (i, g) for i, g in enumerate(groups) if g.role == "hisparse_indexer"
        ]
        if len(sources) != 1 or len(indexers) != 1 or indexers[0][1].host_resident:
            raise ValueError(
                "Joint HiSparse prefixes require one host group and one device "
                "indexer group."
            )
        (source_id, source), (index_id, index) = sources[0], indexers[0]
        if any(
            g.enable_kv_transfer
            for i, g in enumerate(groups)
            if i not in (source_id, index_id)
        ):
            raise ValueError(
                "External prefixes require sparse KV and indexer "
                "as the only transferable groups"
            )
        return cls(
            (source_id, source.block_size, tuple(sorted(source.layer_names))),
            (index_id, index.block_size, tuple(sorted(index.layer_names))),
            identity,
            pd=(source_options(config.kv_transfer_config) or {}).get(
                "hisparse_pd", False
            ),
            cache_prefixes=config.cache_config.enable_prefix_caching,
        )

    def keys(self, token_ids, cache_salt):
        prefix = hashlib.sha256(self.identity)
        prefix.update(json.dumps(cache_salt).encode())
        tokens = np.asarray(token_ids, dtype="<u4")
        keys = []
        for start in range(0, len(tokens) - self.rows + 1, self.rows):
            prefix.update(memoryview(tokens[start : start + self.rows]).cast("B"))
            keys.append(prefix.hexdigest())
        return tuple(keys)

    def page(self, key, index, block_ids, request_id, *, verify_only=False):
        start = index * self.rows

        def blocks(group, rows):
            result = tuple(
                block_ids[group][start // rows : (start + self.rows) // rows]
            )
            if len(result) != self.rows // rows or min(result) <= 0:
                raise RuntimeError("Missing allocated HiSparse prefix blocks")
            return result

        return PrefixPage(
            key,
            blocks(self.source_id, self.source_rows),
            blocks(self.index_id, self.index_rows),
            request_id,
            index,
            verify_only,
        )


class PrefixScheduler:
    def __init__(self, store: HiSparseStore, layout: PrefixLayout):
        self.store = store
        self.layout = layout
        self.keys = {}
        self.matches = {}
        self.failed = set()
        self.loads = {}
        self.sent_pages = {}
        self.manager = None
        self.snapshots = {}
        self.claims = {}
        self.dispatched = set()
        self.cancelled_tickets: list[str] = []

    def take_cancelled(self):
        tickets = tuple(self.cancelled_tickets)
        self.cancelled_tickets.clear()
        return tickets

    def _snapshot(self, request):
        rid = request.request_id
        if rid not in self.snapshots:
            self.snapshots[rid] = RequestSnapshot.parse(self.layout, request)
        return self.snapshots[rid]

    def _keys(self, request):
        if not self.layout.cache_prefixes:
            return ()
        if request.request_id not in self.keys:
            tokens = request.prompt_token_ids
            self.keys[request.request_id] = (
                self.layout.keys(tokens, request.cache_salt)
                if tokens is not None
                and not request.resumable
                and not request.lora_request
                and not request.has_encoder_inputs
                and request.prompt_embeds is None
                else ()
            )
        return self.keys[request.request_id]

    def match(self, request: Request, computed: int) -> tuple[int, bool]:
        unit = self.layout.rows
        snap = self._snapshot(request)
        if snap and not snap.publish:
            rid = request.request_id
            if rid in self.dispatched:
                return 0, False
            if computed % unit or computed > snap.length:
                raise ValueError("HiSparse D local prefix is not joint-block aligned")
            self.claims[rid] = computed
            count = snap.length - computed
            return count, bool(count)
        if (
            request.skip_reading_external_kv
            or request.request_id in self.failed
            or computed % unit
        ):
            return 0, False
        keys = self._keys(request)
        start = computed // unit
        stop = request.get_max_cache_hit_length(request.num_prompt_tokens) // unit
        candidates = keys[start:stop]
        self.matches.pop(request.request_id, None)
        if not candidates:
            return 0, False
        count = self.matched_pages(candidates)
        if count:
            self.matches[request.request_id] = (start, start + count)
        return count * unit, bool(count)

    def matched_pages(self, candidates):
        count = 0
        for record in self.store.resolve(candidates):
            if record is None or record.keys() != self.layout.shards:
                break
            count += 1
        return count

    def allocate(
        self, request: Request, blocks: KVCacheBlocks, num_external: int
    ) -> None:
        rid = request.request_id
        if rid in self.claims:
            local = self.claims.pop(rid)
            snap = self.snapshots[rid]
            if local + num_external != snap.length:
                raise ValueError("HiSparse request import length was truncated")
            self.loads[rid] = snap.plan(self.layout, rid, blocks.get_block_ids(), local)
            self.dispatched.add(rid)
            return
        if num_external:
            start, stop = self.matches.pop(request.request_id)
            if (stop - start) * self.layout.rows != num_external:
                raise RuntimeError("HiSparse import length changed after matching")
            ids = blocks.get_block_ids()
            keys = self._keys(request)
            self.loads[request.request_id] = tuple(
                self.layout.page(
                    keys[i], i, ids, request.request_id, verify_only=i < start
                )
                for i in range(stop)
            )
            self.sent_pages[request.request_id] = stop

    def commands(self, requests, scheduled):
        saves = []
        offers = []
        unit = self.layout.rows
        for req_id, start, count in scheduled:
            request = requests[req_id]
            snap = self._snapshot(request)
            if snap:
                if not snap.publish:
                    continue
                if (
                    req_id not in self.dispatched
                    and start < snap.length <= start + count
                ):
                    assert self.manager is not None
                    offers.append(
                        snap.plan(
                            self.layout, req_id, self.manager.get_block_ids(req_id)
                        )
                    )
                    self.dispatched.add(req_id)
            stop = min(start + count, request.num_prompt_tokens) // unit
            if stop <= start // unit:
                continue
            keys = self._keys(request)
            if keys:
                assert self.manager is not None
                ids = self.manager.get_block_ids(req_id)
                first = self.sent_pages.get(req_id, 0)
                if first > start // unit:
                    first = 0
                saves.extend(
                    self.layout.page(
                        keys[i], i, ids, req_id, verify_only=i < start // unit
                    )
                    for i in range(first, stop)
                )
                self.sent_pages[req_id] = stop
        loads, self.loads = self.loads, {}
        return loads, tuple(saves + offers)

    def finish(self, req_id):
        snap = self.snapshots.pop(req_id, None)
        sent = req_id in self.dispatched
        self.dispatched.discard(req_id)
        self.claims.pop(req_id, None)
        self.sent_pages.pop(req_id, None)
        self.keys.pop(req_id, None)
        self.failed.discard(req_id)
        self.matches.pop(req_id, None)
        self.loads.pop(req_id, None)
        return snap.receipt() if sent and snap and snap.publish else None


class PrefixBinding:
    def __init__(self, shards: LogicalRef):
        self.shards = shards
        self.readers = 1

    def hold(self):
        self.readers += 1

    def drop(self):
        if self.readers == 1:
            self.shards.release()
        self.readers -= 1


class PrefixWorker:
    @classmethod
    def bind_if_joint(
        cls,
        config: VllmConfig,
        caches: KVCacheConfig,
        transfer: PageTransfer,
        sources: dict[str, HiSparseSource],
        kv_caches: dict[str, torch.Tensor],
    ) -> PrefixWorker | None:
        if not uses_external_prefix(config):
            return None
        layout = PrefixLayout.from_config(config, caches)
        if layout.pd and not all(
            callable(getattr(transfer.store, method, None))
            for method in (
                "publish_request",
                "claim_request",
                "cancel_request",
                "request_status",
                "finish_request",
            )
        ):
            raise ValueError("HiSparse P/D requires a DataSystem request snapshot SDK")
        pages = {}
        for name, source in sources.items():
            if not isinstance(source, SourceLayer):
                raise TypeError(
                    "Joint HiSparse publication requires page-backed sources"
                )
            pages[name] = source
        return cls(
            layout,
            transfer,
            pages,
            {name: kv_caches[name] for name in layout.indexers},
            caches.num_blocks,
        )

    def __init__(
        self,
        layout: PrefixLayout,
        transfer: PageTransfer,
        sources: dict[str, SourceLayer],
        indexers: dict[str, torch.Tensor],
        num_device_blocks: int,
    ):
        self.layout = layout
        self.transfer = transfer
        if set(sources) != set(layout.sources) or set(indexers) != set(layout.indexers):
            raise ValueError(
                "HiSparse worker bindings are missing required prefix layers"
            )
        if any(layer.page_rows != layout.source_rows for layer in sources.values()):
            raise ValueError("HiSparse host block must equal the source kernel page")
        self.sources = sources
        self.guard = next(iter(sources.values())).guard
        self.indexers = indexers
        self.num_device_blocks = num_device_blocks
        for tensor in indexers.values():
            ratio, remainder = divmod(tensor.shape[0], num_device_blocks)
            if remainder or not ratio or not tensor[0].is_contiguous():
                raise ValueError(
                    "HiSparse indexer blocks must contain contiguous kernel pages"
                )
            if (
                ratio * tensor[0].numel() * tensor.element_size()
                > transfer.store.window_bytes
            ):
                raise ValueError(
                    "DataSystem window_bytes must accommodate one indexer block"
                )
        self.pending: tuple[PrefixPage | HandoffPlan, ...] = ()
        self.pd_tickets = deque()
        self.pd_quarantine = []
        self.verified_pages: dict[str, int | None] = {}
        self._undrained_holds: list[ExitStack] = []
        self.finished = set()
        self.failed = set()

    def _index(self, layer, block):
        tensor = self.indexers[layer]
        ratio = tensor.shape[0] // self.num_device_blocks
        if not 0 < block < self.num_device_blocks:
            raise ValueError("Invalid physical indexer block")
        from hisparse_onload import RowLayout

        view = tensor[block * ratio : (block + 1) * ratio]
        size = view[0].numel()
        raw = torch.as_strided(view, ((ratio - 1) * view.stride(0) + size,), (1,)).view(
            torch.uint8
        )
        row_bytes = size * view.element_size()
        physical = RowLayout.linear(1, row_bytes, view.stride(0) * view.element_size())
        packed = RowLayout.linear(1, row_bytes)
        return raw, physical, packed, [(i, i) for i in range(ratio)], ratio * row_bytes

    def _publish_candidate(self, page: PrefixPage):
        with self.transfer.store.prefix_candidate(
            page.key, roles=self.layout.shards
        ) as candidate:
            shards = {}
            for name in self.layout.sources:
                for i, block in enumerate(page.source_blocks):
                    role = f"source/{name}/{i}"
                    shards[role] = self.sources[name].share(
                        block, candidate.shard_id(role)
                    )
            for name in self.layout.indexers:
                for i, block in enumerate(page.index_blocks):
                    role = f"index/{name}/{i}"
                    data, physical, packed, pairs, size = self._index(name, block)
                    shards[role] = self.transfer.write(
                        candidate.shard_id(role), data, physical, packed, pairs, size
                    )
            winner = candidate.publish(shards, required_roles=self.layout.shards)
            return winner, candidate.matches

    def _bind_sources(self, page, binding):
        for name in self.layout.sources:
            for i, block in enumerate(page.source_blocks):
                self.sources[name].bind_public(
                    block, binding.shards[f"source/{name}/{i}"], binding
                )

    def _matches_local(self, page, shards):
        from hisparse_onload import write_blocks
        from hisparse_onload.private_tail import PrivateTail

        if shards.keys() != self.layout.shards:
            return False
        local_sources = []
        for name in self.layout.sources:
            source = self.sources[name]
            for i, block in enumerate(page.source_blocks):
                local = source.pages.get(block)
                ref = shards[f"source/{name}/{i}"]
                if local is None or local.valid != source.full_mask:
                    return False
                if isinstance(local.ref, PrivateTail):
                    source.guard.poll_seals(store=local.transfer.store)
                local_sources.append((local, ref))
        if not matches_sources(local_sources, self.transfer.store):
            return False
        for name in self.layout.indexers:
            for i, block in enumerate(page.index_blocks):
                raw, physical, packed, pairs, size = self._index(name, block)
                ref = shards[f"index/{name}/{i}"]
                if size != ref.size or not ref.digest:
                    return False
                payload = bytearray(size)
                write_blocks(
                    raw, payload, physical, packed, pairs, mapped=self.transfer.mapped
                ).wait()
                if hashlib.sha256(payload).hexdigest() != ref.digest:
                    return False
        return True

    def cancel_handoffs(self, tickets):
        store = self.transfer.store
        for ticket in tickets:
            if ticket in self.pd_tickets and store.cancel_request(ticket):
                store.finish_request(ticket)
                self.pd_tickets.remove(ticket)

    def clean_handoffs(self, limit=None):
        store = self.transfer.store
        count = len(self.pd_tickets)
        for _ in range(min(limit, count) if limit is not None else count):
            ticket = self.pd_tickets[0]
            if store.request_status(ticket) in ("acked", "aborted", "cancelled"):
                store.finish_request(ticket)
                self.pd_tickets.popleft()
            else:
                self.pd_tickets.rotate(-1)

    def flush(self):
        pages, self.pending = self.pending, ()
        if self.layout.pd and any(isinstance(p, HandoffPlan) for p in pages):
            self.clean_handoffs(limit=2)
            self._publish_prefix([p for p in pages if isinstance(p, PrefixPage)])
            for offer in pages:
                if isinstance(offer, HandoffPlan):
                    publish(self, offer)
                    self.pd_tickets.append(offer.snapshot.ticket)
        elif pages:
            self._publish_prefix(pages)

    def _publish_prefix(self, pages):
        if not pages:
            return
        from hisparse_onload.prefix_snapshot import PrefixLookup

        lookup = PrefixLookup(self.transfer.store, (p.key for p in pages))
        manifests = lookup.manifests()
        for page in pages:
            req_id = page.request_id
            verified = self.verified_pages.get(req_id, 0)
            if verified is None:
                continue
            self.verified_pages[req_id] = None
            # Recomputed requests restart verification from their first page.
            if page.position and page.position != verified:
                continue
            existing = manifests[page.key]
            if existing is None:
                if page.verify_only:
                    continue
                manifests[page.key], matches = self._publish_candidate(page)
                if not matches:
                    continue
            elif not self._matches_local(page, existing):
                continue
            try:
                binding = PrefixBinding(lookup.retain(page.key))
            except KeyError:
                continue
            try:
                self._bind_sources(page, binding)
                self.verified_pages[req_id] = page.position + 1
            finally:
                binding.drop()

    def _index_reads(self, imports):
        for page, binding in imports:
            for name in self.layout.indexers:
                for i, block in enumerate(page.index_blocks):
                    raw, physical, packed, pairs, size = self._index(name, block)
                    ref = binding.shards[f"index/{name}/{i}"]
                    if size != ref.size:
                        raise ValueError("HiSparse indexer size mismatch")
                    yield ref, raw, packed, physical, pairs

    def _load_request(self, req_id, pages):
        from hisparse_onload import DrainError
        from hisparse_onload.prefix_snapshot import PrefixLookup

        if self.verified_pages.get(req_id, 0) is None:
            raise ValueError("Request history previously diverged")
        if any(
            req_id != page.request_id or page.position != position
            for position, page in enumerate(pages)
        ):
            raise ValueError("Noncontiguous HiSparse prefix import")
        lookup = PrefixLookup(self.transfer.store, (p.key for p in pages))
        imports = []
        with ExitStack() as holds:
            for page in pages:
                binding = PrefixBinding(lookup.retain(page.key))
                holds.callback(binding.drop)
                if binding.shards.keys() != self.layout.shards:
                    raise ValueError("Missing HiSparse prefix dependency")
                if page.verify_only:
                    if not self._matches_local(page, binding.shards):
                        raise ValueError(
                            "Local prefix bytes differ from the public history"
                        )
                else:
                    imports.append((page, binding))
            if imports:
                try:
                    self.transfer.gather_batch(
                        self._index_reads(imports), request_id=req_id
                    )
                except DrainError:
                    self._undrained_holds.append(holds.pop_all())
                    raise
                for page, binding in imports:
                    self._bind_sources(page, binding)
            self.verified_pages[req_id] = len(pages)

    def load(self, requests):
        from hisparse_onload import DrainedWriteError, DrainError

        for req_id, pages in requests.items():
            if isinstance(pages, HandoffPlan):
                if pages.request_id != req_id or pages.snapshot.publish:
                    raise ValueError("Invalid HiSparse P/D import command")
                synchronous = pages.local_tokens == pages.snapshot.length
                try:
                    install(self, pages)
                except DrainError:
                    raise
                except (KeyError, ValueError, BufferError, RuntimeError) as exc:
                    if synchronous or self.pd_quarantine:
                        raise
                    self.failed.add(req_id)
                    self.verified_pages[req_id] = None
                    logger.warning(
                        "HiSparse P/D import failed for %s: %s",
                        req_id,
                        type(exc).__name__,
                    )
                if not synchronous:
                    self.finished.add(req_id)
                continue
            try:
                self._load_request(req_id, tuple(pages))
            except (BufferError, KeyError, ValueError, DrainedWriteError) as exc:
                if (
                    isinstance(exc, BufferError)
                    and getattr(exc, "window_reservation_failed", False) is not True
                ):
                    raise
                self.verified_pages[req_id] = None
                self.failed.add(req_id)
            self.finished.add(req_id)

    def drain(self):
        result = self.finished, self.failed
        self.finished, self.failed = set(), set()
        return result
