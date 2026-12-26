# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-rank text-prefix exchange between compatible HiSparse workers."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.v1.hisparse.external_source import SourceLayer
from vllm.v1.hisparse.source_config import uses_external_prefix

if TYPE_CHECKING:
    from hisparse_onload import PageTransfer
    from yr.datasystem.hisparse import HiSparseStore, LogicalRef

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.hisparse.source import HiSparseSource
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


@dataclass(frozen=True)
class PrefixPage:
    key: str
    source_blocks: tuple[int, ...]
    index_blocks: tuple[int, ...]
    request_id: str
    position: int
    verify_only: bool = False


class PrefixLayout:
    def __init__(self, source_group, index_group, identity):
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

    def _keys(self, request):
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
        unit = self.layout.rows
        for req_id, start, count in scheduled:
            request = requests[req_id]
            stop = min(start + count, request.num_prompt_tokens) // unit
            if stop <= start // unit:
                continue
            keys = self._keys(request)
            if keys:
                # A P/D receiver can include P's first sampled token in its input.
                stop = min(stop, len(keys))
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
        return loads, tuple(saves)

    def finish(self, req_id):
        self.sent_pages.pop(req_id, None)
        self.keys.pop(req_id, None)
        self.failed.discard(req_id)
        self.matches.pop(req_id, None)
        self.loads.pop(req_id, None)


class PrefixBinding:
    def __init__(self, shards: LogicalRef):
        self.shards = shards
        self.readers = 1
        self.release_reads = None

    def hold(self):
        self.readers += 1

    def drop(self):
        if self.readers == 1:
            if self.release_reads is not None:
                self.release_reads()
                self.release_reads = None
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
        self._retain_reads = getattr(transfer, "retain_read_cache", None)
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
        self.pending: tuple[PrefixPage, ...] = ()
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
        for name in self.layout.sources:
            source = self.sources[name]
            for i, block in enumerate(page.source_blocks):
                local = source.pages.get(block)
                ref = shards[f"source/{name}/{i}"]
                if local is None or local.valid != source.full_mask:
                    return False
                if isinstance(local.ref, PrivateTail):
                    source.guard.poll_seals(drain=True)
                if local.extent_index is not None:
                    with local.transfer.store.acquire_read(local.ref) as lease:
                        data = local.view(lease.view, source.page_bytes)
                        if (
                            ref.size != len(data)
                            or hashlib.sha256(data).hexdigest() != ref.digest
                        ):
                            return False
                elif (ref.digest, ref.size) != (local.ref.digest, local.ref.size):
                    return False
        for name in self.layout.indexers:
            for i, block in enumerate(page.index_blocks):
                raw, physical, packed, pairs, size = self._index(name, block)
                ref = shards[f"index/{name}/{i}"]
                if size != ref.size:
                    return False
                payload = bytearray(size)
                write_blocks(
                    raw, payload, physical, packed, pairs, mapped=self.transfer.mapped
                ).wait()
                if hashlib.sha256(payload).hexdigest() != ref.digest:
                    return False
        return True

    def _retain(self, lookup, key):
        binding = PrefixBinding(lookup.retain(key))
        try:
            if self._retain_reads is not None:
                binding.release_reads = self._retain_reads(binding.shards.values())
        except BaseException:
            self._drop_temporary(binding)
            raise
        return binding

    def _drop_temporary(self, binding):
        try:
            binding.drop()
        except Exception:
            self.guard.prefix_releases.append(binding)
            raise

    def flush(self):
        pages, self.pending = self.pending, ()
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
                binding = self._retain(lookup, page.key)
            except KeyError:
                continue
            try:
                self._bind_sources(page, binding)
                self.verified_pages[req_id] = page.position + 1
            finally:
                self._drop_temporary(binding)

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
                binding = self._retain(lookup, page.key)
                holds.callback(self._drop_temporary, binding)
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
        from hisparse_onload import DrainedWriteError

        for req_id, pages in requests.items():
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
