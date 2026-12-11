# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend that keeps host KV pages in DataSystem: ``hisparse_config.onload_backend = "datasystem"``.

The residency resolver and the post-write invalidation stay native. The four host-pool operations of a runtime go
through DataSystem instead:

- the two gathers read a plan back once per step, group its rows by page and move only those rows;
- device-to-host block copies land in a pinned arena and are appended to the page they name;
- host-to-device block copies read the page from DataSystem into the arena first.

Performance rules:
- Reading a plan is one device-to-host copy followed by a host wait on the copy stream. That is why this
  backing is opt-in and eager: it trades one host wait per gathered layer for a host footprint bounded by the
  DataSystem budget instead of the full KV size.
- A write waits for its own copies before it commits, so a page never advances past rows that are not in host
  memory. One commit happens per written page per step.
- The logical host pool is virtual address space. Nothing reads or writes it: it is never pinned and never
  resident. Page bytes live in the DataSystem window; copies pass through one pinned arena reused by every step.

Optional environment: ``VLLM_HISPARSE_ONLOAD_BUDGET_MIB`` bounds the bytes fetched per step (default 64);
``VLLM_HISPARSE_ONLOAD_FETCH`` names a callable by qualified name that completes pending transfers;
``VLLM_HISPARSE_ONLOAD_WORKER`` is ``host:port`` of a DataSystem worker that holds the finished pages of
every host: a finished page then goes to the worker before it counts as shared, and a page that left the
window is read back from the worker, so the process keeps no page beyond the window;
``VLLM_HISPARSE_ONLOAD_PAGE_SHARDS`` is the number of layer shards of a complete page, which is when a page is
published for other requests (default 0: shards stay private to the request that wrote them).
"""
from __future__ import annotations

import ctypes
import os
from typing import Any, Callable, Optional

import numpy as np
import torch

from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.hisparse.backend import CUDAHiSparseBackend, HiSparseRuntime
from vllm.v1.hisparse.onload import pooled_store
from vllm.v1.hisparse.types import SparseKVHostWrite

from yr.datasystem.hisparse_onload.contract import RowLayout
from yr.datasystem.hisparse_onload.native_backend import NativeBackend
from yr.datasystem.hisparse_onload.page_directory import PageDirectory
from yr.datasystem.hisparse_onload.page_ingest import PageIngestor

DEFAULT_BUDGET_MIB = 64
STAGED_PAGES_PER_LAYER = 256


def source_layout(block_size: int, row_bytes: int) -> RowLayout:
    """Page layout of a host cache: linear rows, or the 64-row compressed page with a scale plane."""
    if (block_size, row_bytes) == (64, 584):
        return RowLayout.deepseek_v4_c4()
    return RowLayout.linear(block_size, row_bytes)


def extent_bytes(tensor: torch.Tensor) -> int:
    """Bytes from the first element to the last one of a strided view."""
    spans = [(size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())]
    return (sum(spans) + 1) * tensor.element_size()


def host_array(tensor: torch.Tensor) -> np.ndarray:
    """Byte view over a CPU tensor's whole extent; writes land in the tensor."""
    pointer = ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
    return np.ctypeslib.as_array(pointer, shape=(extent_bytes(tensor),))


def zero_rows(tensor: torch.Tensor) -> Callable[[np.ndarray], None]:
    block_size = tensor.shape[1]

    def zero(rows: np.ndarray) -> None:
        tensor[rows // block_size, rows % block_size, :] = 0

    return zero


class _PooledCacheOps:
    """Native cache ops whose two host-pool gathers go through the pooled page store."""

    def __init__(self, native: Any, store: pooled_store.PooledPageStore):
        self._native = native
        self._store = store

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)

    def hisparse_gather_compact(self, host_cache, hot_cache, miss_global_indices, miss_hot_indices,
                                miss_counts) -> None:
        counts, source, target = (tensor.cpu().numpy() for tensor in
                                  (miss_counts, miss_global_indices, miss_hot_indices))
        block_size, row_width = hot_cache.shape[1], hot_cache.shape[2]
        pairs = pooled_store.compact_pairs(source[:counts.size], target[:counts.size], counts)
        self._deliver(host_cache, hot_cache, pairs, block_size,
                      pooled_store.strided_layout(block_size, row_width * hot_cache.element_size(),
                                                  hot_cache.stride(0) * hot_cache.element_size()))

    def hisparse_gather_plan(self, host_cache, staged, row_ids, dst_rows, miss_mask) -> None:
        source, target, mask = (tensor.cpu().numpy()[0] for tensor in (row_ids, dst_rows, miss_mask))
        block_size, row_width = staged.shape[1], staged.shape[2]
        pairs = pooled_store.masked_pairs(source, target, mask)
        self._deliver(host_cache, staged, pairs, block_size, RowLayout.linear(block_size, row_width *
                                                                             staged.element_size()))

    def _deliver(self, host_cache, destination, pairs: np.ndarray, block_size: int,
                 dst_layout: RowLayout) -> None:
        row_bytes = host_cache.shape[1] * host_cache.element_size()
        target = destination if destination.device.type != "cpu" else host_array(destination)
        status = self._store.deliver(host_cache.data_ptr(), pairs, source_layout(block_size, row_bytes), target,
                                     dst_layout, destination.shape[0] * destination.shape[1], zero_rows(destination))
        if status != 0:
            raise RuntimeError(f"HiSparse pooled gather stopped with status {status.name}.")


def _page_source(backend, fetch_name: Optional[str], worker: Optional[str]) -> Optional[Callable]:
    """The fetch hook: a callable named by qualified name, or the DataSystem worker that holds finished pages."""
    if worker is None:
        return None if fetch_name is None else resolve_obj_by_qualname(fetch_name)
    from yr.datasystem.hisparse_onload.datasystem_source import DataSystemSource

    host, port = worker.rsplit(":", 1)
    return DataSystemSource.connect(backend, host, int(port))


class PooledHiSparseBackend(CUDAHiSparseBackend):
    """One DataSystem-backed page store per process; each runtime gets its own gather proxy."""

    supports_shared_host_pool = False

    def __init__(self) -> None:
        worker = os.environ.get("VLLM_HISPARSE_ONLOAD_WORKER")
        backend = NativeBackend(external_backing=worker is not None)
        self.store = pooled_store.PooledPageStore(
            backend,
            byte_budget=int(os.environ.get("VLLM_HISPARSE_ONLOAD_BUDGET_MIB", DEFAULT_BUDGET_MIB)) << 20,
            fetch=_page_source(backend, os.environ.get("VLLM_HISPARSE_ONLOAD_FETCH"), worker))
        self._pool: tuple[int, int] | None = None
        self._ingestors: dict[int, PageIngestor] = {}
        self._page_shards = int(os.environ.get("VLLM_HISPARSE_ONLOAD_PAGE_SHARDS", "0"))
        self._arena: torch.Tensor | None = None

    def allocate_host_pool(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        backing = torch.empty(size, dtype=torch.int8, device="cpu")
        self._pool = (backing.data_ptr(), backing.data_ptr() + size)
        return backing, backing

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        return _PooledCacheOps(super().create_cache_ops(runtime), self.store)

    def swap_blocks_batch(self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor,
                          host_writes=None) -> None:
        """Copies that touch the logical pool pass through the arena: writes are appended, reads are fetched."""
        writes = list(host_writes) if host_writes is not None else [None] * src.numel()
        if len(writes) != src.numel():
            raise RuntimeError("HiSparse pooled backing needs one page identity per block copy.")
        base, end = self._pool or (0, 0)
        sources, destinations, lengths = src.cpu().numpy(), dst.cpu().numpy(), sizes.cpu().numpy()
        landing: list[tuple[int, Any, int]] = []
        leaving: list[tuple[int, Any, int]] = []
        offset = 0
        for index, write in enumerate(writes):
            if write is None:
                continue
            if base <= destinations[index] < end:
                landing.append((index, write, offset))
            elif base <= sources[index] < end:
                leaving.append((index, write, offset))
            else:
                continue
            offset += int(lengths[index])
        if not landing and not leaving:
            super().swap_blocks_batch(src, dst, sizes)
            return
        arena = self._landing_space(offset)
        view = arena.numpy()
        sources, destinations = sources.copy(), destinations.copy()
        for index, write, start in leaving:
            sources[index] = arena.data_ptr() + start
            self._restore(write, view[start:start + int(lengths[index])])
        for index, write, start in landing:
            destinations[index] = arena.data_ptr() + start
        super().swap_blocks_batch(torch.from_numpy(sources), torch.from_numpy(destinations), sizes)
        if landing:
            torch.accelerator.current_stream().synchronize()
            for index, write, start in landing:
                payload = view[start:start + int(lengths[index])]
                row_bytes = payload.size // write.num_rows
                status = self._ingestor(write, row_bytes).append(write.logical_page, write.page_hash, write.shard,
                                                                 write.row_offset, payload)
                if status != 0:
                    raise RuntimeError(f"HiSparse pooled write stopped with status {status.name}.")

    def _landing_space(self, size: int) -> torch.Tensor:
        """The pinned arena, grown to hold the largest step so far."""
        if self._arena is None or self._arena.numel() < size:
            self._arena = torch.empty(max(size, 1 << 20), dtype=torch.uint8, device="cpu").pin_memory()
        return self._arena

    def _ingestor(self, write: SparseKVHostWrite, row_bytes: int) -> PageIngestor:
        """One ingestor per layer: its directory is the one the layer's gather reads."""
        ingestor = self._ingestors.get(write.cache_id)
        if ingestor is None:
            directory = self.store.directories.setdefault(write.cache_id, PageDirectory())
            ingestor = PageIngestor(self.store.backend, directory, write.page_tokens, row_bytes,
                                    STAGED_PAGES_PER_LAYER, self._page_shards, source=self.store.source)
            self._ingestors[write.cache_id] = ingestor
        return ingestor

    def _restore(self, write: SparseKVHostWrite, target: np.ndarray) -> None:
        row_bytes = target.size // write.num_rows
        layout = RowLayout.linear(write.page_tokens, row_bytes)
        rows = np.arange(write.page_tokens)
        pairs = np.column_stack((rows + write.logical_page * write.page_tokens, rows))
        status = self.store.deliver(write.cache_id, pairs, layout, target, layout, write.page_tokens, None)
        if status != 0:
            raise RuntimeError(f"HiSparse pooled restore stopped with status {status.name}.")
