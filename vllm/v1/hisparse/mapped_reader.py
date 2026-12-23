# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One fixed device address table per source layer, updated outside capture."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

import torch

from vllm.v1.hisparse.plan_export import MissRows, check_host_io

if TYPE_CHECKING:
    from vllm.v1.hisparse.external_source import Page


class MappedPageReader:
    def __init__(
        self, pool, blocks, page_rows, row_bytes, *, graph=False, counters=None
    ):
        self.pool = pool
        self.page_rows = page_rows
        self.width = row_bytes
        self.table = torch.zeros(
            (blocks, 1 + (page_rows + 31) // 32), dtype=torch.int64, device=pool.device
        )
        self.valid = torch.ones((), dtype=torch.int32, device=pool.device)
        self.dirty: dict[int, Page | None] = {}
        self.bindings: dict[int, tuple] = {}
        self.staged = None
        self.stream = torch.cuda.current_stream(pool.device) if pool.cuda else None
        self.last_use = self.completed = None
        self.claims = None
        self.epoch = 0
        self.generation = torch.zeros((), dtype=torch.int64, device=pool.device)
        self.capture = graph
        self.graph = self.graph_key = None
        self.counters = counters

    def close(self):
        if self.bindings:
            raise RuntimeError("Cannot close a live mapped source")
        self.dirty.clear()
        self.staged = None
        self.graph = self.graph_key = None

    def update(self, block: int, page: Page | None) -> None:
        self.dirty[block] = page
        self.staged = None

    def _entry(self, page):
        if page is None:
            return [0] * self.table.size(1)
        if id(page) not in self.bindings:
            if page.ref.size != self.page_rows * self.width:
                raise ValueError("Mapped HiSparse source has the wrong page size")
            binding = self.pool.bind_addresses(page.transfer.store, [page.ref])
            self.bindings[id(page)] = binding, None
        mapping, _ = self.bindings[id(page)]
        return [mapping.addresses[0]] + [
            (page.valid >> i) & 0xFFFFFFFF for i in range(0, self.page_rows, 32)
        ]

    def prepare(self):
        if not self.dirty or self.staged is not None:
            return
        self.staged = torch.tensor(
            [[block, *self._entry(page)] for block, page in self.dirty.items()],
            dtype=torch.int64,
            device="cpu",
            pin_memory=self.pool.cuda,
        )
        if self.counters is not None:
            self.counters["published_blocks"] += len(self.dirty)

    def _publish(self):
        self.prepare()
        if self.staged is None:
            return
        staged = self.staged.to(self.pool.device, non_blocking=True)
        self.table.index_copy_(0, staged[:, 0], staged[:, 1:])
        self.dirty.clear()
        self.staged = None

    def retire(self, page):
        from hisparse_onload import DrainError

        if self.stream is None or id(page) not in self.bindings:
            return
        if self.last_use is None:
            try:
                self.last_use = self.stream.record_event()
            except BaseException as exc:
                raise DrainError("Cannot fence mapped HiSparse reads") from exc
        self.bindings[id(page)] = self.bindings[id(page)][0], self.last_use

    def release(self, page, *, drain):
        from hisparse_onload import DrainError

        pair = self.bindings.get(id(page))
        if pair is None:
            return True
        binding, event = pair
        try:
            if event is not None and event is not self.completed:
                if drain:
                    event.synchronize()
                elif not event.query():
                    return False
                self.completed = event
            binding.close()
        except BaseException as exc:
            raise DrainError("Cannot retire mapped HiSparse page") from exc
        del self.bindings[id(page)]
        return True

    def gather(self, destination: torch.Tensor, rows: MissRows) -> None:
        check_host_io(destination)
        batch, k = rows.source.shape
        if (
            rows.destination.shape != (batch, k)
            or rows.counts.shape != (batch,)
            or k < 1
            or any(
                x.device != self.pool.device
                or x.dtype != torch.int32
                or not x.is_contiguous()
                for x in (rows.source, rows.destination, rows.counts)
            )
            or destination.device != self.pool.device
            or destination.ndim != 3
            or destination.stride(2) != 1
            or destination.stride(1) != destination.size(2)
            or destination.stride(0) < destination.size(1) * destination.size(2)
            or destination.size(2) * destination.element_size() != self.width
        ):
            raise ValueError("Invalid mapped HiSparse row layout")
        if batch == 0:
            return
        if self.stream is not None:
            current = torch.cuda.current_stream(self.pool.device)
            if current != self.stream:
                current.wait_stream(self.stream)
                self.stream = current
        self._publish()
        hot = destination.view(torch.uint8)
        if self.stream is None:
            self._reference(rows, hot)
        else:
            self.last_use = None
            self._device(rows, hot)
        if self.counters is not None:
            self.counters["device_plans"] += 1

    def _device(self, rows, hot):
        from vllm.v1.hisparse.mapped_kernel import gather

        slots = hot.size(0) * hot.size(1)
        if self.claims is None or self.claims.numel() < slots:
            self.graph = self.graph_key = None
            self.claims = torch.zeros(slots, dtype=torch.int64, device=hot.device)
        if self.epoch == (1 << 31) - 1:
            self.claims.zero_()
            self.generation.zero_()
            self.epoch = 0
        self.epoch += 1

        def launch():
            gather(
                rows,
                self.table,
                hot,
                self.valid,
                self.page_rows,
                self.claims,
                self.generation,
            )

        if not self.capture or self.stream == torch.cuda.default_stream(
            self.pool.device
        ):
            launch()
            return
        key = (
            rows.source.data_ptr(),
            rows.destination.data_ptr(),
            rows.counts.data_ptr(),
            rows.source.shape,
            hot.data_ptr(),
            hot.shape,
            hot.stride(),
        )
        if key != self.graph_key:
            launch()
            if self.graph is None:
                self.graph_key = key
            return
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                launch()
            finally:
                graph.capture_end()
            self.graph = graph
            if self.counters is not None:
                self.counters["captures"] += 1
        self.graph.replay()
        if self.counters is not None:
            self.counters["replays"] += 1

    def _reference(self, rows, hot):
        destinations = {}
        for b, n in enumerate(rows.counts.tolist()):
            if not 0 <= n <= rows.source.shape[1]:
                raise ValueError("Invalid mapped miss count")
            for i in range(n):
                dst = int(rows.destination[b, i])
                if dst < 0:
                    continue
                src = int(rows.source[b, i])
                if destinations.setdefault(dst, src) != src:
                    raise ValueError("Different HiSparse rows target the same hot slot")
                block, off = divmod(src, self.page_rows)
                if not 0 < block < len(self.table) or dst >= hot.size(0) * hot.size(1):
                    raise ValueError("Invalid mapped source or target")
                entry = self.table[block]
                if not entry[0] or not (int(entry[1 + off // 32]) >> (off % 32)) & 1:
                    raise ValueError("Missing or unwritten mapped row")
                ptr = int(entry[0]) + off * self.width
                ctypes.memmove(
                    hot[divmod(dst, hot.size(1))].data_ptr(), ptr, self.width
                )
