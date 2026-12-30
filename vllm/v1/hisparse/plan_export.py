# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export a resolver plan only when the source needs host-side I/O."""

from __future__ import annotations

import os
import threading
from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import torch


def check_host_io(tensor: torch.Tensor) -> None:
    if tensor.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("HiSparse host I/O cannot run inside CUDA graph capture")


@dataclass(frozen=True, slots=True)
class MissRows:
    source: torch.Tensor
    destination: torch.Tensor
    counts: torch.Tensor
    storage: torch.Tensor | None = None
    host_storage: torch.Tensor | None = None

    @classmethod
    def bind(
        cls, buffer: torch.Tensor, host_storage: torch.Tensor | None = None
    ) -> MissRows:
        """Partition a disjoint microbatch slab into three native kernel outputs."""
        batch, stride = buffer.shape
        capacity = stride // 2
        if stride % 2 != 1 or not buffer.is_contiguous():
            raise ValueError("Invalid HiSparse resolver buffer")
        flat = buffer.view(-1)
        n = batch * capacity
        return cls(
            flat[:n].view(batch, capacity),
            flat[n : 2 * n].view(batch, capacity),
            flat[2 * n :],
            flat,
            host_storage,
        )


class HostPlanExporter:
    """One synchronous D2H snapshot per plan, shared by all follower layers."""

    def __init__(
        self,
        mode: str = "auto",
        max_bytes: int = 128 * 1024,
        *,
        device_fast_path: bool = True,
    ):
        if mode not in ("auto", "compact", "packed", "uva") or max_bytes <= 0:
            raise ValueError("Invalid HiSparse plan export mode or size")
        self.device_fast_path = device_fast_path
        self._pack_pairs = None
        if os.getenv("HISPARSE_PACK_MISSES") == "1":
            from hisparse_onload.cpu_plan import pack_misses

            self._pack_pairs = pack_misses
        self.mode = mode
        self.max_bytes = max_bytes
        self._scratch = threading.local()
        self.counters: Counter[str] | None = None

    def try_device_only(self, counts: torch.Tensor) -> bool:
        if not self.device_fast_path:
            return False
        torch._assert_async((counts == 0).all(), "Unexpected HiSparse host miss")
        if self.counters is not None:
            self.counters["device_only_plans"] += 1
        return True

    def _snapshot(
        self, fields: list[torch.Tensor], packed: torch.Tensor | None = None
    ) -> list[np.ndarray] | None:
        for t in fields:
            if t.device != fields[0].device or t.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise TypeError("Expected integer HiSparse row metadata")
        size = sum(t.numel() for t in fields)
        width = max(t.element_size() for t in fields)
        if self.mode == "compact" or (
            self.mode in ("auto", "uva") and size * width > self.max_bytes
        ):
            if self.counters is not None:
                self.counters["compact_plans"] += 1
            return None
        if self.counters is not None:
            self.counters["packed_plans"] += 1
            self.counters["packed_input_bytes"] += size * width
            self.counters["direct_slabs"] += int(packed is not None)
        if not fields[0].is_cuda:
            return [t.numpy() for t in fields]

        if packed is None:
            packed = torch.cat([t.reshape(-1) for t in fields])
        scratch = getattr(self._scratch, "buffer", None)
        if scratch is None or scratch.dtype != packed.dtype or scratch.numel() < size:
            scratch = torch.empty_like(packed, device="cpu", pin_memory=True)
            if size * width <= self.max_bytes or (
                self.mode == "packed" and size * width <= 16 << 20
            ):
                self._scratch.buffer = scratch
        # The returned lists own their data before the next export reuses scratch.
        snapshot = scratch[:size].copy_(packed).numpy()
        offset = 0
        arrays = []
        for t in fields:
            arrays.append(snapshot[offset : offset + t.numel()].reshape(t.shape))
            offset += t.numel()
        return arrays

    def decode(
        self,
        rows: MissRows,
        *,
        requests=None,
        states=None,
        array_min=0,
        native_pairs=False,
    ):
        started = (
            perf_counter_ns()
            if self.counters is not None and rows.source.is_cuda
            else 0
        )
        result = self._decode(rows, requests, states, array_min, native_pairs, started)
        if started and self.counters is not None:
            self.counters["plan_ns"] += perf_counter_ns() - started
        return result

    def _decode(self, rows, requests, states, array_min, native_pairs, started):
        source, destination, counts = rows.source, rows.destination, rows.counts
        check_host_io(source)
        batch, capacity = source.shape
        if destination.shape != source.shape or counts.shape != (batch,):
            raise ValueError("Inconsistent HiSparse decode row plan")
        fields = [source, destination, counts]
        if requests is not None:
            if (
                requests.ndim != 1
                or requests.numel() < batch
                or states is None
                or states.ndim != 1
            ):
                raise ValueError("Missing HiSparse request to state mapping")
            fields.extend((requests[:batch], states))
        dtype = (
            np.int32
            if native_pairs and source.dtype == destination.dtype == torch.int32
            else np.int64
        )
        if rows.host_storage is not None:
            if (
                self.mode != "uva"
                or requests is not None
                or not source.is_cuda
                or rows.host_storage.shape != (batch, 2 * capacity + 1)
            ):
                raise ValueError("Unexpected mapped HiSparse row plan")
            # Replace the blocking D2H snapshot with the same producer boundary.
            host = MissRows.bind(rows.host_storage)
            torch.cuda.current_stream(source.device).synchronize()
            snapshot = [
                host.source.numpy(),
                host.destination.numpy(),
                host.counts.numpy(),
            ]
            if self.counters is not None:
                self.counters["uva_plans"] += 1
                self.counters["uva_output_bytes"] += 4 * (
                    batch + 2 * int(snapshot[2].sum())
                )
        else:
            if self.mode == "uva" and source.is_cuda:
                raise ValueError("Mapped HiSparse row plan missing host storage")
            snapshot = self._snapshot(
                fields, rows.storage if requests is None else None
            )
        if snapshot is None:
            columns = torch.arange(capacity, device=counts.device)
            selected = (columns < counts[:, None]) & (source >= 0) & (destination >= 0)
            if requests is None:
                pairs = torch.stack((source, destination), dim=-1)[selected]
                if array_min and len(pairs) >= array_min:
                    return np.ascontiguousarray(pairs.cpu().numpy(), dtype=dtype)
                return pairs.tolist()
            row, col = selected.nonzero(as_tuple=True)
            active = requests.index_select(0, row).long()
            assert states is not None
            slots = states.index_select(0, active)
            return torch.stack(
                (source[row, col], destination[row, col], slots), dim=-1
            ).tolist()

        src, dst, valid = snapshot[:3]
        if started and self.counters is not None:
            self.counters["plan_wait_ns"] += perf_counter_ns() - started
        width = int(valid.max(initial=0))
        shortest = int(valid.min(initial=width))
        if width > capacity or shortest < 0:
            raise ValueError("Invalid HiSparse swap counts")
        if not width:
            return []
        if (
            self._pack_pairs is not None
            and requests is None
            and native_pairs
            and array_min
            and batch * width >= 128
        ):
            count = batch * width if shortest == width else int(valid.sum())
            packed = self._pack_pairs(src, dst, valid, count)
            if packed is not None:
                if self.counters is not None:
                    self.counters["native_miss_plans"] += 1
                    self.counters["native_miss_pairs"] += len(packed)
                return packed if len(packed) >= array_min else packed.tolist()
        if (
            requests is None
            and array_min
            and shortest == width
            and batch * width >= array_min
        ):
            result = np.empty((batch, width, 2), dtype=dtype)
            result[:, :, 0] = src[:, :width]
            result[:, :, 1] = dst[:, :width]
            if result.min() >= 0:
                if self.counters is not None:
                    self.counters["uniform_miss_plans"] += 1
                return result.reshape(-1, 2)
        if requests is None and array_min and batch * width >= 32768:
            count = int(valid.sum())
            if count >= array_min:
                # Avoid a dense mask and two int64 index arrays on ragged batches.
                output_pairs = np.empty((count, 2), dtype=dtype)
                start = 0
                for i, n in enumerate(valid.tolist()):
                    if n:
                        output_pairs[start : start + n, 0] = src[i, :n]
                        output_pairs[start : start + n, 1] = dst[i, :n]
                        start += n
                if output_pairs.min() < 0:
                    output_pairs = output_pairs[(output_pairs >= 0).all(axis=1)]
                if self.counters is not None:
                    self.counters["ragged_miss_plans"] += 1
                return (
                    output_pairs
                    if len(output_pairs) >= array_min
                    else output_pairs.tolist()
                )
        selected = (
            (np.arange(width) < valid[:, None])
            & (src[:, :width] >= 0)
            & (dst[:, :width] >= 0)
        )
        row, col = np.nonzero(selected)
        output = [src[row, col], dst[row, col]]
        if requests is None and array_min and len(row) >= array_min:
            return np.stack(output, axis=1, dtype=dtype)
        if requests is not None:
            req, slots = snapshot[3:]
            ids = req[row]
            if np.any((ids < 0) | (ids >= slots.size)):
                raise IndexError("Invalid HiSparse request index for a miss")
            output.append(slots[ids])
        return np.column_stack(output).tolist()

    def prefill(self, source, destination, mask, *, page_rows):
        check_host_io(source)
        if source.shape != destination.shape or mask.shape != source.shape:
            raise ValueError("Inconsistent HiSparse prefill row plan")
        snapshot = self._snapshot(
            [source, destination, mask.int() if mask.dtype == torch.bool else mask]
        )
        if snapshot is None:
            selected = mask.bool() & (source >= page_rows)
            return torch.stack((source, destination), dim=-1)[selected].tolist()
        src, dst, valid = snapshot
        selected = (valid != 0) & (src >= page_rows)
        return np.column_stack((src[selected], dst[selected])).tolist()
