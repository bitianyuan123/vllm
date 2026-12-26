# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page-backed source rows for the HiSparse worker."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import cached_property
from itertools import count
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from weakref import WeakSet

import torch

from vllm.v1.hisparse.pd_extents import ExtentOwner
from vllm.v1.hisparse.plan_export import HostPlanExporter, MissRows, check_host_io

if TYPE_CHECKING:
    from hisparse_onload import PageTransfer
    from hisparse_onload.private_tail import PrivateTail
    from yr.datasystem.hisparse import ObjectRef, PrivateRequest

    from vllm.config import VllmConfig
    from vllm.v1.hisparse.external_prefix import PrefixBinding
    from vllm.v1.hisparse.pd import PrivateBinding


def source_store_config(vllm_config: VllmConfig) -> dict[str, Any] | None:
    from vllm.v1.hisparse.graph_policy import validate_source_execution
    from vllm.v1.hisparse.source_config import source_options

    extra = source_options(getattr(vllm_config, "kv_transfer_config", None))
    if extra is None:
        return None
    validate_source_execution(vllm_config, extra)
    return extra["hisparse_source_store"]


class TransferGuard:
    def __init__(self, exporter: HostPlanExporter | None = None):
        self.error = None
        self.undrained: dict | None = None
        self.prefix_releases: list[PrefixBinding | PrivateBinding] = []
        self.exporter = exporter or HostPlanExporter()
        self.mapped_layers: WeakSet[SourceLayer] = WeakSet()

    @cached_property
    def writes(self):
        from hisparse_onload.write_pipeline import WritePipeline

        return WritePipeline()

    def check(self):
        if self.error is not None:
            held = len(self.undrained) if self.undrained is not None else 0
            raise RuntimeError(
                "HiSparse worker requires restart after failed DMA drain "
                f"({held} pending page writes retained)"
            ) from self.error

    def poll_seals(self, *, drain=False):
        pipeline = vars(self).get("writes")
        if pipeline is not None and pipeline.seals.depth:
            pipeline.seals.poll(drain=drain)

    def __enter__(self):
        self.check()

    def __exit__(self, kind, error, traceback):
        from hisparse_onload import DrainError

        if isinstance(error, DrainError):
            self.error = error


@dataclass
class Page:
    ref: ObjectRef | PrivateTail
    transfer: PageTransfer
    valid: int
    owner: PrivateRequest | None = None
    binding: PrefixBinding | PrivateBinding | ExtentOwner | None = None
    users: int = 0
    extent_index: int | None = None

    def view(self, data, size):
        if self.extent_index is None:
            return data
        start = self.extent_index * size
        return data[start : start + size]


class SourceLayer:
    def __init__(
        self,
        transfer: PageTransfer,
        page_rows: int,
        row_bytes: int,
        num_pages: int,
        guard: TransferGuard | None = None,
        device_reader=None,
    ):
        from hisparse_onload import RowLayout

        self.public = transfer
        self.batch_mirror_reads = False
        self.extent_runs: dict[int, tuple[int, ...]] = {}
        self.device_reader = device_reader
        self.guard = guard if guard is not None else TransferGuard()
        self.layout = RowLayout.linear(page_rows, row_bytes)
        self.row_bytes = row_bytes
        self.page_rows = page_rows
        self.full_mask = (1 << page_rows) - 1
        self.page_bytes = page_rows * row_bytes
        if self.page_bytes > transfer.store.window_bytes:
            raise ValueError(
                "DataSystem window_bytes must accommodate one sparse KV page"
            )
        self.num_pages = num_pages
        self.pages: dict[int, Page] = {}
        self.retired: deque[Page] = deque()
        if device_reader is not None:
            self.guard.mapped_layers.add(self)
        self.writer_id = uuid4().hex
        self.sequence = count()

    def _check_page(self, block):
        if not 0 < block < self.num_pages:
            raise IndexError(f"HiSparse source block {block} is out of range")

    def mirror(self, source, runs, stream=None):
        check_host_io(source)
        self.guard.poll_seals()
        changes = defaultdict(dict)
        for src, dst, count_rows in runs:
            if (
                count_rows < 0
                or src < 0
                or src + count_rows > source.shape[0] * source.shape[1]
            ):
                raise IndexError("HiSparse mirror source is out of range")
            for i in range(count_rows):
                block, row = divmod(dst + i, self.page_rows)
                self._check_page(block)
                if changes[block].setdefault(row, src + i) != src + i:
                    raise ValueError(
                        "Different resident rows target the same source slot"
                    )
        layout = self._tensor_layout(source)
        if changes:
            self._write(changes, self._raw(source), layout, stream)

    def _write(self, changes, raw, layout, stream):
        from hisparse_onload import DrainError
        from hisparse_onload.private_tail import PrivateTail

        pending = {}
        batch_reads = (
            self.batch_mirror_reads
            and len(changes) > 1
            and (
                self.public.tail_pool is None
                or all(len(rows) == self.page_rows for rows in changes.values())
            )
        )

        grouped = {}
        if self.extent_runs and len(changes) > 1:
            for block in changes:
                run = self.extent_runs.get(block)
                if (
                    run
                    and run[0] == block
                    and all(
                        b in changes
                        and b not in self.pages
                        and len(changes[b]) == self.page_rows
                        for b in run
                    )
                ):
                    grouped.update(dict.fromkeys(run, run))

        def entries():
            for block, rows in changes.items():
                run = grouped.get(block)
                if run:
                    if block != run[0]:
                        continue
                    rows = {
                        i * self.page_rows + dst: src
                        for i, b in enumerate(run)
                        for dst, src in changes[b].items()
                    }
                base = self.pages.get(block) if len(rows) < self.page_rows else None
                written = self.full_mask if run else 0
                if not run:
                    for row in rows:
                        written |= 1 << row
                valid = written | (base.valid if base else 0)
                append_only = (
                    base is not None
                    and base.users == 1
                    and isinstance(base.ref, PrivateTail)
                    and not base.valid & written
                )
                defer = (
                    append_only
                    and valid == self.full_mask
                    and self.guard.writes.seals.accepts(base.ref)
                )
                if append_only and valid != self.full_mask:
                    writer, owner = base.transfer, None
                else:
                    owner = self.public.store.private_request()
                    try:
                        writer = self.public.for_store(owner.store)
                        if batch_reads:
                            writer.prepare_writes = False
                    except BaseException:
                        owner.close()
                        raise
                pairs = [(src, dst) for dst, src in rows.items()]
                op_id = f"{self.writer_id}-{next(self.sequence)}"
                pending[block] = writer, valid, owner, op_id if defer else None
                size = self.page_bytes * len(run) if run else self.page_bytes
                args = (op_id, raw, layout, self.layout, pairs, size)
                options = dict(
                    stream=stream,
                    base_ref=base.ref if base else None,
                    base_store=base.transfer.store if base else None,
                )
                if base is not None and base.extent_index is not None:
                    options["base_offset"] = base.extent_index * self.page_bytes
                if defer:
                    options.update(
                        tail_valid=valid, tail_exclusive=True, defer_seal=True
                    )
                elif valid != self.full_mask and getattr(writer, "tail_pool", None):
                    options.update(
                        tail_valid=valid,
                        tail_exclusive=base is not None and base.users == 1,
                    )
                yield block, writer, args, options

        try:
            with self.guard:
                if len(changes) == 1:
                    block, writer, args, options = next(entries())
                    refs = {block: writer.write(*args, **options)}
                else:
                    refs = self.guard.writes.write_entries(
                        self.public,
                        entries(),
                        self.page_bytes * max(map(len, grouped.values()), default=1),
                    )
                    if batch_reads:
                        self.public.pull.prepare_scoped(
                            ((pending[b][0].store, ref) for b, ref in refs.items()),
                            origin="write",
                        )
        except DrainError:
            self.guard.undrained = pending
            raise
        except BaseException:
            from contextlib import ExitStack

            with ExitStack() as cleanup:
                for _, _, owner, _ in pending.values():
                    if owner is not None:
                        cleanup.callback(owner.close)
            raise

        # Publish the new pages together before retiring any shared CoW bases.
        previous, completed = [], []
        for block, (writer, valid, owner, seal_id) in pending.items():
            if owner is None:
                page = self.pages[block]
                page.ref, page.valid = refs[block], valid
                continue
            if run := grouped.get(block):
                binding = ExtentOwner(owner, writer, len(run))
                for index, dest in enumerate(run):
                    self.pages[dest] = Page(
                        refs[block],
                        writer,
                        valid,
                        binding=binding,
                        users=1,
                        extent_index=index,
                    )
                continue
            if block in self.pages:
                previous.append(self.pages[block])
            page = Page(refs[block], writer, valid, owner=owner, users=1)
            self.pages[block] = page
            if self.device_reader is not None:
                self.device_reader.update(block, page)
            if seal_id is not None:
                completed.append((page, seal_id))
        for page in previous:
            self._retire(page)
        for page, op_id in completed:
            self.guard.writes.seals.submit(
                page.ref, op_id, lambda ref, page=page: setattr(page, "ref", ref)
            )
        if previous:
            self.retry_releases()

    def retry_releases(self, *, drained=False):
        while self.guard.prefix_releases:
            self.guard.prefix_releases[-1].drop()
            self.guard.prefix_releases.pop()
        while self.retired:
            page = self.retired[0]
            if self.device_reader is not None:
                with self.guard:
                    if not self.device_reader.release(page, drain=drained):
                        return
            if page.owner is not None:
                if not drained and getattr(page.ref, "complete", False):
                    self.guard.poll_seals(drain=True)
                discard_cache = getattr(page.transfer, "discard_host_cache", None)
                if discard_cache is not None:
                    discard_cache()
                page.owner.close()
            else:
                assert page.binding is not None
                page.binding.drop()
            self.retired.popleft()

    def _retire(self, page):
        page.users -= 1
        if page.users == 0:
            if self.device_reader is None:
                self.retired.appendleft(page)
            else:
                self.retired.append(page)
                with self.guard:
                    self.device_reader.retire(page)

    def _drop(self, page):
        self._retire(page)
        if not page.users:
            self.retry_releases()

    def _replace(self, block: int, page: Page | None) -> None:
        previous = self.pages.get(block)
        if self.device_reader is not None:
            self.device_reader.update(block, page)
        if page is not None:
            page.users += 1
            self.pages[block] = page
        else:
            self.pages.pop(block, None)
        if previous is not None:
            self._drop(previous)

    def release(self, block):
        self._replace(block, None)

    def close(self):
        self.guard.check()
        try:
            pipeline = vars(self.guard).get("writes")
            if pipeline is not None:
                pipeline.close()
        finally:
            for page in self.pages.values():
                self._retire(page)
            self.pages.clear()
            self.retry_releases(drained=True)
            if self.device_reader is not None:
                self.device_reader.close()

    def bind_public(self, block: int, ref: ObjectRef, binding: PrefixBinding) -> None:
        self._check_page(block)
        if ref.size != self.page_bytes:
            raise ValueError("HiSparse prefix KV page size mismatch")
        binding.hold()
        self._replace(block, Page(ref, self.public, self.full_mask, binding=binding))

    def share(self, block: int, op_id: str) -> ObjectRef:
        self.guard.poll_seals(drain=True)
        page = self.pages[block]
        if page.valid != self.full_mask:
            raise ValueError("Cannot publish a partially written HiSparse source")
        if page.transfer is self.public and page.owner is None:
            return page.ref
        with page.transfer.store.acquire_read(page.ref) as lease:
            data = bytes(page.view(lease.view, self.page_bytes))
        return self.public.store.put(op_id, data)

    def clone(self, copies):
        snapshots = []
        for src, dst in copies:
            self._check_page(dst)
            snapshots.append((dst, self.pages[src]))
        for _, page in snapshots:
            page.users += 1
        for dst, page in snapshots:
            self._replace(dst, page)
            self._drop(page)

    @staticmethod
    def _tensor_layout(tensor):
        from hisparse_onload import RowLayout

        if (
            tensor.ndim != 3
            or tensor.stride(2) != 1
            or tensor.stride(1) != tensor.shape[2]
        ):
            raise ValueError("HiSparse requires contiguous token rows")
        return RowLayout.linear(
            tensor.shape[1],
            tensor.shape[2] * tensor.element_size(),
            tensor.stride(0) * tensor.element_size(),
        )

    @staticmethod
    def _raw(tensor):
        # Layers can be interleaved in one allocation. Preserve the view offset
        # and physical page stride while exposing only this layer's byte span.
        length = (tensor.shape[0] - 1) * tensor.stride(0) + tensor.shape[
            1
        ] * tensor.shape[2]
        return torch.as_strided(tensor, (length,), (1,)).view(torch.uint8)

    def gather(self, destination, pairs, stream=None, *, require_valid=True):
        from hisparse_onload.private_tail import PrivateTail

        check_host_io(destination)
        self.guard.check()
        self.guard.poll_seals()
        if not pairs:
            return
        by_page = defaultdict(list)
        destinations = {}
        padding = []
        for pair in pairs:
            if len(pair) == 2:
                src, dst = pair
                request_slot = None
            else:
                src, dst, request_slot = pair
                if request_slot < 0:
                    raise ValueError("HiSparse miss has no active request slot")
            if src < 0 or dst < 0:
                continue
            if dst >= destination.shape[0] * destination.shape[1]:
                raise IndexError("HiSparse gather destination is out of range")
            if dst in destinations:
                if destinations[dst] != src:
                    raise ValueError("Different HiSparse rows target the same hot slot")
                continue
            destinations[dst] = src
            block, row = divmod(src, self.page_rows)
            self._check_page(block)
            page = self.pages[block]
            if not page.valid & (1 << row):
                if require_valid:
                    raise ValueError("Decode requested an unwritten HiSparse row")
                if isinstance(page.ref, PrivateTail):
                    padding.append((0, dst))
                    continue
            by_page[block, request_slot].append((row, dst))
        if not by_page and not padding:
            return
        layout = self._tensor_layout(destination)
        raw = self._raw(destination)
        from hisparse_onload.batch_groups import gather_scoped

        reads = []
        for (block, request_slot), rows in by_page.items():
            page = self.pages[block]
            src = self.layout
            if page.extent_index is not None:
                from hisparse_onload.extents import page_layout

                src = page_layout(
                    self.layout, page.extent_index, page.ref.size // self.page_bytes
                )
            item = (page.ref, raw, src, layout, rows)
            reads.append(
                (
                    page.ref if isinstance(page.ref, PrivateTail) else page.transfer,
                    str(request_slot) if request_slot is not None else None,
                    item,
                )
            )
        with self.guard:
            if padding:
                from hisparse_onload import RowLayout, gather_rows

                gather_rows(
                    bytes(self.row_bytes),
                    raw,
                    RowLayout.linear(1, self.row_bytes),
                    layout,
                    padding,
                    stream=stream,
                ).wait()
            gather_scoped(reads, stream=stream)

    def gather_mask(
        self, destination, source_rows, destination_rows, mask, *, require_valid=False
    ):
        # The null block is deliberately present in vLLM's prefill plan.
        pairs = self.guard.exporter.prefill(
            source_rows, destination_rows, mask, page_rows=self.page_rows
        )
        stream = (
            torch.cuda.current_stream(destination.device)
            if destination.is_cuda
            else None
        )
        self.gather(destination, pairs, stream, require_valid=require_valid)

    def try_device_only(self, counts: torch.Tensor) -> bool:
        return self.device_reader is None and self.guard.exporter.try_device_only(
            counts
        )

    def prepare_device(self) -> None:
        if self.device_reader is not None:
            with self.guard:
                try:
                    self.device_reader.prepare()
                except BufferError:
                    pending = [s for s in self.guard.mapped_layers if s.retired]
                    if not pending:
                        raise
                    for source in pending:
                        source.retry_releases(drained=True)
                    self.device_reader.prepare()

    def gather_device(self, destination, rows: MissRows) -> bool:
        if self.device_reader is None:
            return False
        if self.device_reader.dirty:
            self.prepare_device()
        with self.guard:
            self.device_reader.gather(destination, rows)
        return True

    @property
    def poisoned(self) -> bool:
        return self.guard.error is not None

    def prepare_misses(
        self,
        rows: MissRows,
        *,
        req_id_per_token,
        state_indices,
    ):
        with self.guard:
            return self.guard.exporter.decode(
                rows,
                requests=req_id_per_token
                if getattr(self.public, "request_affinity", False)
                else None,
                states=state_indices,
            )

    def gather_compact(self, destination, source_rows, destination_rows, counts):
        rows = MissRows(source_rows, destination_rows, counts)
        if not self.gather_device(destination, rows):
            with self.guard:
                pairs = self.guard.exporter.decode(rows)
            self.gather(destination, pairs)


class PageSourcePool:
    """One store connection, guard and plan scratch per worker."""

    def __init__(
        self,
        transfer: PageTransfer,
        exporter: HostPlanExporter,
        *,
        mapped_pool=None,
        graph=False,
    ):
        self.transfer = transfer
        self.guard = TransferGuard(exporter)
        self.mapped_pool = mapped_pool
        self.graph = graph
        if mapped_pool is not None and (
            transfer.tail_pool is not None
            or transfer.pull is not None
            or transfer.host_cache is not None
            or transfer.staged_cache is not None
            or transfer.staged_pipeline is not None
            or transfer.row_cache is not None
        ):
            raise ValueError(
                "Mapped HiSparse needs immutable pages without other caches"
            )
        if transfer.profile:
            exporter.counters = Counter()

    def check(self):
        self.guard.check()

    def stats(self):
        if not self.transfer.profile:
            return None
        return {
            **self.transfer.stats(),
            **(self.mapped_pool.stats() if self.mapped_pool is not None else {}),
            "resolver": dict(self.guard.exporter.counters or {}),
        }

    @classmethod
    def open(cls, config: VllmConfig) -> PageSourcePool | None:
        from vllm.v1.hisparse.source_config import source_options, uses_external_prefix

        settings = source_store_config(config)
        if settings is None:
            return None
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            raise ValueError("External HiSparse requires a CUDA worker")
        from hisparse_onload import PageTransfer, open_store

        options = source_options(config.kv_transfer_config)
        assert options is not None
        exporter = HostPlanExporter(
            options.get("hisparse_plan_export", "auto"),
            device_fast_path=options.get("hisparse_device_fast_path", True),
        )
        store = open_store(
            settings, require_prefix_candidate=uses_external_prefix(config)
        )
        mapped_pool = None
        if budget := options.get("mapped_history_bytes"):
            from hisparse_onload.mapped_history import MappedHistoryPool

            mapped_pool = MappedHistoryPool(device="cuda", budget_bytes=budget)
        return cls(
            PageTransfer(store),
            exporter,
            mapped_pool=mapped_pool,
            graph=options.get("hisparse_graph_mode") == "piecewise",
        )

    def bind_layer(self, host_cache: torch.Tensor) -> SourceLayer:
        blocks, rows, width = host_cache.shape
        reader = None
        if self.mapped_pool is not None:
            from vllm.v1.hisparse.mapped_reader import MappedPageReader

            page_bytes = rows * width * host_cache.element_size()
            if self.mapped_pool.budget + page_bytes > self.transfer.store.window_bytes:
                raise ValueError(
                    "Reserve one SDK write page beyond mapped_history_bytes"
                )
            reader = MappedPageReader(
                self.mapped_pool,
                blocks,
                rows,
                width * host_cache.element_size(),
                graph=self.graph,
                counters=self.guard.exporter.counters,
            )
        return SourceLayer(
            self.transfer,
            rows,
            width * host_cache.element_size(),
            blocks,
            guard=self.guard,
            device_reader=reader,
        )

    def close(self):
        close_reads = getattr(self.transfer, "close_reads", None)
        if close_reads is not None:
            close_reads()
            return
        cache = getattr(self.transfer, "host_cache", None)
        if cache is not None:
            cache.close()
