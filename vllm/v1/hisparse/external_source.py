# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page-backed source rows for the eager HiSparse worker."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import count
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch

if TYPE_CHECKING:
    from hisparse_onload import PageTransfer
    from hisparse_onload.private_tail import PrivateTail
    from yr.datasystem.hisparse import ObjectRef, PrivateRequest

    from vllm.config import VllmConfig
    from vllm.v1.hisparse.external_prefix import PrefixBinding


def source_store_config(vllm_config: VllmConfig) -> dict[str, Any] | None:
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is None:
        return None
    extra = transfer.kv_connector_extra_config
    if transfer.kv_connector == "MultiConnector" and any(
        "hisparse_source_store" in child.get("kv_connector_extra_config", {})
        for child in extra.get("connectors", ())
    ):
        raise ValueError(
            "The DataSystem HiSparse source requires HiSparseConnector alone."
        )
    config = extra.get("hisparse_source_store")
    if config is not None and not isinstance(config, dict):
        raise ValueError(
            "hisparse_source_store must be a DataSystem client configuration"
        )
    if config is not None and (
        transfer.kv_connector != "HiSparseConnector"
        or not vllm_config.model_config.enforce_eager
        or not vllm_config.model_config.use_mla
        or vllm_config.speculative_config is not None
        or vllm_config.parallel_config.world_size != 1
    ):
        raise ValueError(
            "The DataSystem source requires eager, single-rank MLA HiSparse "
            "with speculative decoding disabled."
        )
    return config


class TransferGuard:
    def __init__(self):
        self.error = None

    @cached_property
    def writes(self):
        from hisparse_onload.write_pipeline import WritePipeline

        return WritePipeline()

    def check(self):
        if self.error is not None:
            raise RuntimeError(
                "HiSparse worker requires restart after failed DMA drain"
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
    binding: PrefixBinding | None = None
    users: int = 0


class SourceLayer:
    def __init__(
        self,
        transfer: PageTransfer,
        page_rows: int,
        row_bytes: int,
        num_pages: int,
        guard: TransferGuard | None = None,
    ):
        from hisparse_onload import RowLayout

        self.public = transfer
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
        self.retired = []
        self.writer_id = uuid4().hex
        self.sequence = count()

    def _check_page(self, block):
        if not 0 < block < self.num_pages:
            raise IndexError(f"HiSparse source block {block} is out of range")

    def mirror(self, source, runs, stream=None):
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

        def entries():
            for block, rows in changes.items():
                base = self.pages.get(block) if len(rows) < self.page_rows else None
                written = 0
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
                    except BaseException:
                        owner.close()
                        raise
                pairs = [(src, dst) for dst, src in rows.items()]
                op_id = f"{self.writer_id}-{next(self.sequence)}"
                pending[block] = writer, valid, owner, op_id if defer else None
                args = (op_id, raw, layout, self.layout, pairs, self.page_bytes)
                options = dict(
                    stream=stream,
                    base_ref=base.ref if base else None,
                    base_store=base.transfer.store if base else None,
                )
                if defer:
                    options.update(tail_valid=valid, tail_exclusive=True, defer_seal=True)
                elif valid != self.full_mask and getattr(writer, "tail_pool", None):
                    options.update(
                        tail_valid=valid, tail_exclusive=base is not None and base.users == 1
                    )
                yield block, writer, args, options

        try:
            with self.guard:
                if len(changes) == 1:
                    block, writer, args, options = next(entries())
                    refs = {block: writer.write(*args, **options)}
                else:
                    refs = self.guard.writes.write_entries(
                        self.public, entries(), self.page_bytes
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
            if block in self.pages:
                previous.append(self.pages[block])
            page = Page(refs[block], writer, valid, owner=owner, users=1)
            self.pages[block] = page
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
        while self.retired:
            page = self.retired[-1]
            if page.owner is not None:
                if not drained and getattr(page.ref, "complete", False):
                    self.guard.poll_seals(drain=True)
                if getattr(page.transfer, "host_cache", None) is not None:
                    page.transfer.discard_host_cache()
                page.owner.close()
            else:
                page.binding.drop()
            self.retired.pop()

    def _retire(self, page):
        page.users -= 1
        if page.users == 0:
            self.retired.append(page)

    def _drop(self, page):
        self._retire(page)
        if not page.users:
            self.retry_releases()

    def _replace(self, block: int, page: Page | None) -> None:
        previous = self.pages.get(block)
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
        if page.owner is None:
            return page.ref
        with page.transfer.store.acquire_read(page.ref) as lease:
            data = bytes(lease.view)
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

        self.guard.poll_seals()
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
            item = (page.ref, raw, self.layout, layout, rows)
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
        selected = mask.bool() & (source_rows >= self.page_rows)
        pairs = torch.stack((source_rows, destination_rows), dim=-1)[selected]
        stream = (
            torch.cuda.current_stream(destination.device)
            if destination.is_cuda
            else None
        )
        self.gather(destination, pairs.tolist(), stream, require_valid=require_valid)

    @staticmethod
    def compact_pairs(
        source_rows,
        destination_rows,
        counts,
        *,
        req_id_per_token=None,
        state_indices=None,
    ):
        columns = torch.arange(source_rows.shape[1], device=counts.device)
        selected = (
            (columns < counts[:, None]) & (source_rows >= 0) & (destination_rows >= 0)
        )
        if req_id_per_token is None:
            pairs = torch.stack((source_rows, destination_rows), dim=-1)
            return pairs[selected].tolist()
        # Gather slot identity only for actual misses. Padding may lack a request.
        row, col = selected.nonzero(as_tuple=True)
        batch_rows = req_id_per_token.index_select(0, row).long()
        slots = state_indices.index_select(0, batch_rows)
        pairs = torch.stack(
            (source_rows[row, col], destination_rows[row, col], slots), dim=-1
        )
        return pairs.tolist()

    def gather_compact(self, destination, source_rows, destination_rows, counts):
        self.gather(
            destination, self.compact_pairs(source_rows, destination_rows, counts)
        )
