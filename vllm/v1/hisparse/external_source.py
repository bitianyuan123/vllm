# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page-backed source rows for the HiSparse worker."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import count, groupby
from time import perf_counter_ns
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.hisparse.mirror_plan import MirrorRuns
from vllm.v1.hisparse.plan_export import HostPlanExporter, MissRows, check_host_io
from vllm.v1.hisparse.source_config import source_store_config as source_store_config

if TYPE_CHECKING:
    from hisparse_onload import PageTransfer
    from hisparse_onload.private_tail import PrivateTail
    from yr.datasystem.hisparse import ObjectRef, PageSlice, PrivateRequest

    from vllm.config import VllmConfig
    from vllm.v1.hisparse.external_prefix import PrefixBinding
    from vllm.v1.hisparse.request_handoff import _InstalledSnapshot


logger = init_logger(__name__)


class TransferGuard:
    def __init__(self, exporter: HostPlanExporter | None = None):
        self.error = None
        self.undrained: dict | None = None
        self.exporter = exporter or HostPlanExporter()
        self.mirror_requests = None
        self.block_owners = {}

    def request_blocks(self, page_rows):
        if self.mirror_requests is None:
            return None
        if page_rows not in self.block_owners:
            owners = {}
            for request, runs in self.mirror_requests.items():
                for run in runs:
                    start = run.destination_start
                    stop = start + run.num_rows
                    for block in range(
                        start // page_rows, (stop + page_rows - 1) // page_rows
                    ):
                        if owners.setdefault(block, request) != request:
                            owners[block] = None
            self.block_owners[page_rows] = owners
        return self.block_owners[page_rows]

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

    def poll_seals(self, *, drain=False, store=None):
        pipeline = vars(self).get("writes")
        if pipeline is not None and pipeline.seals.depth:
            if store is not None and hasattr(pipeline.seals, "drain_store"):
                pipeline.seals.drain_store(store)
            else:
                pipeline.seals.poll(drain=drain or store is not None)

    def __enter__(self):
        self.check()

    def __exit__(self, kind, error, traceback):
        from hisparse_onload import DrainError

        if isinstance(error, DrainError):
            self.error = error


class _ExtentOwner:
    def __init__(self, owner, pages):
        self.owner = owner
        self.store = owner.store
        self.pages = self.live = pages

    def close(self):
        if self.live == 1:
            self.owner.close()
        self.live -= 1


@dataclass
class Page:
    ref: ObjectRef | PageSlice | PrivateTail
    transfer: PageTransfer
    valid: int
    owner: PrivateRequest | _ExtentOwner | None = None
    binding: PrefixBinding | _InstalledSnapshot | None = None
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
        from hisparse_onload.batch_groups import SharedLayerBatch

        self.public = transfer
        self.guard = guard if guard is not None else TransferGuard()
        self.layout = RowLayout.linear(page_rows, row_bytes)
        self.layer_batch = SharedLayerBatch(transfer, self.layout)
        self.native_rows_min = (
            getattr(transfer, "native_rows_min", 0)
            if getattr(transfer, "native_rows", False) is True
            and not getattr(transfer, "request_affinity", False)
            and callable(getattr(transfer, "try_native_rows", None))
            else 0
        )
        self.row_bytes = row_bytes
        self.page_rows = page_rows
        self.full_mask = (1 << page_rows) - 1
        self.page_bytes = page_rows * row_bytes
        if self.page_bytes > transfer.store.window_bytes:
            raise ValueError(
                "DataSystem window_bytes must accommodate one sparse KV page"
            )
        self.extent_pages = min(
            getattr(transfer.store, "extent_pages", 1),
            min(transfer.store.window_bytes, 64 << 20) // self.page_bytes,
        )
        self.num_pages = num_pages
        self.pages: dict[int, Page] = {}
        self._mirror_plan = os.getenv("HISPARSE_MIRROR_PLAN") == "1"
        self._batch_append = os.getenv("HISPARSE_INDEX_BATCH_APPEND") == "1"
        self._row_index = None
        self._sealing_slots: dict[int, set[int]] = {}
        if self.native_rows_min and getattr(transfer, "native_index", False) is True:
            try:
                self._row_index = transfer.new_row_index(self.layout)
            except Exception as exc:
                logger.warning_once(
                    "HiSparse row index unavailable: %s", type(exc).__name__
                )
        self.retired = []
        self.writer_id = uuid4().hex
        self.sequence = count()

    def _new_tail_owner(self):
        store = self.public.store
        create = getattr(store, "private_decode_request", None)
        return create() if callable(create) else store.private_request()

    def _check_page(self, block):
        if not 0 < block < self.num_pages:
            raise IndexError(f"HiSparse source block {block} is out of range")

    def _clear_index(self):
        index, self._row_index = self._row_index, None
        self._sealing_slots.clear()
        if index is not None:
            try:
                index.clear()
            except Exception as exc:
                logger.warning_once(
                    "HiSparse row index cleanup failed: %s", type(exc).__name__
                )

    def install_history(self, entries: list[tuple[int, Page]]) -> None:
        """Install fresh P/D history after ACK. The source table remains authoritative."""
        install = getattr(self._row_index, "install_history", None)
        if install is not None and entries:
            self.pages.update(entries)
            try:
                if install(entries[0][1].transfer, entries):
                    return
            except Exception as exc:
                self._clear_index()
                logger.warning_once(
                    "HiSparse history index update failed: %s", type(exc).__name__
                )
                return
        for block, page in entries:
            self.install_page(block, page)

    def install_page(self, block: int, page: Page | None):
        """Publish the owning table before updating its optional read index."""
        if page is None:
            self.pages.pop(block, None)
        else:
            self.pages[block] = page
        if self._row_index is None:
            return
        try:
            if page is None:
                self._row_index.erase(block)
            else:
                self._row_index.set(block, page.transfer, page.ref, page.valid)
                if getattr(page.ref, "complete", False):
                    self._sealing_slots.setdefault(id(page), set()).add(block)
        except Exception as exc:
            self._clear_index()
            logger.warning_once(
                "HiSparse row index update failed: %s", type(exc).__name__
            )

    def _finish_seal(self, page, ref):
        page.ref = ref
        for block in self._sealing_slots.pop(id(page), ()):
            if self.pages.get(block) is page:
                self.install_page(block, page)

    def mirror(self, source, runs, stream=None):
        check_host_io(source)
        counters = getattr(self.guard.exporter, "counters", None)
        start = perf_counter_ns() if counters is not None else 0
        self.guard.poll_seals()
        polled = perf_counter_ns() if counters is not None else 0
        singles = None
        if self._mirror_plan:
            if not isinstance(runs, MirrorRuns):
                runs = MirrorRuns(runs)
            singles = runs.single_rows(
                source.shape[0] * source.shape[1], self.num_pages, self.page_rows
            )
        changes = singles if singles is not None else self._mirror_changes(source, runs)
        layout = self._tensor_layout(source)
        ready = perf_counter_ns() if counters is not None else 0
        if changes:
            self._write(changes, self._raw(source), layout, stream, singles is not None)
        if counters is not None:
            if singles is not None:
                counters["mirror_single_rows"] += len(singles)
            counters["mirror_poll_ns"] += polled - start
            counters["mirror_plan_ns"] += ready - polled
            counters["mirror_apply_ns"] += perf_counter_ns() - ready

    def _mirror_changes(self, source, runs):
        changes: dict[int, dict[int, int] | range] = {}
        for src, dst, count_rows in runs:
            if (
                count_rows < 0
                or src < 0
                or src + count_rows > source.shape[0] * source.shape[1]
            ):
                raise IndexError("HiSparse mirror source is out of range")
            while count_rows:
                block, row = divmod(dst, self.page_rows)
                self._check_page(block)
                step = min(count_rows, self.page_rows - row)
                if step == self.page_rows and block not in changes:
                    changes[block] = range(src, src + step)
                else:
                    active = changes.setdefault(block, {})
                    if isinstance(active, range):
                        active = changes[block] = dict(enumerate(active))
                    for i in range(step):
                        if active.setdefault(row + i, src + i) != src + i:
                            raise ValueError(
                                "Different resident rows target the same source slot"
                            )
                src += step
                dst += step
                count_rows -= step
        return changes

    def _extent_groups(self, changes):
        if self.extent_pages < 2 or len(changes) < 2:
            return

        def owner(block):
            if len(changes[block]) != self.page_rows or block in self.pages:
                return None
            owners = self.guard.request_blocks(self.page_rows)
            return owners.get(block) if owners is not None else self.writer_id

        for request, group in groupby(changes, owner):
            if request is None:
                continue
            blocks = list(group)
            for i in range(0, len(blocks) - 1, self.extent_pages):
                yield blocks[i : i + self.extent_pages]

    def _append_tails(self, changes, raw, layout, stream, single=False) -> bool:
        write_batch = getattr(self.public, "write_tail_batch", None)
        if not callable(write_batch) or len(changes) < 2:
            return False
        updates = []
        completed = []
        for block, rows in changes.items():
            page = self.pages.get(block)
            if page is None or page.users != 1:
                return False
            if single:
                dst, src = rows
            elif len(rows) == 1 and not isinstance(rows, range):
                dst, src = next(iter(rows.items()))
            else:
                return False
            if page.valid | (1 << dst) == self.full_mask:
                if (
                    not getattr(self.public.tail_pool, "batch_boundaries", False)
                    or page.owner is None
                    or page.binding is not None
                    or isinstance(page.owner, _ExtentOwner)
                    or not self.guard.writes.seals.accepts(page.ref)
                ):
                    return False
                completed.append((page, f"{self.writer_id}-{next(self.sequence)}"))
            updates.append((page.ref, page.transfer, page.valid, dst, src))
        with self.guard:
            refs = write_batch(
                self.public,
                raw,
                layout,
                self.layout,
                updates,
                stream,
                boundaries=bool(completed),
            )
        if refs is None:
            return False
        append = (
            getattr(self._row_index, "append_local", None)
            if self._batch_append and not completed
            else None
        )
        if append is not None:
            blocks = list(changes)
            for block, ref in zip(blocks, refs, strict=True):
                page = self.pages[block]
                page.ref, page.valid = ref, ref.mask
            try:
                accepted = append(blocks, refs)
            except Exception as exc:
                self._clear_index()
                logger.warning_once(
                    "HiSparse row index append failed: %s", type(exc).__name__
                )
                return True
            counters = getattr(self.guard.exporter, "counters", None)
            if counters is not None:
                counters["mirror_index_append_batches"] += int(accepted)
                counters["mirror_index_append_pages"] += len(blocks) if accepted else 0
                counters["mirror_index_append_declines"] += int(not accepted)
            if not accepted:
                for block in blocks:
                    self.install_page(block, self.pages[block])
            return True
        for block, ref in zip(changes, refs, strict=True):
            page = self.pages[block]
            page.ref, page.valid = ref, ref.mask
            self.install_page(block, page)
        if completed:
            self._submit_seals(completed)
        return True

    def _batch_boundaries(self, changes, raw, layout, stream, pending):
        from contextlib import ExitStack

        from hisparse_onload.private_tail import PrivateTail

        pool = getattr(self.public, "tail_pool", None)
        if (
            len(changes) < 2
            or self.page_rows < 2
            or not getattr(pool, "batch_boundaries", False)
            or not callable(self.public.write_tail_batch)
            or self.public.rh2d_mode != "staged"
        ):
            return {}

        candidates = []
        for block, rows in changes.items():
            if isinstance(rows, range) or len(rows) != 1:
                continue
            dst, src = next(iter(rows.items()))
            base = self.pages.get(block)
            if base is not None and (
                base.users != 1
                or base.binding is not None
                or base.owner is None
                or isinstance(base.owner, _ExtentOwner)
                or not isinstance(base.ref, PrivateTail)
                or base.valid & (1 << dst)
            ):
                continue
            valid = (base.valid if base else 0) | (1 << dst)
            if (
                base is not None
                and valid == self.full_mask
                and not self.guard.writes.seals.accepts(base.ref)
            ):
                continue
            candidates.append((block, base, valid, dst, src))
        if len(candidates) < 2:
            return {}

        counters = getattr(self.guard.exporter, "counters", None)
        updates = []
        for block, base, valid, dst, src in candidates:
            if base is None:
                started = perf_counter_ns() if counters is not None else 0
                owner = self._new_tail_owner()
                try:
                    writer = self.public.for_store(owner.store)
                except BaseException:
                    owner.close()
                    raise
                if counters is not None:
                    counters["mirror_new_scopes"] += 1
                    counters["mirror_new_scope_ns"] += perf_counter_ns() - started
                updates.append((None, writer, 0, dst, src))
            else:
                owner, writer = None, base.transfer
                updates.append((base.ref, writer, base.valid, dst, src))
            op_id = None
            if valid == self.full_mask:
                op_id = f"{self.writer_id}-{next(self.sequence)}"
            pending[block] = writer, valid, owner, op_id

        refs = self.public.write_tail_batch(
            self.public, raw, layout, self.layout, updates, stream, boundaries=True
        )
        if refs is None:
            with ExitStack() as cleanup:
                for block, *_ in candidates:
                    owner = pending.pop(block)[2]
                    if owner is not None:
                        cleanup.callback(owner.close)
            return {}
        return dict(zip((item[0] for item in candidates), refs, strict=True))

    def _write(self, changes, raw, layout, stream, single=False):
        from hisparse_onload import DrainError
        from hisparse_onload.private_tail import PrivateTail

        if self._append_tails(changes, raw, layout, stream, single):
            return
        if single:
            changes = {block: {dst: src} for block, (dst, src) in changes.items()}

        pending: dict[
            int,
            tuple[PageTransfer, int, PrivateRequest | _ExtentOwner | None, str | None],
        ] = {}

        def row_pairs(rows):
            if isinstance(rows, range):
                return list(zip(rows, range(len(rows))))
            return [(src, dst) for dst, src in rows.items()]

        def entries():
            for block, rows in changes.items():
                if block in pending:
                    continue
                base = self.pages.get(block) if len(rows) < self.page_rows else None
                if len(rows) == self.page_rows:
                    written = self.full_mask
                else:
                    written = sum(1 << row for row in rows)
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
                    owner = (
                        self._new_tail_owner()
                        if defer or valid != self.full_mask
                        else self.public.store.private_request()
                    )
                    try:
                        writer = self.public.for_store(owner.store)
                    except BaseException:
                        owner.close()
                        raise
                pairs = row_pairs(rows)
                op_id = f"{self.writer_id}-{next(self.sequence)}"
                pending[block] = writer, valid, owner, op_id if defer else None
                args = (op_id, raw, layout, self.layout, pairs, self.page_bytes)
                options = dict(
                    stream=stream,
                    base_ref=base.ref if base else None,
                    base_store=base.transfer.store if base else None,
                )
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
                refs = self._batch_boundaries(changes, raw, layout, stream, pending)
                for group in self._extent_groups(changes):
                    owner = self.public.store.private_request()
                    try:
                        writer = self.public.for_store(owner.store)
                    except BaseException:
                        owner.close()
                        raise
                    holder = _ExtentOwner(owner, len(group))
                    for block in group:
                        pending[block] = writer, self.full_mask, holder, None
                    pairs = [row_pairs(changes[block]) for block in group]
                    slices = writer.write_extent(
                        f"{self.writer_id}-{next(self.sequence)}",
                        raw,
                        layout,
                        self.layout,
                        pairs,
                        self.page_bytes,
                        stream=stream,
                    )
                    refs.update(zip(group, slices, strict=True))
                remaining = len(changes) - len(refs)
                if remaining == 1:
                    block, writer, args, options = next(entries())
                    refs[block] = writer.write(*args, **options)
                elif remaining:
                    refs.update(
                        self.guard.writes.write_entries(
                            self.public, entries(), self.page_bytes
                        )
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
            else:
                if block in self.pages:
                    previous.append(self.pages[block])
                page = Page(refs[block], writer, valid, owner=owner, users=1)
            self.install_page(block, page)
            if seal_id is not None:
                completed.append((page, seal_id))
        for page in previous:
            self._retire(page)
        if completed:
            self._submit_seals(completed)
        if previous:
            self.retry_releases()

    def _submit_seals(self, completed):
        seals = self.guard.writes.seals
        jobs = [
            (page.ref, op_id, lambda ref, page=page: self._finish_seal(page, ref))
            for page, op_id in completed
        ]
        if hasattr(seals, "submit_many"):
            seals.submit_many(jobs)
        else:
            for job in jobs:
                seals.submit(*job)

    def retry_releases(self, *, drained=False):
        while self.retired:
            page = self.retired[-1]
            if page.owner is not None:
                if not drained and getattr(page.ref, "complete", False):
                    self.guard.poll_seals(store=page.transfer.store)
                if not isinstance(page.owner, _ExtentOwner) or page.owner.live == 1:
                    discard_cache = getattr(page.transfer, "discard_host_cache", None)
                    if discard_cache is not None:
                        discard_cache()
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
        self.install_page(block, page)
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
            self._clear_index()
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
        page = self.pages[block]
        self.guard.poll_seals(store=page.transfer.store)
        if page.valid != self.full_mask:
            raise ValueError("Cannot publish a partially written HiSparse source")
        if page.owner is None:
            if page.transfer is not self.public:
                raise ValueError("Cannot publish an adopted private reference")
            return cast("ObjectRef", page.ref)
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

    def gather_layers(self, destination, pairs, followers) -> bool:
        """Share one validated plan and read batch across compatible destinations."""
        if not self.layer_batch.enabled:
            return False
        followers = tuple(followers)
        if not self.layer_batch.allows(len(pairs), len(followers) + 1):
            return False
        for source, tensor in followers:
            if (
                not isinstance(source, SourceLayer)
                or source.guard is not self.guard
                or source.public is not self.public
                or source.layout != self.layout
                or tensor.shape[:2] != destination.shape[:2]
                or tensor.device != destination.device
            ):
                return False
            check_host_io(tensor)
        self._gather(destination, pairs, None, True, followers)
        return True

    def gather(self, destination, pairs, stream=None, *, require_valid=True):
        self._gather(destination, pairs, stream, require_valid, ())

    def _try_native_rows(self, destination, pairs, stream, followers):
        layers = ((self, destination), *followers)

        def lookup(index, slot, block, mask, highest):
            source = layers[index][0]
            source._check_page(block)
            page = source.pages[block]
            if page.valid != source.full_mask:
                if not mask:
                    return None
                if page.valid & mask != mask:
                    raise ValueError("Decode requested an unwritten HiSparse row")
            return page.transfer, page.ref

        targets = [
            (source._raw(tensor), source._tensor_layout(tensor))
            for source, tensor in layers
        ]
        options = {}
        if self._row_index is not None and all(
            source._row_index is not None for source, _ in followers
        ):
            options["indexes"] = [{0: source._row_index} for source, _ in layers]
        with self.guard:
            return self.public.try_native_rows(
                pairs, targets, lookup, stream, layout=self.layout, **options
            )

    def _gather(self, destination, pairs, stream, require_valid, followers):
        from hisparse_onload.private_tail import PrivateTail

        check_host_io(destination)
        self.guard.check()
        self.guard.poll_seals()
        if isinstance(pairs, np.ndarray):
            if (
                self.native_rows_min
                and require_valid
                and pairs.shape[1:] == (2,)
                and len(pairs) >= self.native_rows_min
                and self._try_native_rows(destination, pairs, stream, followers)
            ):
                return
            pairs = pairs.tolist()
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
                padding.append((0, dst))
                continue
            by_page[block, request_slot].append((row, dst))
        if not by_page and not padding:
            return
        from hisparse_onload.batch_groups import gather_scoped

        reads = []
        for source, tensor in ((self, destination), *followers):
            layout = source._tensor_layout(tensor)
            raw = source._raw(tensor)
            for (block, request_slot), rows in by_page.items():
                page = source.pages[block]
                if (
                    source is not self
                    and page.valid != source.full_mask
                    and any(not page.valid & (1 << row) for row, _ in rows)
                ):
                    raise ValueError("Decode requested an unwritten HiSparse row")
                item = (page.ref, raw, source.layout, layout, rows)
                reader = (
                    page.ref if isinstance(page.ref, PrivateTail) else page.transfer
                )
                request = str(request_slot) if request_slot is not None else None
                reads.append((reader, request, item))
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
            gather_scoped(reads, stream=stream, disjoint=not followers)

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
        return self.guard.exporter.try_device_only(counts)

    @property
    def poisoned(self) -> bool:
        return self.guard.error is not None

    @property
    def map_miss_buffer(self) -> bool:
        if self.guard.exporter.mode != "uva":
            return False
        if getattr(self.public, "request_affinity", False):
            raise ValueError("Mapped HiSparse plans require request-independent reads")
        return True

    def prepare_misses(
        self,
        rows: MissRows,
        *,
        req_id_per_token,
        state_indices,
    ):
        return self.guard.exporter.decode(
            rows,
            requests=req_id_per_token
            if getattr(self.public, "request_affinity", False)
            else None,
            states=state_indices,
            array_min=self.native_rows_min,
            native_pairs=getattr(self.public, "indexed_pairs", False) is True,
        )

    def gather_compact(self, destination, source_rows, destination_rows, counts):
        rows = MissRows(source_rows, destination_rows, counts)
        self.gather(
            destination,
            self.guard.exporter.decode(rows, array_min=self.native_rows_min),
        )


class PageSourcePool:
    """One store connection, guard and plan scratch per worker."""

    def __init__(self, transfer: PageTransfer, exporter: HostPlanExporter):
        self.transfer = transfer
        self.guard = TransferGuard(exporter)
        if transfer.profile:
            exporter.counters = Counter()

    def check(self):
        self.guard.check()

    def stats(self):
        if not self.transfer.profile:
            return None
        return {
            **self.transfer.stats(),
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
        try:
            return cls(PageTransfer(store), exporter)
        except BaseException:
            release = getattr(store, "release_native_reads", None)
            if release is not None:
                release()
            raise

    def set_mirror_requests(self, requests):
        if getattr(self.transfer.store, "extent_pages", 1) > 1:
            self.guard.mirror_requests = requests
            self.guard.block_owners.clear()

    def bind_prefix(self, config, caches, sources, kv_caches):
        from vllm.v1.hisparse.external_prefix import PrefixWorker

        return PrefixWorker.bind_if_joint(
            config, caches, self.transfer, sources, kv_caches
        )

    def bind_layer(self, host_cache: torch.Tensor) -> SourceLayer:
        blocks, rows, width = host_cache.shape
        return SourceLayer(
            self.transfer,
            rows,
            width * host_cache.element_size(),
            blocks,
            guard=self.guard,
        )

    def close(self):
        self.guard.check()
        self.guard.poll_seals(drain=True)
        close_readers = getattr(self.transfer, "close_index_readers", None)
        if close_readers is not None:
            close_readers()
        cache = getattr(self.transfer, "host_cache", None)
        if cache is not None:
            cache.close()
        release = getattr(self.transfer.store, "release_native_reads", None)
        if release is not None:
            release()
