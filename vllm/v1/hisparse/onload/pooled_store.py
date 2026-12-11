# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selected host rows are served from DataSystem pages instead of one full-size pinned pool.

The framework keeps addressing host rows by logical page. A directory binds a logical page to the object
that holds its bytes, and a step asks for (source row, destination row) pairs. Every pair has landed when
`deliver` returns:

- a local page is read under a lease, one gather per page;
- a page that is not local is fetched first, once per step, under a byte budget;
- a page nobody has bound is left alone and its destination rows are zero-filled, which is what the
  native kernel does for rows beyond the host pool.

Performance rules: one resolve and at most one prefetch per step; a lease covers exactly the rows of one
page; nothing is allocated on the steady path except the per-page entry arrays.
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from yr.datasystem.hisparse_onload.contract import (
    Access, GatherPlan, Locality, RowLayout, Segment, Status, Terminal,
)
from yr.datasystem.hisparse_onload.page_directory import PageDirectory


def compact_pairs(source_rows: np.ndarray, destination_rows: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Pairs of one compact gather. Columns at or past a row's count are never read."""
    valid = np.arange(source_rows.shape[1])[None, :] < np.asarray(counts, dtype=np.int64)[:, None]
    return np.column_stack((source_rows[valid], destination_rows[valid])).astype(np.int64, copy=False)


def masked_pairs(source_rows: np.ndarray, destination_rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pairs of one masked gather: masked rows whose source row exists."""
    chosen = (mask != 0) & (source_rows >= 0)
    return np.column_stack((source_rows[chosen], destination_rows[chosen])).astype(np.int64, copy=False)


def strided_layout(page_tokens: int, row_bytes: int, block_stride: int) -> RowLayout:
    """Rows of consecutive pages are `block_stride` bytes apart, as in a hot tensor with block padding."""
    page_bytes = page_tokens * row_bytes
    return RowLayout(page_tokens, page_bytes, page_bytes, 1, block_stride, (Segment(0, row_bytes, row_bytes),))


class PooledPageStore:
    def __init__(self, backend, byte_budget: int = 64 << 20,
                 fetch: Optional[Callable[[Sequence], None]] = None, source=None):
        self.backend = backend
        self.byte_budget = byte_budget
        self.fetch = fetch if fetch is not None else source
        # A source is a fetch hook that also holds the pages finished by any host.
        self.source = source
        self.directories: Dict[int, PageDirectory] = {}
        self._epochs = itertools.count(1)

    def bind_page(self, cache_id: int, logical_page: int, key: str, version: int) -> None:
        """Names the object that a logical page of one layer holds from now on."""
        self.directories.setdefault(cache_id, PageDirectory()).register(logical_page, key, version)

    def deliver(self, cache_id: int, pairs: np.ndarray, layout: RowLayout, destination, dst_layout: RowLayout,
                dst_rows: int, zero: Optional[Callable[[np.ndarray], None]] = None) -> Status:
        """Moves every pair into `destination`. Pages that do not fit the budget wait for a later wave."""
        directory = self.directories.get(cache_id, PageDirectory())
        pages = pairs[:, 0] // layout.page_tokens
        known = np.array([int(page) in directory.objects for page in pages], dtype=bool)
        if not known.all() and zero is not None:
            zero(pairs[~known, 1])
        pairs, pages = pairs[known], pages[known]
        while pairs.size:
            status = self._materialize(directory, pages)
            readable = np.isin(pages, directory.readable(self.backend, pages))
            if not readable.any():
                return status if status != Status.OK else Status.NO_CAPACITY
            for page in np.unique(pages[readable]):
                rows = pairs[pages == page]
                entries = np.column_stack((np.zeros(rows.shape[0], dtype=np.int64), rows[:, 0] % layout.page_tokens,
                                           rows[:, 1]))
                status = self._gather(directory.reference(int(page)), entries, layout, destination, dst_layout, dst_rows)
                if status != Status.OK:
                    return status
            # A page whose rows have landed releases its lease, so the next wave may evict it.
            pairs, pages = pairs[~readable], pages[~readable]
        return Status.OK

    def _materialize(self, directory: PageDirectory, pages: np.ndarray) -> Status:
        """Fetches the pages of one wave. A full window is not an error: those pages wait for the next wave."""
        missing = np.setdiff1d(np.unique(pages), directory.readable(self.backend, pages))
        if missing.size == 0:
            return Status.OK
        results = self._issue([directory.reference(int(page)) for page in missing])
        failed = [status for _, status in results if status not in (Status.OK, Status.PENDING, Status.NO_CAPACITY)]
        if failed:
            return failed[0]
        waiting = [reference for reference, status in results if status == Status.PENDING]
        if not waiting:
            return Status.OK
        if self.fetch is None:
            return Status.PENDING
        self.fetch(waiting)
        for status in self.backend.poll_prefetch(len(waiting)):
            if status != Status.OK:
                return status
        return Status.OK

    def _issue(self, references) -> list:
        """One prefetch for the wave; pages the store has never held are registered by the fetch hook first."""
        hints = self.backend.resolve([reference.key for reference in references])
        unknown = [reference for reference, hint in zip(references, hints)
                   if hint.locality == Locality.MISSING or hint.content_version != reference.content_version]
        if unknown and self.fetch is not None:
            self.fetch(unknown)
        return self.backend.prefetch(references, self.byte_budget)

    def _gather(self, reference, entries: np.ndarray, layout: RowLayout, destination, dst_layout: RowLayout,
                dst_rows: int) -> Status:
        status, lease = self.backend.acquire_read(reference, reference.content_version)
        if status != Status.OK:
            return status
        status, binding = self.backend.bind(lease, Access.READ)
        if status != Status.OK:
            self.backend.release(lease)
            return status
        completion = self.backend.gather_rows(binding, layout, dst_layout, GatherPlan(next(self._epochs), entries),
                                              destination, dst_rows)
        self.backend.release(lease)
        return Status.OK if completion.terminal == Terminal.OK else completion.status
