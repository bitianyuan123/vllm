# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One decode layer against the pooled backing: materialise what is missing, then move every planned row."""
from __future__ import annotations

from typing import Optional

import numpy as np

from yr.datasystem.hisparse_onload.contract import (
    Access, GatherPlan, ObjectRef, RowLayout, Status, Terminal,
)
from yr.datasystem.hisparse_onload.page_directory import PageDirectory
from . import residency
from .profiling import profile


class OnloadLayer:
    def __init__(self, backend, directory: PageDirectory, layout: RowLayout, geometry: residency.HotGeometry,
                 byte_budget: int = 64 << 20):
        self.backend = backend
        self.directory = directory
        self.layout = layout
        self.geometry = geometry
        self.byte_budget = byte_budget

    def plan(self, epoch: int, top_k: np.ndarray, state: residency.ResidencyState, source_block: np.ndarray,
             hot_row_base: np.ndarray):
        valid = top_k >= 0
        requests, columns = np.nonzero(valid)
        touched = source_block[requests, top_k[requests, columns] // self.geometry.page_tokens]
        readable = self.directory.readable(self.backend, np.asarray(touched, dtype=np.int64))
        return residency.resolve_layer(epoch=epoch, top_k=top_k, state=state, source_block=source_block,
                                       readable_pages=readable, hot_row_base=hot_row_base, geometry=self.geometry)

    def execute(self, plan: residency.LayerPlan, state: residency.ResidencyState, hot_row_base: np.ndarray,
                hot: np.ndarray, hot_rows: int) -> Status:
        """Completes every transfer row of the plan inside the current step. On failure the slots are frozen."""
        rows = plan.transfer_rows
        if rows.size == 0:
            return plan.status
        src_rows = plan.src_row[rows]
        pages = src_rows // self.geometry.page_tokens
        physical = residency.destination_rows(plan, hot_row_base)[rows] - hot_row_base[plan.req[rows]]
        missing = [page for page in np.unique(pages) if not plan.local[rows[pages == page]][0]]
        if missing:
            with profile("prefetch"):
                results = self.backend.prefetch([self.directory.reference(int(page)) for page in missing],
                                                self.byte_budget)
            for (_, status) in results:
                if status != Status.OK:
                    return status
        for page in np.unique(pages):
            selected = rows[pages == page]
            residency.mark_attempted(plan, selected)
            reference = self.directory.reference(int(page))
            with profile("acquire"):
                status, lease = self.backend.acquire_read(reference, reference.content_version)
            if status != Status.OK:
                return status
            status, binding = self.backend.bind(lease, Access.READ)
            if status != Status.OK:
                self.backend.release(lease)
                return status
            entries = np.stack([np.zeros(selected.size, dtype=np.int64),
                                plan.src_row[selected] % self.geometry.page_tokens, physical[pages == page]],
                               axis=1)
            with profile("gather"):
                completion = self.backend.gather_rows(binding, self.layout, self.layout,
                                                      GatherPlan(plan.epoch, entries), hot, hot_rows)
            self.backend.release(lease)
            if completion.terminal != Terminal.OK:
                return completion.status
            residency.mark_done(plan, selected)
        return Status.OK
