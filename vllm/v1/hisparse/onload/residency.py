# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer residency resolution against a pooled host KV backing.

The native fused kernel translates the selected positions, scans the hot identity table and
then pairs every miss with an eviction slot. Pooling adds a second kind of miss: a row whose
source page is not readable in this process yet. Such a row is recognised only after the hit
scan, so the split is inserted between the scan and the eviction pairing. Nothing is published
until every readable row of the layer has arrived.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from yr.datasystem.hisparse_onload.contract import Status


@dataclass(frozen=True)
class HotGeometry:
    page_tokens: int
    hot_slots: int
    hot_block_rows: int
    attn_block_stride: int


@dataclass
class ResidencyState:
    """Hot slots of every scheduled request: which token position each slot holds."""

    identity: np.ndarray
    slot_of_pos: np.ndarray
    lru: np.ndarray
    clock: np.ndarray

    @classmethod
    def create(cls, requests: int, slots: int, positions: int) -> "ResidencyState":
        return cls(
            identity=np.full((requests, slots), -1, dtype=np.int32),
            slot_of_pos=np.full((requests, positions), -1, dtype=np.int32),
            lru=np.full((requests, slots), -1, dtype=np.int64),
            clock=np.zeros(requests, dtype=np.int64),
        )

    def reset_request(self, request_row: int) -> None:
        self.identity[request_row].fill(-1)
        self.slot_of_pos[request_row].fill(-1)
        self.lru[request_row].fill(-1)
        self.clock[request_row] = 0

    def ensure_positions(self, positions: int) -> None:
        if positions > self.slot_of_pos.shape[1]:
            grown = np.full((self.slot_of_pos.shape[0], positions), -1, dtype=np.int32)
            grown[:, : self.slot_of_pos.shape[1]] = self.slot_of_pos
            self.slot_of_pos = grown


@dataclass
class LayerPlan:
    """Work list of one layer.

    Rows are unique by source row inside a request. ``positions`` links every selected
    top-k entry to its row, so a position selected twice shares one transfer and keeps
    two attention indices.
    """

    epoch: int
    status: Status
    attn_idx: np.ndarray
    req: np.ndarray
    token_pos: np.ndarray
    src_row: np.ndarray
    slot: np.ndarray
    local: np.ndarray
    missing: np.ndarray
    pos_row: np.ndarray
    pos_j: np.ndarray
    done: np.ndarray
    attempted: np.ndarray

    @property
    def transfer_rows(self) -> np.ndarray:
        return np.flatnonzero(~self.missing)

    def pending_rows(self) -> np.ndarray:
        return np.flatnonzero(~self.missing & ~self.local)

    def all_rows_done(self) -> bool:
        return bool(self.done[~self.missing].all()) if (~self.missing).any() else True


def _attention_rows(rows: np.ndarray, geometry: HotGeometry) -> np.ndarray:
    return (rows // geometry.hot_block_rows) * geometry.attn_block_stride + rows % geometry.hot_block_rows


def resolve_layer(
    *,
    epoch: int,
    top_k: np.ndarray,
    state: ResidencyState,
    source_block: np.ndarray,
    readable_pages: np.ndarray,
    hot_row_base: np.ndarray,
    geometry: HotGeometry,
    resident_block: Optional[np.ndarray] = None,
) -> LayerPlan:
    requests, width = top_k.shape
    attn_idx = np.full((requests, width), -1, dtype=np.int64)
    columns = [[] for _ in range(4)]
    local_parts = []
    position_rows, position_cols = [], []
    row_offset = 0
    status = Status.OK

    for request in range(requests):
        selected = np.flatnonzero(top_k[request] >= 0)
        if selected.size == 0:
            continue
        token_pos = top_k[request, selected]
        page, offset = token_pos // geometry.page_tokens, token_pos % geometry.page_tokens
        if resident_block is not None:
            resident = resident_block[request, page]
            is_resident = resident >= 0
            attn_idx[request, selected[is_resident]] = (
                resident[is_resident] * geometry.attn_block_stride + offset[is_resident]
            )
            selected, token_pos, page, offset = (
                selected[~is_resident], token_pos[~is_resident], page[~is_resident], offset[~is_resident]
            )
        if selected.size == 0:
            continue

        state.ensure_positions(int(token_pos.max()) + 1)
        hit_slot = state.slot_of_pos[request, token_pos]
        is_hit = hit_slot >= 0
        hit_rows = hot_row_base[request] + hit_slot[is_hit]
        attn_idx[request, selected[is_hit]] = _attention_rows(hit_rows, geometry)
        selected, token_pos, page, offset = (
            selected[~is_hit], token_pos[~is_hit], page[~is_hit], offset[~is_hit]
        )
        if selected.size == 0:
            continue

        logical_page = source_block[request, page]
        known = logical_page >= 0
        src_row = np.where(known, logical_page * geometry.page_tokens + offset, -1)
        unknown_count = int((~known).sum())
        known_selected, known_src = selected[known], src_row[known]
        unique_src, first, inverse = np.unique(known_src, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
        rank = np.empty(order.size, dtype=np.int64)
        rank[order] = np.arange(order.size)
        row_of_position = rank[inverse]
        unique_src, first = unique_src[order], first[order]

        in_use = np.zeros(geometry.hot_slots, dtype=bool)
        in_use[hit_slot[is_hit]] = True
        candidates = np.argsort(state.lru[request], kind="stable")
        candidates = candidates[~in_use[candidates]]
        if candidates.size < unique_src.size:
            status = Status.NO_CAPACITY
            unique_src = unique_src[: candidates.size]
        slots = candidates[: unique_src.size]
        assigned = row_of_position < unique_src.size
        unknown_first = np.flatnonzero(~known)

        row_count = unique_src.size + unknown_count
        columns[0].append(np.full(row_count, request, dtype=np.int64))
        columns[1].extend([token_pos[known][first[: unique_src.size]], token_pos[unknown_first]])
        columns[2].extend([unique_src, np.full(unknown_count, -1, dtype=np.int64)])
        columns[3].extend([slots, np.full(unknown_count, -1, dtype=np.int64)])
        local_parts.append(np.concatenate([np.isin(unique_src // geometry.page_tokens, readable_pages),
                                           np.zeros(unknown_count, dtype=bool)]))

        position_rows.append(row_offset + row_of_position[assigned])
        position_cols.append(known_selected[assigned])
        position_rows.append(row_offset + unique_src.size + np.arange(unknown_count))
        position_cols.append(selected[unknown_first])
        row_offset += row_count
        if unknown_count:
            status = Status.NOT_FOUND

    req, token_pos, src_row, slot = (
        np.concatenate(column) if column else np.empty(0, dtype=np.int64) for column in columns
    )
    count = req.size
    local = np.concatenate(local_parts) if local_parts else np.empty(0, dtype=bool)
    missing = src_row < 0
    return LayerPlan(
        epoch=epoch,
        status=status,
        attn_idx=attn_idx,
        req=req,
        token_pos=token_pos,
        src_row=src_row,
        slot=slot,
        local=local,
        missing=missing,
        pos_row=np.concatenate(position_rows) if position_rows else np.empty(0, dtype=np.int64),
        pos_j=np.concatenate(position_cols) if position_cols else np.empty(0, dtype=np.int64),
        done=np.zeros(count, dtype=bool),
        attempted=np.zeros(count, dtype=bool),
    )


def destination_rows(plan: LayerPlan, hot_row_base: np.ndarray) -> np.ndarray:
    return hot_row_base[plan.req] + plan.slot


def mark_attempted(plan: LayerPlan, rows: np.ndarray) -> None:
    plan.attempted[rows] = True


def mark_done(plan: LayerPlan, rows: np.ndarray) -> None:
    plan.done[rows] = True


def publish_layer(plan: LayerPlan, state: ResidencyState, hot_row_base: np.ndarray, geometry: HotGeometry) -> np.ndarray:
    """Makes every row of the layer visible to later steps and returns the attention indices."""
    rows = plan.transfer_rows
    state.identity[plan.req[rows], plan.slot[rows]] = plan.token_pos[rows]
    state.slot_of_pos[plan.req[rows], plan.token_pos[rows]] = plan.slot[rows]
    np.add.at(state.clock, plan.req[rows], 1)
    state.lru[plan.req[rows], plan.slot[rows]] = state.clock[plan.req[rows]]
    physical = hot_row_base[plan.req] + plan.slot
    plan.attn_idx[plan.req[plan.pos_row], plan.pos_j] = _attention_rows(physical[plan.pos_row], geometry)
    return plan.attn_idx


def abort_layer(plan: LayerPlan, state: ResidencyState) -> None:
    """A slot that may hold half of a new row loses its identity; the old content is gone."""
    rows = np.flatnonzero(plan.attempted & (plan.slot >= 0))
    if rows.size == 0:
        return
    request, slot = plan.req[rows], plan.slot[rows]
    replaced = state.identity[request, slot]
    keeps_mapping = state.slot_of_pos[request, replaced] == slot
    state.slot_of_pos[request[keeps_mapping], replaced[keeps_mapping]] = -1
    state.identity[request, slot] = -1
    state.lru[request, slot] = -1
