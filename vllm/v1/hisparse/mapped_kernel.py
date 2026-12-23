# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather physical resolver misses from a fixed table of mapped DS pages."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gather(
    source,
    slots,
    counts,
    table,
    hot,
    valid,
    claims,
    generation,
    K: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    COLUMNS: tl.constexpr,
    HOT_PAGES: tl.constexpr,
    HOT_ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    b = tl.program_id(0)
    count = tl.load(counts + b)
    epoch = tl.load(generation)
    if (count < 0) | (count > K):
        tl.atomic_xchg(valid, 0)
        return
    for j in range(tl.program_id(1), count, tl.num_programs(1)):
        i = b.to(tl.int64) * K + j
        dst = tl.load(slots + i).to(tl.int64)
        if dst >= 0:
            row = tl.load(source + i).to(tl.int64)
            block = row // PAGE_ROWS
            off = row % PAGE_ROWS
            ok = (block > 0) & (block < PAGES) & (dst < HOT_PAGES * HOT_ROWS)
            entry = table + block * COLUMNS
            address = tl.load(entry, mask=ok, other=0)
            bits = tl.load(entry + 1 + off // 32, mask=ok, other=0)
            if (address == 0) | (((bits >> (off % 32)) & 1) == 0):
                tl.atomic_xchg(valid, 0)
            else:
                claim = (epoch << 32) | row
                old = tl.atomic_xchg(claims + dst, claim, sem="relaxed")
                if (old >> 32) != epoch:
                    start = address.to(tl.pointer_type(tl.uint8)) + off * WIDTH
                    target = hot + (dst // HOT_ROWS) * STRIDE + (dst % HOT_ROWS) * WIDTH
                    x = tl.arange(0, TILE)
                    data = tl.load(start + x, x < WIDTH, 0)
                    tl.store(target + x, data, x < WIDTH)
                elif old != claim:
                    tl.atomic_xchg(valid, 0)


def gather(rows, table, hot, valid, page_rows, claims, generation):
    batch, k = rows.source.shape
    width = hot.size(2)
    generation.add_(1)
    _gather[(batch, min(32, k))](
        rows.source,
        rows.destination,
        rows.counts,
        table,
        hot,
        valid,
        claims,
        generation,
        k,
        table.size(0),
        page_rows,
        table.size(1),
        hot.size(0),
        hot.size(1),
        hot.stride(0),
        width,
        triton.next_power_of_2(width),
        num_warps=1 if width <= 256 else 4,
    )
    torch._assert_async(valid, "Invalid HiSparse mapped page, row, count or target")
