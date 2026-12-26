# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete private HiSparse blocks sharing a single immutable allocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hisparse_onload import PageTransfer
    from yr.datasystem.hisparse import PrivateRequest


@dataclass(eq=False)
class ExtentOwner:
    owner: PrivateRequest
    transfer: PageTransfer
    pages: int

    def drop(self):
        if self.pages == 1:
            self.transfer.discard_host_cache()
            self.owner.close()
        self.pages -= 1


def mirror_runs(requests, scheduled, get_blocks, layout, width, owns):
    if width == 1:
        return ()
    groups = []
    rows = layout.source_rows
    for rid, start, length in scheduled:
        snap = requests.get(rid)
        if snap is None or not snap.producer:
            continue
        first = max((start + rows - 1) // rows, len(snap.keys) * layout.rows // rows)
        end = min(snap.length, start + length) // rows
        if end - first < 2:
            continue
        blocks = get_blocks(rid).blocks[layout.source_id]
        run = []
        for index, block in enumerate(blocks[first:end], first):
            if (
                owns(rid, index, block)
                if owns
                else block.ref_cnt == 1
                and block.block_hash is None
                and block.block_id > 0
            ):
                run.append(block.block_id)
                if len(run) < width:
                    continue
            if len(run) > 1:
                groups.append(tuple(run))
            run = []
        if len(run) > 1:
            groups.append(tuple(run))
    return tuple(groups)


def transfer_run(layer, command, start, page):
    run = whole_run(layer, command, start, page)
    return (
        run
        if all(b in command.exclusive and layer.pages[b].users == 1 for b in run)
        else ()
    )


def whole_run(layer, command, start, page):
    if not isinstance(page.binding, ExtentOwner) or page.extent_index != 0:
        return ()
    count = page.ref.size // layer.page_bytes
    blocks = command.source[start : start + count]
    if (start + count) * layer.page_rows > command.snapshot.length:
        return ()
    if len(blocks) != count or page.binding.pages != count:
        return ()
    for pos, block in enumerate(blocks):
        other = layer.pages[block]
        if (
            other.valid != layer.full_mask
            or other.binding is not page.binding
            or other.ref != page.ref
            or other.extent_index != pos
        ):
            return ()
    return blocks


def copy_run(owner, role, layer, blocks):
    from hisparse_onload.async_seal import commit_confirmed

    size = layer.page_bytes
    write = owner.store.begin_write(role, size * len(blocks))
    try:
        for i, block in enumerate(blocks):
            page = layer.pages[block]
            with page.transfer.store.acquire_read(page.ref) as lease:
                write.view[i * size : (i + 1) * size] = page.view(lease.view, size)
        return commit_confirmed(owner.store, write, role, size * len(blocks))
    except BaseException:
        owner.store.abort(write)
        raise


def extent_table(records, layout, start, end, limit):
    if not isinstance(records, list):
        raise ValueError("Invalid HiSparse source extent directory")
    pages = {}
    for item in records:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("Invalid HiSparse source extent")
        name, first, count = item
        if (
            not isinstance(name, str)
            or name not in layout.sources
            or type(first) is not int
            or type(count) is not int
            or not 2 <= count <= limit
            or first * layout.source_rows < start
            or (first + count) * layout.source_rows > end
        ):
            raise ValueError("HiSparse source extent outside private full pages")
        for pos in range(count):
            key = name, first + pos
            if key in pages:
                raise ValueError("Overlapping HiSparse source extents")
            pages[key] = (first, pos, count)
    return pages
