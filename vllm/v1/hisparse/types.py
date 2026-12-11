# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

# Sealed pages this many positions behind the block-table tail stay pinned so
# a page written by an in-flight step is never handed out under it.
ACTIVE_TAIL_PAGES = 2


@dataclass(frozen=True, slots=True)
class SparseKVPageTransfer:
    """Copy one logical KV page between cache-manager and worker-owned tiers."""

    transfer_id: int
    host_block_id: int
    resident_block_ids: tuple[int, ...]
    restore: bool = False
    # The scheduler's chain hash of the host page; None until the page has one.
    host_block_hash: bytes | None = None


@dataclass(frozen=True, slots=True)
class SparseKVRowMirror:
    """Mirror one contiguous resident-row span into the host cache."""

    source_starts: tuple[int, ...]
    destination_start: int
    num_rows: int
    host_block_hash: bytes | None = None


@dataclass(frozen=True, slots=True)
class SparseKVHostWrite:
    """The page a block copy writes into or reads from.

    One entry per copy of a batch, in the batch's order. A storage tier that owns the host pool uses it to
    name the page and to find the rows; the default backend ignores it.
    """

    cache_id: int
    logical_page: int
    page_hash: bytes | None
    shard: int
    row_offset: int
    num_rows: int
    page_tokens: int


@dataclass(frozen=True, slots=True)
class SparseKVResidencyUpdate:
    """GPU block ids of some of a request's resident pages, per resident group.
    A null block id means the page is read from the host."""

    pages: list[int]
    block_ids: tuple[list[int], ...]


@dataclass(slots=True)
class SparseKVOffloadCommand:
    """Opaque scheduler-to-worker command for one model step."""

    page_transfers: list[SparseKVPageTransfer]
