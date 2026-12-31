# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse the immutable address part of one step's mirrors across compatible layers."""

from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType

Run = tuple[int, int, int]
SingleRows = Mapping[int, tuple[int, int]]


class MirrorRuns:
    replayable_mirrors = True

    def __init__(self, runs: Iterable[Run]):
        self._runs = tuple(map(tuple, runs))
        self._cached: tuple[tuple[int, int, int], SingleRows | None] | None = None

    def __iter__(self) -> Iterator[Run]:
        return iter(self._runs)

    def single_rows(
        self, source_rows: int, blocks: int, page_rows: int
    ) -> SingleRows | None:
        """Return block → (offset, source row) if the single-row path applies."""
        if len(self._runs) < 2:
            return None
        key = (source_rows, blocks, page_rows)
        cached = self._cached
        if cached is not None and cached[0] == key:
            return cached[1]
        singles: dict[int, tuple[int, int]] = {}
        for src, dst, count in self._runs:
            if count != 1 or not 0 <= src < source_rows:
                break
            block, row = divmod(dst, page_rows)
            if not 0 < block < blocks or block in singles:
                break
            singles[block] = (row, src)
        result = MappingProxyType(singles) if len(singles) == len(self._runs) else None
        self._cached = (key, result)
        return result
