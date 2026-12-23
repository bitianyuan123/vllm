# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer contract between HiSparse residency and a host-mediated source."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

import torch

from vllm.v1.hisparse.plan_export import MissRows


class HiSparseSource(Protocol):
    """Rows are physical, including the host null block. No scheduler ownership."""

    def prepare_device(self) -> None: ...

    def gather_device(self, destination: torch.Tensor, rows: MissRows) -> bool: ...

    def try_device_only(self, counts: torch.Tensor) -> bool: ...

    @property
    def poisoned(self) -> bool: ...

    def prepare_misses(
        self,
        rows: MissRows,
        *,
        req_id_per_token: torch.Tensor,
        state_indices: torch.Tensor | None,
    ) -> list[list[int]]: ...

    def gather(
        self,
        destination: torch.Tensor,
        pairs: Iterable[Sequence[int]],
        stream=None,
        *,
        require_valid: bool = True,
    ) -> None: ...

    def gather_mask(
        self,
        destination: torch.Tensor,
        source_rows: torch.Tensor,
        destination_rows: torch.Tensor,
        mask: torch.Tensor,
        *,
        require_valid: bool = False,
    ) -> None: ...

    def mirror(
        self,
        source: torch.Tensor,
        runs: Iterable[tuple[int, int, int]],
        stream=None,
    ) -> None: ...

    def clone(self, copies: Iterable[tuple[int, int]]) -> None: ...
    def release(self, block: int) -> None: ...
    def retry_releases(self, *, drained: bool = False) -> None: ...
    def close(self) -> None: ...
