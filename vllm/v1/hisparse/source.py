# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer contract between HiSparse residency and a host-mediated source."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Protocol

import torch

from vllm.v1.hisparse.plan_export import MissRows

if TYPE_CHECKING:
    import numpy as np

    from vllm.config import VllmConfig


class HiSparseSource(Protocol):
    """Rows are physical, including the host null block. No scheduler ownership."""

    def try_device_only(self, counts: torch.Tensor) -> bool: ...

    @property
    def poisoned(self) -> bool: ...

    def prepare_misses(
        self,
        rows: MissRows,
        *,
        req_id_per_token: torch.Tensor,
        state_indices: torch.Tensor | None,
    ) -> list[list[int]] | np.ndarray: ...

    def gather(
        self,
        destination: torch.Tensor,
        pairs: Iterable[Sequence[int]] | np.ndarray,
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


class HiSparseSourceProvider(Protocol):
    """One provider per engine instance, shared by all bound layers."""

    def bind_layer(self, host_cache: torch.Tensor) -> HiSparseSource: ...
    def check(self) -> None: ...
    def stats(self) -> dict | None: ...
    def close(self) -> None: ...


def open_source_pool(config: VllmConfig) -> HiSparseSourceProvider | None:
    from vllm.v1.hisparse.source_config import source_options, source_store_config

    options = source_options(getattr(config, "kv_transfer_config", None))
    if options is None:
        return None
    name = options.get("hisparse_source_provider", "pages")
    if name == "pages":
        from vllm.v1.hisparse.external_source import PageSourcePool

        return PageSourcePool.open(config)

    from importlib.metadata import entry_points

    settings = source_store_config(config)
    assert settings is not None
    factories = tuple(entry_points(group="vllm.hisparse_sources", name=name))
    if len(factories) != 1:
        raise ValueError(f"Expected one installed HiSparse source named {name!r}")
    pool = factories[0].load()(config=config, settings=dict(settings))
    if not all(
        callable(getattr(pool, method, None))
        for method in ("bind_layer", "check", "stats", "close")
    ):
        close = getattr(pool, "close", None)
        if callable(close):
            close()
        raise TypeError(f"Invalid HiSparse provider {name!r}")
    return pool
