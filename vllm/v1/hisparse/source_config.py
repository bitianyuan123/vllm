# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ownership of HiSparse source rows and the indexer prefix cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig


def _has_options(extra: dict[str, Any]) -> bool:
    return (
        extra.get("hisparse_source_store") is not None
        or "hisparse_indexer_mode" in extra
        or "hisparse_graph_mode" in extra
        or "hisparse_pd_handoff" in extra
        or "hisparse_plan_export" in extra
        or "hisparse_device_fast_path" in extra
        or "mapped_history_bytes" in extra
    )


def _has_external_child(child: dict[str, Any]) -> bool:
    extra = child.get("kv_connector_extra_config", {})
    return _has_options(extra) or (
        child.get("kv_connector") == "MultiConnector"
        and any(_has_external_child(c) for c in extra.get("connectors", ()))
    )


def source_options(transfer: KVTransferConfig | None) -> dict[str, Any] | None:
    """Resolve the same options on the parent config and MultiConnector child."""
    if transfer is None:
        return None
    extra = transfer.kv_connector_extra_config
    if transfer.kv_connector == "MultiConnector":
        children = extra.get("connectors", ())
        if _has_options(extra):
            raise ValueError("Put external HiSparse options on HiSparseConnector.")
        if not any(_has_external_child(c) for c in children):
            return None
        by_name = {c.get("kv_connector"): c for c in children}
        if (
            len(children) != 2
            or by_name.keys() != {"HiSparseConnector", "OffloadingConnector"}
            or transfer.kv_connector_module_path
            or extra.get("load_policy") is not None
            or any(
                c.get("kv_role") != "kv_both" or c.get("kv_connector_module_path")
                for c in children
            )
            or _has_options(
                by_name["OffloadingConnector"].get("kv_connector_extra_config", {})
            )
        ):
            raise ValueError(
                "External HiSparse MultiConnector requires only the built-in "
                "HiSparseConnector and OffloadingConnector, both kv_both, with "
                "the default load policy."
            )
        extra = by_name["HiSparseConnector"].get("kv_connector_extra_config", {})
        if extra.get("hisparse_indexer_mode") != "offloader":
            raise ValueError(
                "External HiSparse MultiConnector requires "
                "hisparse_indexer_mode='offloader' on HiSparseConnector."
            )
    elif not _has_options(extra):
        return None
    elif (
        transfer.kv_connector != "HiSparseConnector"
        or transfer.kv_connector_module_path
    ):
        raise ValueError("External HiSparse options require HiSparseConnector.")

    if not isinstance(extra.get("hisparse_source_store"), dict):
        raise ValueError("HiSparse requires a hisparse_source_store configuration.")
    if extra.get("hisparse_indexer_mode", "joint") not in ("joint", "offloader"):
        raise ValueError("Unknown HiSparse hisparse_indexer_mode.")
    if extra.get("hisparse_plan_export", "auto") not in ("auto", "compact", "packed"):
        raise ValueError(
            "HiSparse hisparse_plan_export must be auto, compact or packed."
        )
    if not isinstance(extra.get("hisparse_device_fast_path", True), bool):
        raise ValueError("HiSparse hisparse_device_fast_path must be a boolean.")
    if type(extra.get("hisparse_pd_handoff", False)) is not bool:
        raise ValueError("HiSparse P/D handoff flag must be boolean")
    budget = extra.get("mapped_history_bytes", 0)
    if type(budget) is not int or not 0 <= budget < 1 << 63:
        raise ValueError("mapped_history_bytes must be a nonnegative integer.")
    if budget:
        store = extra["hisparse_source_store"]
        if (
            store.get("backend", "datasystem") != "datasystem"
            or store.get("rh2d_mode", "staged") != "staged"
            or not store.get("local")
            or store.get("owner", store["local"]) != store["local"]
            or any(k in store for k in ("read_transport", "host_cache", "row_cache"))
        ):
            raise ValueError("mapped_history_bytes requires a local DataSystem source.")
    return extra


def validate_source_topology(config: VllmConfig) -> None:
    """Check the complete topology before vLLM builds per-connector copies."""
    transfer = config.kv_transfer_config
    options = source_options(transfer)
    if options is None:
        return
    assert transfer is not None
    hisparse = config.attention_config.hisparse_config
    assert hisparse is not None
    if (
        hisparse.auto_total_host_mem_gib is not None
        or config.cache_config.kv_offloading_size is not None
    ):
        raise ValueError(
            "External HiSparse requires explicit connector budgets. Remove "
            "auto_total_host_mem_gib and --kv-offloading-size."
        )
    if options.get("hisparse_pd_handoff") and (
        transfer.kv_connector != "HiSparseConnector"
        or not uses_external_prefix(config)
        or options.get("mapped_history_bytes")
        or options["hisparse_source_store"].get("backend", "datasystem") != "datasystem"
    ):
        raise ValueError(
            "HiSparse P/D requires joint DataSystem prefixes without mapping"
        )
    if options.get("hisparse_indexer_mode") == "offloader" and (
        transfer.kv_connector != "MultiConnector"
        or not config.cache_config.enable_prefix_caching
    ):
        raise ValueError(
            "HiSparse offloader mode requires MultiConnector and prefix caching."
        )
    if config.cache_config.enable_prefix_caching and not hisparse.eager_host_mirror:
        raise ValueError(
            "HiSparse external prefix caching requires eager_host_mirror=True "
            "so a one-token prefill chunk is mirrored before publication."
        )


def uses_external_prefix(config: VllmConfig) -> bool:
    """Only the standalone connector imports and publishes joint manifests."""
    options = source_options(config.kv_transfer_config)
    return (
        options is not None
        and options.get("hisparse_indexer_mode", "joint") == "joint"
        and config.cache_config.enable_prefix_caching
    )
