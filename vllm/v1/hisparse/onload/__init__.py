# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional pooled backing for HiSparse: pages live in DataSystem, the host pool becomes a bounded window.

Enable with ``--attention-config '{"hisparse_config": {"onload_backend": "datasystem"}}'``.
"""
from vllm.v1.hisparse.onload.keys import PRIVATE, SHARED, chain_digest, is_legal, object_key, page_key
from vllm.v1.hisparse.onload.layer import OnloadLayer, PageDirectory
from vllm.v1.hisparse.onload.prefix import PrefixMatch, match_prefix, release_prefix
from vllm.v1.hisparse.onload.pooled_store import PooledPageStore, compact_pairs, masked_pairs
from vllm.v1.hisparse.onload.residency import HotGeometry, LayerPlan, ResidencyState, resolve_layer
from vllm.v1.hisparse.onload.writeback import PageWriter, PrivateTail, WritebackError

__all__ = [
    "HotGeometry", "LayerPlan", "OnloadLayer", "PageDirectory", "PageWriter", "PooledPageStore", "PrefixMatch",
    "PrivateTail", "ResidencyState", "WritebackError", "chain_digest", "compact_pairs", "is_legal", "masked_pairs",
    "match_prefix", "object_key", "page_key", "release_prefix", "resolve_layer", "PRIVATE", "SHARED",
]
