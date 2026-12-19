# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution policy for HiSparse sources that require host-side I/O."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def requires_piecewise(extra_config: dict[str, Any]) -> bool:
    """Request graph splitting before vLLM finalizes its compilation config."""
    mode = extra_config.get("hisparse_graph_mode", "eager")
    if mode not in ("eager", "piecewise"):
        raise ValueError("hisparse_graph_mode must be 'eager' or 'piecewise'.")
    return mode == "piecewise" and extra_config.get("hisparse_source_store") is not None


def validate_source_execution(
    vllm_config: "VllmConfig", extra_config: dict[str, Any]
) -> None:
    """Validate the effective configuration when binding an external source."""
    model = vllm_config.model_config
    piecewise = requires_piecewise(extra_config)
    if (
        model is None
        or not model.use_mla
        or vllm_config.speculative_config is not None
        or vllm_config.parallel_config.world_size != 1
        or (piecewise and vllm_config.parallel_config.data_parallel_size != 1)
        or (not piecewise and not model.enforce_eager)
    ):
        raise ValueError(
            "The external source requires eager, single-rank MLA HiSparse "
            "with speculative decoding disabled. Only the explicit "
            "hisparse_graph_mode='piecewise' option permits graph execution."
        )
    if not piecewise:
        return

    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    compilation = vllm_config.compilation_config
    if (
        model.enforce_eager
        or compilation.cudagraph_mode != CUDAGraphMode.PIECEWISE
        or vllm_config.parallel_config.use_ubatching
        or compilation.use_inductor_graph_partition
    ):
        raise ValueError(
            "External HiSparse requires PIECEWISE without enforce_eager, DBO "
            "or Inductor graph partition."
        )
    if model.architecture in model.model_class_overrides or not getattr(
        model.hf_text_config, "index_topk", None
    ):
        raise ValueError(
            "External HiSparse PIECEWISE requires a built-in model with index_topk."
        )

    # CUDA V3.2 bypasses the generic MLA custom ops. Only its explicit eager
    # break re-reads the current batch metadata and submits host-side work.
    if model.architecture == "DeepseekV32ForCausalLM":
        if (
            not compilation.use_breakable_cudagraph
            or compilation.mode != CompilationMode.NONE
        ):
            raise ValueError(
                "External DeepSeek V3.2 PIECEWISE requires breakable CUDA "
                "graphs with torch.compile disabled."
            )
        return

    if (
        model.architecture not in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM")
        or compilation.use_breakable_cudagraph
        or not compilation.is_attention_compiled_piecewise()
        or not compilation.splitting_ops_contain_kv_cache_update()
        or compilation.pass_config.fuse_attn_quant
        or compilation.pass_config.fuse_rope_kvcache_cat_mla
    ):
        raise ValueError(
            "External HiSparse requires generic DeepSeek V2/V3 PIECEWISE "
            "with VLLM_COMPILE and Dynamo "
            "splits at the indexer, MLA cache update and attention. Disable "
            "breakable graphs, Inductor graph partition, attention quantization "
            "fusion and MLA KV fusion."
        )
