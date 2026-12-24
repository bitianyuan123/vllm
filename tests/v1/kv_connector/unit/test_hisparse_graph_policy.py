# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check external HiSparse graph boundaries without capturing CUDA work."""

import pytest
import torch
from transformers import DeepseekV3Config

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.v1.hisparse.external_source import source_store_config


@pytest.fixture
def config(tmp_path, request):
    model = DeepseekV3Config(
        num_hidden_layers=2, hidden_size=256, num_attention_heads=8
    )
    model.architectures = [getattr(request, "param", "DeepseekV3ForCausalLM")]
    model.index_topk = 128
    model.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=256
        ),
        device_config=DeviceConfig("cpu"),
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "hisparse_source_store": {"namespace": "test"},
            "hisparse_graph_mode": "piecewise",
        },
    )
    # CPU platform defaults disable CUDA graphs. Exercise the finalized policy
    # with vLLM's actual Dynamo split list, independently of the test platform.
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        use_inductor_graph_partition=False,
        use_breakable_cudagraph=False,
        pass_config={"fuse_attn_quant": False, "fuse_rope_kvcache_cat_mla": False},
    )
    config.compilation_config.set_splitting_ops_for_v1("allgather_reducescatter")
    return config


def test_piecewise_is_opt_in_for_external_sources(config):
    extra = config.kv_transfer_config.kv_connector_extra_config
    assert not HiSparseConnector.requires_piecewise_for_cudagraph({})
    assert HiSparseConnector.requires_piecewise_for_cudagraph(extra)
    assert source_store_config(config) == {"namespace": "test"}
    del extra["hisparse_graph_mode"]
    assert not HiSparseConnector.requires_piecewise_for_cudagraph(extra)
    with pytest.raises(ValueError, match="eager, single-rank MLA"):
        source_store_config(config)
    config.model_config.enforce_eager = True
    assert source_store_config(config) == {"namespace": "test"}
    extra["hisparse_graph_mode"] = "full"
    with pytest.raises(ValueError, match="hisparse_graph_mode"):
        source_store_config(config)


def test_multi_connector_propagates_piecewise(config):
    extra = config.kv_transfer_config.kv_connector_extra_config
    extra["hisparse_indexer_mode"] = "offloader"
    parent = {
        "connectors": [
            {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
            {
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": extra,
            },
        ]
    }
    assert MultiConnector.requires_piecewise_for_cudagraph(parent)
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config=parent,
    )
    assert source_store_config(config) == {"namespace": "test"}


@pytest.mark.parametrize(
    "op",
    [
        "vllm::sparse_attn_indexer",
        "vllm::unified_mla_attention_with_output",
        "vllm::unified_mla_kv_cache_update",
    ],
)
def test_missing_eager_boundary_blocks_piecewise(config, op):
    config.compilation_config.splitting_ops.remove(op)
    with pytest.raises(ValueError, match="Dynamo"):
        source_store_config(config)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("mode", CompilationMode.NONE),
        ("cudagraph_mode", CUDAGraphMode.FULL_AND_PIECEWISE),
        ("cudagraph_mode", CUDAGraphMode.FULL_DECODE_ONLY),
        ("cudagraph_mode", CUDAGraphMode.FULL),
        ("cudagraph_mode", CUDAGraphMode.NONE),
        ("use_breakable_cudagraph", True),
        ("use_inductor_graph_partition", True),
    ],
)
def test_incompatible_graph_execution_fails_closed(config, option, value):
    setattr(config.compilation_config, option, value)
    with pytest.raises(ValueError, match="PIECEWISE"):
        source_store_config(config)


@pytest.mark.parametrize("fusion", ["fuse_attn_quant", "fuse_rope_kvcache_cat_mla"])
def test_fusion_cannot_bypass_the_split_points(config, fusion):
    setattr(config.compilation_config.pass_config, fusion, True)
    with pytest.raises(ValueError, match="fusion"):
        source_store_config(config)


def test_piecewise_requires_a_single_rank_across_replicas(config):
    config.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="single-rank"):
        source_store_config(config)


def test_piecewise_rejects_replaced_model_forward(config):
    config.model_config.model_class_overrides["DeepseekV3ForCausalLM"] = (
        "vllm.models.deepseek_v32.nvidia.model:DeepseekV32ForCausalLM"
    )
    with pytest.raises(ValueError, match="built-in model"):
        source_store_config(config)


@pytest.mark.parametrize("config", ["DeepseekV32ForCausalLM"], indirect=True)
def test_specialized_v32_requires_breakable_piecewise(config):
    with pytest.raises(ValueError, match="breakable CUDA"):
        source_store_config(config)
    compilation = config.compilation_config
    compilation.use_breakable_cudagraph = True
    with pytest.raises(ValueError, match="torch.compile disabled"):
        source_store_config(config)
    compilation.mode = CompilationMode.NONE
    compilation.splitting_ops = []
    assert source_store_config(config) == {"namespace": "test"}
    config.parallel_config.enable_dbo = True
    with pytest.raises(ValueError, match="DBO"):
        source_store_config(config)


def test_v32_replay_uses_live_slots_and_excludes_padding():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.forward_context import (
        ForwardContext,
        get_forward_context,
        override_forward_context,
    )
    from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
    from vllm.models.deepseek_v32.attention import _hisparse_replay_rows

    # Replay just the host segment on CPU, retaining the same graph-owned tensors.
    capture = BreakableCUDAGraphCapture()
    kv = torch.arange(4).reshape(4, 1)
    rope = kv + 10
    output = torch.ones_like(kv)
    cache = torch.full((6, 2), -1)

    def update():
        context = get_forward_context()
        rows = _hisparse_replay_rows(
            kv,
            rope,
            context.slot_mapping["layer"],
            output,
            context.attn_metadata["layer"].num_actual_tokens,
        )
        if rows is not None:
            values, positions, slots = rows
            cache.index_copy_(0, slots, torch.cat((values, positions), dim=1))

    capture.segments.append(update)
    for count, slots in [(2, [2, 4, -1, -1]), (1, [1, -1, -1, -1]), (0, [-1] * 4)]:
        mapping = torch.tensor(slots)
        metadata = MLACommonMetadata(
            num_reqs=count,
            max_query_len=1,
            max_seq_len=8,
            num_actual_tokens=count,
            query_start_loc=torch.arange(count + 1),
            slot_mapping=mapping,
            num_decodes=count,
            num_decode_tokens=count,
            num_prefills=0,
        )
        context = ForwardContext(
            no_compile_layers={},
            attn_metadata={"layer": metadata},
            slot_mapping={"layer": mapping},
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        )
        with override_forward_context(context):
            capture.replay()
        assert output[count:].count_nonzero() == 0
        kv.add_(100)
    assert cache.tolist() == [[-1, -1], [100, 10], [0, 10], [-1, -1], [1, 11], [-1, -1]]
    full_slots = torch.arange(4)
    full = _hisparse_replay_rows(kv, rope, full_slots, output, 4)
    assert full is not None
    assert full[0] is kv and full[1] is rope and full[2] is full_slots
    with pytest.raises(RuntimeError, match="slot mapping"):
        _hisparse_replay_rows(kv, rope, torch.tensor([2]), output, 2)


def test_dynamo_keeps_source_access_outside_captured_segments(config):
    from vllm.compilation.backends import split_graph
    from vllm.model_executor.layers import sparse_attn_indexer  # noqa: F401
    from vllm.model_executor.layers.attention import mla_attention  # noqa: F401

    ops = torch.ops.vllm

    def forward(x, topk):
        kv = x.sin()
        ops.sparse_attn_indexer(
            x,
            "index",
            kv,
            x,
            None,
            kv,
            x,
            quant_block_size=128,
            scale_fmt=None,
            topk_tokens=8,
            head_dim=128,
            max_model_len=256,
            total_seq_lens=256,
            topk_indices_buffer=topk,
            skip_k_cache_insert=False,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="layer",
        )
        dep = ops.unified_mla_kv_cache_update(kv, kv, "layer", "auto", x)
        out = torch.empty_like(x)
        ops.unified_mla_attention_with_output(
            x, kv, kv, out, "layer", kv_cache_dummy_dep=dep
        )
        return out.cos()

    _, items = split_graph(
        torch.fx.symbolic_trace(forward), config.compilation_config.splitting_ops
    )
    assert not items[0].is_splitting_graph and not items[-1].is_splitting_graph
    assert [
        node.target
        for item in items
        if item.is_splitting_graph
        for node in item.graph.graph.nodes
        if node.op == "call_function"
    ] == [
        ops.sparse_attn_indexer,
        ops.unified_mla_kv_cache_update,
        ops.unified_mla_attention_with_output,
    ]


def test_provider_is_per_engine_and_never_registers_logical_rows(
    config, monkeypatch, tmp_path
):
    from vllm.v1.hisparse.runtime import HiSparseHostPool
    from vllm.v1.kv_cache_interface import KVCacheConfig

    extra = config.kv_transfer_config.kv_connector_extra_config
    extra["hisparse_source_provider"] = "cpu_rows"
    config.cache_config.enable_prefix_caching = False
    info = tmp_path / "example_rows-1.0.dist-info"
    info.mkdir()
    (info / "entry_points.txt").write_text(
        "[vllm.hisparse_sources]\ncpu_rows = cpu_rows_provider:open_pool\n"
    )
    (tmp_path / "cpu_rows_provider.py").write_text(
        "from vllm.v1.hisparse.external_source import PageSourcePool\n"
        "from vllm.v1.hisparse.plan_export import HostPlanExporter\n"
        "class ProviderTransport:\n"
        "    profile = False\n"
        "    store = None\n"
        "def open_pool(*, config, settings):\n"
        "    assert settings == {'namespace': 'test'}\n"
        "    return PageSourcePool(ProviderTransport(), HostPlanExporter())\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    caches = KVCacheConfig(num_blocks=2, kv_cache_tensors=[], kv_cache_groups=[])
    a = HiSparseHostPool(config, caches)
    b = HiSparseHostPool(config, caches)
    assert a.source_pool is not None and b.source_pool is not None
    assert a.source_pool is not b.source_pool
    assert a.allocate(128).is_meta and a.registered is None
    assert a.allocate(128) is a.backing
    assert b.backing is None
    a.source_pool.close()
    b.source_pool.close()


def test_provider_cannot_silently_take_joint_prefix_ownership(config):
    from vllm.v1.hisparse.source import open_source_pool

    extra = config.kv_transfer_config.kv_connector_extra_config
    extra["hisparse_source_provider"] = "unknown_provider"
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="Joint HiSparse prefixes"):
        open_source_pool(config)
    config.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError, match="Expected one installed"):
        open_source_pool(config)
    extra["hisparse_source_provider"] = "not.a.module"
    with pytest.raises(ValueError, match="named source"):
        open_source_pool(config)
