# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse external source and native indexer offloading."""

import pytest
import torch
from transformers import DeepseekV3Config

from tests.v1.core.test_prefix_caching import (
    HISPARSE_BLOCK_SIZE,
    _allocate_scheduled,
    _host_manager,
    _publish_hisparse_pages,
    make_hisparse_kv_cache_config,
    make_hisparse_kv_cache_manager,
    make_kv_cache_config,
    make_request,
)
from tests.v1.kv_connector.unit.utils import as_single_stage, create_vllm_config
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    HiSparseConfig,
    KVTransferConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
    HiSparseConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.platforms import current_platform
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.hisparse.external_prefix import PrefixWorker
from vllm.v1.hisparse.external_source import PageSourcePool, source_store_config
from vllm.v1.hisparse.plan_export import HostPlanExporter
from vllm.v1.hisparse.source_config import source_options, uses_external_prefix
from vllm.v1.kv_cache_interface import KVCacheGroupRole
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    GPULoadStoreSpec,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)


@pytest.fixture(autouse=True)
def hisparse_platform(monkeypatch):
    monkeypatch.setattr(current_platform, "support_hybrid_kv_cache", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )


def connector(name, **extra):
    return dict(kv_connector=name, kv_role="kv_both", kv_connector_extra_config=extra)


def children():
    return [
        connector(
            "HiSparseConnector",
            host_pool_gib=1,
            hisparse_source_store={"namespace": "private"},
            hisparse_indexer_mode="offloader",
        ),
        connector("OffloadingConnector", cpu_bytes_to_use=1 << 20),
    ]


@pytest.fixture
def model_path(tmp_path):
    init_none_hash(sha256)
    model = DeepseekV3Config(
        num_hidden_layers=2, hidden_size=256, num_attention_heads=8
    )
    model.architectures = ["DeepseekV3ForCausalLM"]
    model.index_topk = 128
    model.save_pretrained(tmp_path)
    return str(tmp_path)


def test_native_offloader_keeps_transferable_groups(model_path):
    config = create_vllm_config(
        model=model_path,
        max_model_len=128,
        **connector("OffloadingConnector", cpu_bytes_to_use=1 << 20),
    )
    caches = as_single_stage(make_kv_cache_config(HISPARSE_BLOCK_SIZE, 32))
    offloader = KVConnectorFactory.create_connector(
        config, KVConnectorRole.SCHEDULER, caches
    )
    request = make_request("request", list(range(64)), HISPARSE_BLOCK_SIZE, sha256)
    assert (
        offloader.get_loaded_kv_cache_group_ids(request)
        == caches.prefix_cacheable_group_ids
        == (0,)
    )
    offloader.shutdown()


def test_hisparse_indexer_offload_rejects_missing_group(model_path):
    config = create_vllm_config(
        model=model_path,
        max_model_len=128,
        **connector("MultiConnector", connectors=children()),
    )
    config.model_config.enforce_eager = True
    caches = make_hisparse_kv_cache_config(32, 16)
    caches.kv_cache_groups[1].role = KVCacheGroupRole.DEFAULT
    with pytest.raises(ValueError, match="indexer group"):
        KVConnectorFactory.create_connector(config, KVConnectorRole.SCHEDULER, caches)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("drop_host", [None, 0, 2])
def test_hisparse_indexer_offload_uses_only_resident_host_prefix(
    model_path, reverse, drop_host
):
    pair = children()
    if reverse:
        pair.reverse()
    config = create_vllm_config(
        model=model_path,
        max_model_len=128,
        block_size=HISPARSE_BLOCK_SIZE,
        **connector("MultiConnector", connectors=pair),
    )
    config.model_config.enforce_eager = True
    assert source_store_config(config) == {"namespace": "private"}
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    multi = KVConnectorFactory.create_connector(
        config, KVConnectorRole.SCHEDULER, as_single_stage(manager.kv_cache_config)
    )
    assert isinstance(multi, MultiConnector)
    multi.bind_kv_cache_manager(manager)
    sub = multi.sub_connectors
    source, indexer = sub[::-1] if reverse else sub
    assert isinstance(source, HiSparseConnector)
    assert isinstance(indexer, OffloadingConnector)
    assert source.connector_scheduler is not None
    assert source.connector_scheduler.external is None
    assert source_store_config(source._vllm_config) == source_store_config(config)
    assert source_store_config(indexer._vllm_config) is None

    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, original, len(tokens)) is not None
    _publish_hisparse_pages(manager)
    host, index, _, _ = manager.get_blocks(original.request_id).blocks
    host_ids = [block.block_id for block in host]
    missing_index = index[1].block_id
    assert source.has_pending_push_work()
    metadata = source.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(metadata, HiSparseConnectorMetadata)
    assert host_ids[0] in metadata.released_sources
    assert not metadata.prefix_loads and not metadata.prefix_saves
    next_metadata = source.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(next_metadata, HiSparseConnectorMetadata)
    assert not next_metadata.released_sources
    manager.free(original)
    manager.block_pool.evict_blocks({missing_index})

    store = indexer.scheduler.manager
    keys = [make_offload_key(h, 1) for h in original.block_hashes]
    ctx = ReqContext(original.request_id)
    trigger = StoreTrigger.ON_COMPUTE
    assert store.prepare_store(keys, ctx, trigger=trigger) is not None
    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    multi.on_new_request(resumed)
    blocks, local, _ = manager.get_computed_blocks(resumed)
    assert local == HISPARSE_BLOCK_SIZE
    assert multi.get_num_new_matched_tokens(resumed, local) == (None, False)
    transfer = CompletedTransfer(keys, ctx, trigger, success=True)
    store.on_step_end(StepEndContext(transfers=[transfer]))
    assert multi.get_num_new_matched_tokens(resumed, local) == (
        2 * HISPARSE_BLOCK_SIZE,
        True,
    )
    assert multi.get_loaded_kv_cache_group_ids(resumed) == (1,)
    assert source.get_num_new_matched_tokens(resumed, local) == (0, False)

    assert source.get_loaded_kv_cache_group_ids(resumed) == ()
    if drop_host is not None:
        _host_manager(manager).block_pool.evict_blocks({host_ids[drop_host]})
        retry = make_request("retry", tokens, HISPARSE_BLOCK_SIZE, sha256)
        multi.on_new_request(retry)
        _, local, _ = manager.get_computed_blocks(retry)
        expected = drop_host * HISPARSE_BLOCK_SIZE - local
        assert multi.get_num_new_matched_tokens(retry, local) == (
            expected,
            expected > 0,
        )
    else:
        imported = 2 * HISPARSE_BLOCK_SIZE
        assert (
            manager.allocate_slots(
                resumed,
                num_new_tokens=0,
                num_new_computed_tokens=local,
                new_computed_blocks=blocks,
                num_external_computed_tokens=imported,
                delay_cache_blocks=True,
                skip_zeroing_group_ids=multi.get_loaded_kv_cache_group_ids_for_prefix(
                    resumed, local + imported
                ),
            )
            is not None
        )
        allocated = manager.get_blocks(resumed.request_id)
        multi.update_state_after_alloc(resumed, allocated, imported)
        command = multi.build_connector_meta(SchedulerOutput.make_empty())
        source_meta, index_meta = (
            command.metadata[::-1] if reverse else command.metadata
        )
        assert isinstance(source_meta, HiSparseConnectorMetadata)
        assert isinstance(index_meta, OffloadingConnectorMetadata)
        assert not source_meta.prefix_loads and not source_meta.prefix_saves
        (job,) = index_meta.load_jobs.values()
        assert job.req_id == resumed.request_id
        assert isinstance(job.dst_spec, GPULoadStoreSpec)
        assert job.dst_spec.block_ids.tolist() == allocated.get_block_ids()[1][1:3]
    multi.shutdown()


@pytest.mark.parametrize("split", [False, True])
def test_private_source_recycling_without_joint_prefix(model_path, split):
    testing = pytest.importorskip("hisparse_onload.testing")
    from hisparse_onload import PageTransfer

    source, offloader = children()
    if split:
        options = connector("MultiConnector", connectors=[source, offloader])
    else:
        source["kv_connector_extra_config"].pop("hisparse_indexer_mode")
        options = source
    config = create_vllm_config(model=model_path, max_model_len=128, **options)
    config.model_config.enforce_eager = True
    config.cache_config.enable_prefix_caching = split
    assert not uses_external_prefix(config)

    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=split)
    caches = as_single_stage(manager.kv_cache_config)
    root_connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.SCHEDULER, caches
    )
    root_connector.bind_kv_cache_manager(manager)
    pool = _host_manager(manager).block_pool
    (block,) = pool.get_new_blocks(1)
    if split:
        assert isinstance(root_connector, MultiConnector)
        scheduler = root_connector.sub_connectors[0]
    else:
        scheduler = root_connector
    assert isinstance(scheduler, HiSparseConnector)
    assert scheduler.connector_scheduler is not None
    assert scheduler.connector_scheduler.external is None
    scheduler.build_connector_meta(SchedulerOutput.make_empty())
    pool.free_blocks([block])
    assert scheduler.has_pending_push_work()
    metadata = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(metadata, HiSparseConnectorMetadata)
    released = metadata.released_sources
    assert released == (block.block_id,)

    pages = PageSourcePool(
        PageTransfer(testing.fixture_store(4096)), HostPlanExporter()
    )
    layer = pages.bind_layer(
        torch.empty((16, 16, 16), dtype=torch.uint8, device="meta")
    )
    worker = HiSparseConnectorWorker(config, caches)
    try:
        unexpected = HiSparseConnectorMetadata(
            None, (), (), {}, True, {}, released_sources=released
        )
        with pytest.raises(RuntimeError, match="no external source"):
            worker.start_step(unexpected, None)
        worker.external_sources = (layer,)
        unexpected.prefix_loads = {"stale": ()}
        with pytest.raises(RuntimeError, match="joint prefix"):
            worker.start_step(unexpected, None)
        assert (
            PrefixWorker.bind_if_joint(
                config, caches, pages.transfer, {"source": layer}, {}
            )
            is None
        )
        layer.mirror(
            torch.zeros((1, 16, 16), dtype=torch.uint8), [(0, block.block_id * 16, 16)]
        )
        page = layer.pages[block.block_id]
        worker._release_source_blocks(released)
        assert page.users == 0 and not layer.pages
        worker._release_source_blocks(())
        assert not layer.retired
    finally:
        layer.close()
        pages.close()
        root_connector.shutdown()


def test_mapped_history_requires_one_local_store():
    pair = children()
    opts = pair[0]["kv_connector_extra_config"]
    opts["mapped_history_bytes"] = 65536
    store = opts["hisparse_source_store"]
    store["local"] = dict(host="127.0.0.1", port=31212)
    transfer = KVTransferConfig(**connector("MultiConnector", connectors=pair))
    resolved = source_options(transfer)
    assert resolved is not None and resolved["mapped_history_bytes"] == 65536
    assert "mapped_history_bytes" not in resolved["hisparse_source_store"]
    for override in (
        dict(owner=dict(host="other")),
        dict(rh2d_mode="required"),
        dict(row_cache={}),
        dict(read_transport={}),
    ):
        with pytest.raises(ValueError, match="local DataSystem"):
            source_options(
                KVTransferConfig(
                    **connector(
                        "HiSparseConnector",
                        mapped_history_bytes=1,
                        hisparse_source_store={**store, **override},
                    )
                )
            )
    for budget in (-1, False, 1 << 63):
        with pytest.raises(ValueError, match="nonnegative"):
            source_options(
                KVTransferConfig(
                    **connector(
                        "HiSparseConnector",
                        mapped_history_bytes=budget,
                        hisparse_source_store=store,
                    )
                )
            )


@pytest.mark.parametrize("mode", ["auto", "packed", "compact"])
@pytest.mark.parametrize("fast", [True, False])
def test_hisparse_plan_options_stay_out_of_store_config(mode, fast):
    pair = children()
    extra = pair[0]["kv_connector_extra_config"]
    extra.update(hisparse_plan_export=mode, hisparse_device_fast_path=fast)
    transfer = KVTransferConfig(**connector("MultiConnector", connectors=pair))
    resolved = source_options(transfer)
    assert resolved is not None
    assert resolved["hisparse_plan_export"] == mode
    assert resolved["hisparse_device_fast_path"] is fast
    assert resolved["hisparse_source_store"] == {"namespace": "private"}


@pytest.mark.parametrize(
    "invalid",
    [
        "standalone",
        "joint",
        "nested",
        "misplaced",
        "third",
        "range",
        "role",
        "auto",
        "no_apc",
        "lazy",
        "override",
        "no_store",
        "plan",
        "device",
        "parent",
        "custom",
        "child_module",
    ],
)
def test_hisparse_external_indexer_rejects_unsafe_combinations(invalid):
    source, indexer = children()
    pair = [source, indexer]
    options = connector("MultiConnector", connectors=pair)
    extra = source["kv_connector_extra_config"]
    if invalid == "standalone":
        options = source
    elif invalid == "joint":
        extra.pop("hisparse_indexer_mode")
    elif invalid == "nested":
        options = connector("MultiConnector", connectors=[options])
    elif invalid == "misplaced":
        indexer["kv_connector_extra_config"]["hisparse_source_store"] = {}
    elif invalid == "third":
        pair.append(connector("ExampleConnector"))
    elif invalid == "range":
        options["kv_connector_extra_config"]["load_policy"] = "range_aware"
    elif invalid == "role":
        indexer["kv_role"] = "kv_producer"
    elif invalid == "no_store":
        extra.pop("hisparse_source_store")
    elif invalid == "plan":
        extra["hisparse_plan_export"] = "padded"
    elif invalid == "device":
        extra["hisparse_device_fast_path"] = "false"
    elif invalid == "parent":
        options["kv_connector_extra_config"]["hisparse_device_fast_path"] = True
    elif invalid == "custom":
        options["kv_connector_module_path"] = "custom"
    elif invalid == "child_module":
        source["kv_connector_module_path"] = "custom"
    with pytest.raises(ValueError, match="HiSparse"):
        VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            attention_config=AttentionConfig(
                hisparse_config=HiSparseConfig(
                    eager_host_mirror=invalid != "lazy",
                    auto_total_host_mem_gib=1 if invalid == "auto" else None,
                )
            ),
            cache_config=CacheConfig(
                enable_prefix_caching=invalid != "no_apc",
                kv_offloading_size=1 if invalid == "override" else None,
            ),
            kv_transfer_config=KVTransferConfig(**options),
        )
