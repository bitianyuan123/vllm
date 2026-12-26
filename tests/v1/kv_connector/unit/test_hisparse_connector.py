# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import json
import os
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import (
    worker as worker_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
    HiSparseConnectorMetadata,
    HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.hisparse import runtime as runtime_module
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    update_hisparse_residency,
)
from vllm.v1.hisparse.types import (
    HiSparsePageTransfer,
    HiSparseResidencyUpdate,
    HiSparseRowMirror,
    HiSparseTransferCommand,
)
from vllm.v1.metrics.stats import KVCacheEvictionEvent
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector


@pytest.mark.parametrize(
    ("cache_prefixes", "external_source"),
    [(True, True), (True, False), (False, True)],
)
def test_hisparse_lazy_mirror_with_external_prefixes(
    monkeypatch, cache_prefixes, external_source
):
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        DeviceConfig,
        HiSparseConfig,
        KVTransferConfig,
        VllmConfig,
    )
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "support_hybrid_kv_cache", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    extra = {"hisparse_source_store": {}} if external_source else {}
    options = dict(
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(eager_host_mirror=False)
        ),
        cache_config=CacheConfig(enable_prefix_caching=cache_prefixes),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 1, **extra},
        ),
    )
    if cache_prefixes and external_source:
        with pytest.raises(ValueError, match="eager_host_mirror=True"):
            VllmConfig(**options)
    else:
        config = VllmConfig(**options)
        assert not config.attention_config.hisparse_config.eager_host_mirror


def test_external_prefix_rejects_lazy_mirror_on_startup(tmp_path):
    from transformers import DeepseekV3Config

    from vllm import LLM

    model = DeepseekV3Config(
        num_hidden_layers=2, hidden_size=256, num_attention_heads=8
    )
    model.architectures = ["DeepseekV3ForCausalLM"]
    model.index_topk = 128
    model.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="eager_host_mirror=True"):
        LLM(
            str(tmp_path),
            skip_tokenizer_init=True,
            load_format="dummy",
            max_model_len=320,
            dtype="bfloat16",
            enforce_eager=True,
            enable_prefix_caching=True,
            attention_config={"hisparse_config": {"eager_host_mirror": False}},
            kv_transfer_config={
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "host_pool_gib": 1,
                    "hisparse_source_store": {},
                },
            },
        )


def test_scheduler_resolves_pages_without_loading_worker_rh2d_provider(
    tmp_path, monkeypatch
):
    from transformers import DeepseekV3Config

    from tests.v1.core.test_prefix_caching import make_hisparse_kv_cache_config
    from tests.v1.kv_connector.unit.utils import create_vllm_config
    from vllm.platforms import current_platform
    from vllm.v1.hisparse.external_source import source_store_config

    testing = pytest.importorskip("hisparse_onload.testing")
    client = testing.NativeKVFixture()
    monkeypatch.setattr(client, "init", lambda: None, raising=False)
    monkeypatch.setitem(sys.modules, "yr.datasystem.hisparse", testing.load_test_sdk())
    monkeypatch.setitem(
        sys.modules,
        "yr.datasystem.kv_client",
        SimpleNamespace(KVClient=lambda **kwargs: client),
    )
    monkeypatch.setattr(current_platform, "support_hybrid_kv_cache", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    model = DeepseekV3Config(
        num_hidden_layers=2, hidden_size=256, num_attention_heads=8
    )
    model.architectures = ["DeepseekV3ForCausalLM"]
    model.index_topk = 128
    model.save_pretrained(tmp_path)
    source = {
        "local": {"host": "reader.test", "port": 1001},
        "namespace": "scheduler",
        "window_bytes": 256,
        "rh2d_mode": "required",
        "rh2d_provider": "not-installed",
    }
    config = create_vllm_config(
        model=str(tmp_path),
        kv_connector="HiSparseConnector",
        max_model_len=128,
        kv_connector_extra_config={"host_pool_gib": 1, "hisparse_source_store": source},
    )
    config.model_config.enforce_eager = True
    connector = HiSparseConnector(
        config, KVConnectorRole.SCHEDULER, make_hisparse_kv_cache_config(4, 8)
    )
    scheduler = connector.connector_scheduler.external
    ref = scheduler.store.put("kv", b"page")
    scheduler.store.publish_manifest(
        "prefix", dict.fromkeys(scheduler.layout.shards, ref), op_id="publish"
    )
    assert scheduler.matched_pages(["prefix", "missing"]) == 1
    assert scheduler.store.rh2d_mode == "staged"
    settings = source_store_config(config)
    assert settings is not None
    assert settings["rh2d_mode"] == "required"


def test_last_single_token_prefill_chunk_schedules_only_a_complete_prefix():
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.hisparse.external_prefix import PrefixLayout, PrefixScheduler

    rows = HISPARSE_BLOCK_SIZE
    init_none_hash(sha256)
    request = make_request("prompt", list(range(rows)), rows, sha256)
    manager = make_hisparse_kv_cache_manager(16, host_num_blocks=8)
    layout = PrefixLayout((0, rows, ("source",)), (1, rows, ("indexer",)), "test")
    scheduler = PrefixScheduler(MagicMock(), layout)
    scheduler.manager = manager
    requests = {request.request_id: request}
    assert manager.allocate_slots(request, num_new_tokens=rows - 1) is not None
    assert scheduler.commands(requests, [("prompt", 0, rows - 1)]) == ({}, ())
    request.num_computed_tokens = rows - 1
    assert manager.allocate_slots(request, num_new_tokens=1) is not None
    _, (save,) = scheduler.commands(requests, [("prompt", rows - 1, 1)])
    source, index, *_ = manager.get_block_ids("prompt")
    assert save.source_blocks == tuple(source)
    assert save.index_blocks == tuple(index)
    assert (save.key,) == layout.keys(request.prompt_token_ids, request.cache_salt)


@pytest.mark.parametrize("nested", [False, True])
def test_cache_manager_binding_preserves_hisparse_and_legacy_pool_hooks(
    nested, monkeypatch: pytest.MonkeyPatch
):
    """Composite binding must reach HiSparse and existing pool-only connectors."""
    hisparse = object.__new__(HiSparseConnector)
    hisparse._role = KVConnectorRole.SCHEDULER
    hisparse._vllm_config = SimpleNamespace(num_reprefillable_tokens=0)
    hisparse.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
    legacy = object.__new__(ExampleConnector)
    monkeypatch.setattr(legacy, "bind_gpu_block_pool", MagicMock())
    connector = object.__new__(MultiConnector)
    connector._connectors = [hisparse, legacy]
    if nested:
        parent = object.__new__(MultiConnector)
        parent._connectors = [connector]
        connector = parent
    from tests.v1.core.test_prefix_caching import make_hisparse_kv_cache_manager

    manager = make_hisparse_kv_cache_manager(16, 16)

    connector.bind_kv_cache_manager(manager)

    assert hisparse.connector_scheduler.coordinator is get_hisparse_coordinator(manager)
    assert isinstance(legacy.bind_gpu_block_pool, MagicMock)
    legacy.bind_gpu_block_pool.assert_called_once_with(manager.block_pool)


@pytest.mark.parametrize(("use_mla", "layout"), [(True, "BLHNC"), (False, "BLNHC")])
def test_hisparse_requires_block_outermost_device_layout(use_mla, layout):
    config = MagicMock()
    config.model_config.use_mla = use_mla
    assert HiSparseConnector.get_required_kvcache_layout(config) == layout


@pytest.mark.parametrize(("use_mla", "layout"), [(True, "BLHNC"), (False, "BLNHC")])
def test_offloading_matches_hisparse_layout(use_mla, layout):
    """OffloadingConnector must request the same layout as HiSparseConnector,
    or a MultiConnector combining both fails with a layout mismatch."""
    config = MagicMock()
    config.model_config.use_mla = use_mla
    config.attention_config.hisparse_config = object()
    assert OffloadingConnector.get_required_kvcache_layout(config) == layout
    assert HiSparseConnector.get_required_kvcache_layout(config) == layout


def test_scheduler_stats_report_host_pool_usage():
    """The scheduler-side stats sample the coordinator's host pool level."""
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)

    manager = make_hisparse_kv_cache_manager(32, host_num_blocks=8)
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(get_hisparse_coordinator(manager))
    coordinator = scheduler.coordinator
    assert coordinator is not None
    assert coordinator.host_manager is not None

    stats = scheduler.get_kv_connector_stats()
    assert stats is not None
    assert stats.data["host_cache_usage_perc"] == [0.0]
    assert stats.data["pending_page_transfers"] == [0]

    request = make_request(
        "request", list(range(4 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert manager.allocate_slots(request, num_new_tokens=64) is not None
    host_blocks = coordinator.host_manager.req_to_blocks[request.request_id]
    num_used = sum(not block.is_null for block in host_blocks)

    # The pool reserves the null block, so 8 configured blocks yield 7 usable.
    expected = pytest.approx(num_used / 7)
    assert 0 < num_used <= 7
    for _ in range(2):
        stats = scheduler.get_kv_connector_stats()
        assert stats is not None
        assert stats.data["host_cache_usage_perc"] == [expected]


def test_hisparse_host_residency_reported_as_hisparse_metrics():
    """Host blocks sample into HiSparse's own residency metrics."""
    from tests.v1.core.test_prefix_caching import (
        make_hisparse_kv_cache_config,
        make_kv_cache_manager,
    )
    from tests.v1.core.utils import create_requests

    collector = KVCacheMetricsCollector(sample_rate=1.0)
    manager = make_kv_cache_manager(
        make_hisparse_kv_cache_config(2, 2),
        max_model_len=128,
        enable_caching=True,
        hash_block_size=16,
        metrics_collector=collector,
    )
    coordinator = get_hisparse_coordinator(manager)
    assert coordinator.host_manager is not None
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(coordinator)
    device = manager.block_pool
    host = coordinator.host_manager.block_pool
    request = create_requests(1, num_tokens=16)[0]
    for pool, birth in ((device, 1), (host, 2)):
        with patch("time.monotonic_ns", return_value=birth * 10**9):
            block = pool.get_new_blocks(1)[0]
            assert block.block_id == 1
            pool.cache_full_blocks(request, [block], 0, 1, 16, 0)
    with patch("time.monotonic_ns", return_value=4_000_000_000):
        host.free_blocks([host.blocks[1]])
        host.evict_blocks({1})
    with patch("time.monotonic_ns", return_value=6_000_000_000):
        device.evict_blocks({1})

    assert collector.drain_events() == [KVCacheEvictionEvent(5.0, 5.0, ())]
    stats = scheduler.get_kv_connector_stats()
    assert stats is not None
    assert stats.data["host_block_lifetime_seconds"] == [2.0]
    assert stats.data["host_block_idle_before_evict_seconds"] == [2.0]


def test_no_forward_enqueues_deferred_hisparse_transfers(
    monkeypatch: pytest.MonkeyPatch,
):
    """A zero-token step must still enqueue deferred post-forward transfers."""
    connector = object.__new__(ActiveKVConnector)
    connector._disabled = False
    connector._polls = False
    monkeypatch.setattr(connector, "pre_forward", MagicMock())
    monkeypatch.setattr(connector, "finish_forward", MagicMock())
    monkeypatch.setattr(connector, "post_forward", MagicMock(return_value=None))

    scheduler_output = SimpleNamespace(finished_req_ids=set())
    connector.no_forward(scheduler_output)

    assert isinstance(connector.pre_forward, MagicMock)
    assert isinstance(connector.finish_forward, MagicMock)
    connector.pre_forward.assert_called_once_with(scheduler_output)
    connector.finish_forward.assert_called_once_with()


@pytest.mark.parametrize("microbatched", [False, True])
def test_full_graph_step_prepares_host_mirror_outside_model(
    monkeypatch: pytest.MonkeyPatch, microbatched: bool
):
    """Graph replay must restore host-mirror state cleared at step start.

    A DBO step has no step-wide metadata and must give the same whole-step view.
    """
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=True,
        begin_forward=MagicMock(),
    )
    handle = HiSparseCacheHandle(runtime)
    handle.mirror_slot_mapping = torch.tensor([4, 5])
    worker = object.__new__(HiSparseConnectorWorker)
    worker.cache_handles = [handle]
    worker._group_leaders = (("layer", handle),)
    worker._per_layer_mirrored = set()
    worker._submitted_mirror_layers = set()
    worker._draft_layers = ()
    worker.is_host_writer = True
    worker._block_row_offsets = torch.arange(1)
    monkeypatch.setattr(worker, "_enqueue_row_dma", MagicMock())
    monkeypatch.setattr(worker, "_invalidate_written_slots", MagicMock(), raising=False)
    monkeypatch.setattr(
        worker,
        "start_step",
        MagicMock(
            side_effect=lambda *_args, **_kwargs: worker._clear_forward_mirror_state()
        ),
    )

    connector = object.__new__(HiSparseConnector)
    connector.connector_worker = worker
    monkeypatch.setattr(
        connector,
        "_get_connector_metadata",
        MagicMock(return_value=HiSparseConnectorMetadata(None, (), (), {}, True, {})),
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=2,
        num_reqs=2,
        max_query_len=1,
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32),
    )

    connector.start_load_kv(
        SimpleNamespace(),
        request_state_indices=None,
        request_ids=["a", "b"],
        num_tokens=2,
        attn_metadata=None if microbatched else {"layer": attn_metadata},
    )

    worker._enqueue_host_mirror()

    assert handle.forward.decode_batch
    assert isinstance(worker._enqueue_row_dma, MagicMock)
    worker._enqueue_row_dma.assert_called_once_with((0,), ready_event=None)
    assert isinstance(worker._invalidate_written_slots, MagicMock)
    worker._invalidate_written_slots.assert_called_once()
    assert worker._invalidate_written_slots.call_args.args[0] == [runtime]
    req_id_per_token = worker._invalidate_written_slots.call_args.args[2]
    assert req_id_per_token.dtype == torch.int32
    assert req_id_per_token.tolist() == [0, 1]


def test_microbatches_keep_their_own_forward_state(monkeypatch: pytest.MonkeyPatch):
    """DBO interleaves microbatches layer by layer over one cache handle."""
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=False,
        begin_forward=MagicMock(),
        max_num_reqs=4,
        max_swap_rows=4,
    )
    handle = HiSparseCacheHandle(runtime)
    handle.view = SimpleNamespace(cache=None)
    handle.slot_mapping = torch.arange(10, 14)
    monkeypatch.setattr(
        ubatching,
        "_CURRENT_CONTEXTS",
        [
            SimpleNamespace(id=0, token_offset=0, request_offset=0),
            SimpleNamespace(id=1, token_offset=3, request_offset=3),
        ],
    )

    def run_as(ubatch_id: int) -> None:
        monkeypatch.setitem(
            ubatching._THREAD_ID_TO_CONTEXT, threading.get_ident(), ubatch_id
        )

    for ubatch_id, num_tokens in ((0, 3), (1, 1)):
        run_as(ubatch_id)
        handle.prepare_group_for_batch(
            SimpleNamespace(
                num_actual_tokens=num_tokens,
                num_decode_tokens=num_tokens,
                num_reqs=num_tokens,
                max_query_len=1,
                req_id_per_token=torch.arange(num_tokens),
            )
        )

    # Each microbatch writes its own rows of the parent batch's slot mapping.
    run_as(0)
    assert handle.write_target(4, 4)[1].tolist() == [10, 11, 12]
    run_as(1)
    assert handle.write_target(4, 4)[1].tolist() == [13]
    # The step thread keeps the whole step's state.
    monkeypatch.delitem(ubatching._THREAD_ID_TO_CONTEXT, threading.get_ident())
    assert handle.forward.num_actual_tokens == 0
    # Clearing from the step thread drops every microbatch's state.
    handle.clear_forward_state()
    run_as(1)
    assert handle.forward.num_actual_tokens == 0


class _FakeEvent:
    log: list[tuple[str, object]] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def record(self, stream=None) -> None:
        self.log.append(("event", self))

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


@pytest.mark.xfail(
    strict=True,
    reason="The worker stub lacks max_swap_rows, and ROCm rejects the real "
    "HiSparse backend (#64240); no fix for the stub yet",
)
@pytest.mark.parametrize("cg_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_draft_layer_rows_mirrored_after_drafter(monkeypatch, cg_mode):
    """Draft-layer host rows must hold the drafter's writes before page release.

    The drafter writes its layers' rows after the target forward. Mirroring
    them at the end of the target forward (the only mirror a FULL graph gets)
    leaves pre-draft rows on the host, and the page is still reported host-synced.
    """
    block_size, width = 4, 8
    device_block, host_block, transfer_id = 2, 1, 7
    log: list[tuple[str, object]] = []
    _FakeEvent.log = log

    def swap_blocks_batch(src, dst, sizes):
        for src_ptr, dst_ptr, size in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(dst_ptr, src_ptr, size)
            log.append(("dma", dst_ptr))

    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch, "Stream", lambda *args, **kwargs: MagicMock())
    compute_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)
    monkeypatch.setattr(
        runtime_module,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=cg_mode),
    )

    slots = torch.arange(block_size) + device_block * block_size
    request_state_indices = torch.full((1,), -1, dtype=torch.int32)
    handles = []
    for draft_layer in (False, True):
        runtime = SimpleNamespace(
            is_group_leader=True,
            eager_host_mirror=True,
            device_group_index=0,
            host_cache=torch.zeros(4 * block_size, width),
            request_state_indices=request_state_indices,
            begin_forward=MagicMock(),
        )
        handle = HiSparseCacheHandle(runtime)
        handle.view = SimpleNamespace(
            block_size=block_size, cache=torch.zeros(4, block_size, width)
        )
        handle.slot_mapping = slots
        handle.mirror_slot_mapping = slots
        handle.draft_layer = draft_layer
        handles.append(handle)
    target, draft = handles
    # Rows the draft layer held before this step's drafter ran.
    assert draft.view is not None
    draft.view.cache[device_block] = -1.0

    worker = HiSparseConnectorWorker(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
            num_lookahead_tokens=3,
        ),
        MagicMock(),
    )
    monkeypatch.setattr(worker.backend, "swap_blocks_batch", swap_blocks_batch)
    worker.initialize(
        handles,
        ["target", "draft"],
        max_num_reqs=1,
        host_num_blocks=4,
        device=torch.device("cpu"),
        pinned_host_pools=[],
    )
    worker._invalidate_written_slots = MagicMock()
    connector = object.__new__(HiSparseConnector)
    connector.connector_worker = worker
    monkeypatch.setattr(
        connector,
        "_get_connector_metadata",
        MagicMock(
            return_value=HiSparseConnectorMetadata(
                HiSparseTransferCommand(
                    [
                        HiSparsePageTransfer(
                            transfer_id=transfer_id,
                            host_block_id=host_block,
                            device_block_ids=(device_block,),
                        )
                    ]
                ),
                (),
                (),
                {
                    "req": (
                        HiSparseRowMirror(
                            source_starts=(device_block * block_size,),
                            destination_start=host_block * block_size,
                            num_rows=block_size,
                        ),
                    )
                },
                True,
                {},
            )
        ),
    )
    # A verification step: four query tokens of one request fill the page.
    attn_metadata = SimpleNamespace(
        num_actual_tokens=block_size,
        num_decode_tokens=0,
        num_reqs=1,
        max_query_len=block_size,
        req_id_per_token=torch.zeros(block_size, dtype=torch.int32),
    )

    connector.start_load_kv(
        SimpleNamespace(),
        request_state_indices=None,
        request_ids=["req"],
        num_tokens=block_size,
        attn_metadata={"target": attn_metadata, "draft": attn_metadata},
    )
    assert target.view is not None
    target.view.cache[device_block] = 1.0
    if cg_mode != CUDAGraphMode.FULL:
        target.finish_kv_update()
    connector.finish_forward()
    enqueued_before_draft = list(worker._enqueued_transfer_ids)

    # The drafter writes the draft layer's rows for the same positions.
    if cg_mode != CUDAGraphMode.FULL:
        draft.prepare_group_for_batch(attn_metadata)
    draft.view.cache[device_block] = 2.0
    if cg_mode != CUDAGraphMode.FULL:
        draft.finish_kv_update()
    # The next step's start mirrors the drafter's rows, then hands the page over.
    compute_stream.wait_event.reset_mock()
    assert isinstance(connector._get_connector_metadata, MagicMock)
    connector._get_connector_metadata.return_value = HiSparseConnectorMetadata(
        None, (), (), {}, True, {}
    )
    connector.start_load_kv(
        SimpleNamespace(),
        request_state_indices=None,
        request_ids=[],
        num_tokens=0,
        attn_metadata={},
    )
    ((completion_event, _),) = worker._pending_transfer_events
    worker_meta = connector.build_connector_worker_meta()

    host_rows = slice(host_block * block_size, (host_block + 1) * block_size)
    torch.testing.assert_close(target.runtime.host_cache[host_rows], torch.ones(4, 8))
    torch.testing.assert_close(
        draft.runtime.host_cache[host_rows], torch.full((4, 8), 2.0)
    )
    draft_host = draft.runtime.host_cache
    draft_host_range = range(
        draft_host.data_ptr(),
        draft_host.data_ptr() + draft_host.numel() * draft_host.element_size(),
    )
    draft_copies = [
        index
        for index, (kind, ptr) in enumerate(log)
        if kind == "dma" and ptr in draft_host_range
    ]
    # One draft-layer copy, and the page is not handed back before it.
    assert len(draft_copies) == 1
    assert enqueued_before_draft == []
    assert log.index(("event", completion_event)) > draft_copies[0]
    # The next forward waits for the draft copy: the scheduler may already
    # have handed the blocks it reads and writes to another request.
    draft_copy_event = next(
        entry[1] for entry in log[draft_copies[0] :] if entry[0] == "event"
    )
    assert compute_stream.wait_event.call_args_list[0].args == (draft_copy_event,)
    assert isinstance(worker_meta, HiSparseConnectorWorkerMetadata)
    assert worker_meta.enqueued_transfer_counts == {transfer_id: 1}
    assert worker_meta.completed_transfer_counts == {transfer_id: 1}


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(
    ("num_tokens", "selected"), [(0, False), (4, False), (4, True)]
)
def test_zero_token_step_holds_tp_ranks_after_host_write_wait(
    monkeypatch, shared, num_tokens, selected
):
    """Steps without tokens hold every TP rank after its shared event wait."""
    calls: list[tuple[str, object]] = []
    compute_stream = MagicMock()
    compute_stream.wait_event.side_effect = lambda event: calls.append(("wait", event))
    tp_group = MagicMock()
    tp_group.barrier.side_effect = lambda: calls.append(("barrier", None))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)
    monkeypatch.setattr(worker_module, "get_tp_group", lambda: tp_group)

    worker = object.__new__(HiSparseConnectorWorker)
    worker.shared_host_region = MagicMock() if shared else None
    worker.host_write_events = (MagicMock(), MagicMock())
    worker.host_write_event = worker.host_write_events[1]
    worker._next_host_write_event = 0
    worker._slot_mapping_staging = None
    worker.cache_handles = []
    worker._pending_invalid_block_ids = []
    stage_mapping = MagicMock()
    monkeypatch.setattr(worker, "_stage_row_mirror_mapping", stage_mapping)
    for name in (
        "_finish_previous_step",
        "_release_completed_dma_descriptors",
        "_set_row_mirrors",
        "_clear_forward_mirror_state",
        "_copy_host_blocks",
        "_restore_pages",
        "_submit_transfers",
    ):
        setattr(worker, name, MagicMock())

    candidates = {"request": (HiSparseRowMirror((16,), 32, 4),)}
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (), candidates, True, {}),
        None,
        ["request"] if selected else [],
        num_tokens=num_tokens,
    )
    if selected:
        stage_mapping.assert_called_once_with(num_tokens)
    else:
        stage_mapping.assert_not_called()

    expected = [("wait", worker.host_write_events[1])]
    if shared and not num_tokens:
        expected.append(("barrier", None))
    assert calls == expected


def test_scheduled_prefix_hit_publishes_revived_copies():
    """Copies revived after scheduling reach the worker as a residency update,
    leaving the block-table row the scheduler output carries untouched."""
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        _allocate_scheduled,
        _publish_hisparse_pages,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, original, num_new_tokens=len(tokens))
    _publish_hisparse_pages(manager)
    copy_ids = [block.block_id for block in manager.get_blocks("original").blocks[2]]
    manager.free(original)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(resumed)
    num_new_tokens = len(tokens) - num_computed
    assert manager.allocate_slots(
        resumed,
        num_new_tokens=num_new_tokens,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=computed,
    )
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(get_hisparse_coordinator(manager))
    scheduler.requests[resumed.request_id] = resumed
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=resumed.request_id,
                num_computed_tokens=num_computed,
                block_ids=manager.get_block_ids(resumed.request_id),
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], num_computed_tokens=[], new_block_ids=[]
        ),
        num_scheduled_tokens={resumed.request_id: num_new_tokens},
    )

    core_row = list(scheduler_output.scheduled_new_reqs[0].block_ids[2])

    metadata = scheduler.build_connector_meta(scheduler_output)

    update = metadata.residency_updates[resumed.request_id]
    assert update.pages == [0, 1, 2, 3]
    assert update.block_ids[0][:3] == copy_ids[:3]
    assert manager.get_block_ids(resumed.request_id)[2] == core_row
    assert core_row[:3] == [0, 0, 0]


def test_residency_updates_persist_by_state_row():
    """Updates name requests by batch row but are stored by state row.

    An update for a lost page and an appended page must leave the other pages
    and the other request's row intact across steps that reorder the batch.
    """
    table = torch.zeros((2, 4, 4), dtype=torch.int32)
    update_hisparse_residency(
        table,
        {
            "a": HiSparseResidencyUpdate([0, 1, 2], ([1, 2, 3], [11, 12, 13])),
            "b": HiSparseResidencyUpdate([0, 1], ([4, 5], [14, 15])),
        },
        ["a", "b"],
        torch.tensor([2, 0], dtype=torch.int32),
    )
    update_hisparse_residency(
        table,
        {"a": HiSparseResidencyUpdate([1, 3], ([0, 6], [0, 16]))},
        ["b", "a"],
        torch.tensor([0, 2], dtype=torch.int32),
    )

    assert table[0, [0, 2]].tolist() == [[4, 5, 0, 0], [1, 0, 3, 6]]
    assert table[1, [0, 2]].tolist() == [[14, 15, 0, 0], [11, 0, 13, 16]]


def test_datasystem_matches_only_extra_complete_prompt_blocks():
    fixture = pytest.importorskip("onload_tests.fixture")
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.hisparse.external_prefix import PrefixLayout, PrefixScheduler
    from vllm.v1.request import Request

    layout = PrefixLayout((0, 4, ("kv",)), (1, 8, ("index",)), "test")
    store = fixture.fixture_store(4096)
    scheduler = PrefixScheduler(store, layout)
    request = Request("consumer", list(range(25)), SamplingParams(max_tokens=1), None)
    keys = layout.keys(request.prompt_token_ids, request.cache_salt)
    for i, key in enumerate(keys):
        ref = store.put(f"data/{i}", bytes([i]))
        shards = {name: ref for name in layout.shards}
        if i == 2:
            del shards["index/index/0"]
        store.publish_manifest(key, shards, op_id=f"page/{i}")

    assert scheduler.match(request, 8) == (8, True)
    blocks = KVCacheBlocks(
        (
            [KVCacheBlock(i) for i in (3, 4, 1, 2)],
            [KVCacheBlock(i) for i in (7, 8)],
        )
    )
    scheduler.allocate(request, blocks, 8)
    imports, writes = scheduler.commands({request.request_id: request}, ())
    history, page = imports[request.request_id]
    assert history.verify_only and history.position == 0
    assert history.key == keys[0]
    assert not page.verify_only
    assert page.key == keys[1]
    assert page.source_blocks == (1, 2)
    assert page.index_blocks == (8,)
    assert not writes
    assert scheduler.match(request, 16) == (0, False)

    other_tenant = Request(
        "other", list(range(25)), SamplingParams(max_tokens=1), None, cache_salt="other"
    )
    assert scheduler.match(other_tenant, 0) == (0, False)
    all_prompt = Request("short", list(range(16)), SamplingParams(max_tokens=1), None)
    assert scheduler.match(all_prompt, 0) == (8, True)


def test_external_source_release_distinguishes_physical_pools():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool

    device = BlockPool(8, False, 4)
    host = SharedEventQueueBlockPool(8, False, 4, event_owner=device)
    host.released_sources = set()
    (local,) = host.get_new_blocks(1)
    (foreign,) = device.get_new_blocks(1)
    assert local.block_id == foreign.block_id
    host.released_sources.clear()
    host.free_blocks([foreign])
    assert not host.released_sources
    assert local.ref_cnt == 1
    host.free_blocks([local])
    assert host.released_sources == {local.block_id}


def test_datasystem_multipage_scheduler_to_first_sparse_read(record_property):
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.hisparse.external_prefix import (
        PrefixLayout,
        PrefixScheduler,
        PrefixWorker,
    )
    from vllm.v1.hisparse.external_source import SourceLayer
    from vllm.v1.outputs import KVConnectorOutput

    config_path = os.getenv("HISPARSE_DS_CONFIG")
    owner = os.getenv("HISPARSE_EXPECTED_OWNER_ID")
    consumer = os.getenv("HISPARSE_EXPECTED_CONSUMER_ID")
    if owner or consumer:
        assert config_path, "placement verification requires HISPARSE_DS_CONFIG"
    device = torch.device(os.getenv("HISPARSE_TEST_DEVICE", "cpu"))
    if config_path or device.type == "cuda":
        from hisparse_onload import PageTransfer, open_store
    else:
        PageTransfer = pytest.importorskip("hisparse_onload").PageTransfer
    test_id = uuid4().hex
    if config_path:
        settings = json.loads(Path(config_path).read_text())
        store = open_store(settings)
    else:
        from hisparse_onload.testing import fixture_store

        store = fixture_store(64 << 10, namespace=test_id)
    rows = HISPARSE_BLOCK_SIZE
    width = 16
    num_blocks = 32
    layout = PrefixLayout((0, rows, ("source",)), (1, rows, ("indexer",)), "model")
    init_none_hash(sha256)
    tokens = list(range(5 * rows + 1))
    request = make_request("consumer", tokens, rows, sha256, cache_salt=test_id)
    keys = layout.keys(tokens, request.cache_salt)
    kv = (
        (torch.arange(rows * width)[None, :] + torch.arange(5)[:, None] * 37)
        .to(torch.uint8)
        .view(5, rows, width)
    )
    indices = (torch.arange(5 * rows) % 251).to(torch.uint8).view(5, rows)
    indices[1, 3] = 254
    indices[0, 1] = 253
    transfer = PageTransfer(store, profile=True)
    source = SourceLayer(transfer, rows, width, num_blocks)
    index_cache = torch.full((num_blocks, rows), 255, dtype=torch.uint8, device=device)
    worker = PrefixWorker(
        layout, transfer, {"source": source}, {"indexer": index_cache}, num_blocks
    )

    with ExitStack() as cleanup:
        op_ids = []
        cleanup.callback(store.purge_offline, op_ids)
        cleanup.callback(source.close)
        refs = []
        for page, key in enumerate(keys):
            payloads = {"source/source/0": kv[page]}
            if page != 3:
                payloads["index/indexer/0"] = indices[page]
            shards = {}
            for role, tensor in payloads.items():
                op_ids.append(f"{test_id}/{page}/{role}")
                shards[role] = store.put(op_ids[-1], tensor.numpy().tobytes())
            refs.extend(shards.values())
            op_ids.append(f"{test_id}/{page}/manifest")
            store.publish_manifest(key, shards, op_id=op_ids[-1])

        if config_path:
            assert owner and consumer and owner != consumer, (
                "set HISPARSE_EXPECTED_OWNER_ID and HISPARSE_EXPECTED_CONSUMER_ID "
                "to the distinct workers' directory IDs"
            )
            for ref, (size, locations) in zip(refs, store.locations(refs), strict=True):
                assert size == ref.size and owner in locations
                assert consumer not in locations

        manager = make_hisparse_kv_cache_manager(
            num_blocks, num_blocks, enable_caching=True
        )
        connector = object.__new__(HiSparseConnector)
        connector._vllm_config = SimpleNamespace(num_reprefillable_tokens=0)
        connector.connector_scheduler = HiSparseConnectorScheduler(
            async_speculative=False
        )
        connector.connector_scheduler.external = PrefixScheduler(store, layout)
        connector.bind_kv_cache_manager(manager)
        matched, async_load = connector.get_num_new_matched_tokens(request, 0)
        assert matched is not None
        assert matched == 3 * rows and async_load
        assert connector.get_loaded_kv_cache_group_ids(request) == (0, 1)
        assert (
            manager.allocate_slots(
                request,
                num_new_tokens=0,
                num_external_computed_tokens=matched,
                delay_cache_blocks=True,
            )
            is not None
        )
        allocated = manager.get_blocks(request.request_id)
        connector.update_state_after_alloc(request, allocated, matched)
        metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
        assert isinstance(metadata, HiSparseConnectorMetadata)
        assert metadata.prefix_loads is not None
        imports = metadata.prefix_loads[request.request_id]
        assert [page.key for page in imports] == list(keys[:3])
        sources, indexers, *_ = allocated.get_block_ids()
        assert [page.source_blocks for page in imports] == [(b,) for b in sources]
        assert [page.index_blocks for page in imports] == [(b,) for b in indexers]
        worker.load(metadata.prefix_loads)
        finished, failed = worker.drain()
        assert (finished, failed) == ({request.request_id}, set())
        expected_index = torch.full_like(index_cache, 255)
        expected_index[indexers] = indices[:3].to(device)
        torch.testing.assert_close(index_cache, expected_index)
        assert set(source.pages) == set(sources)
        assert transfer.stats()["read_pages"] == 3

        coordinator = get_hisparse_coordinator(manager)
        pool = coordinator.gpu_pool
        busy = pool.get_new_blocks(
            pool.get_num_free_blocks() - coordinator.read_from_host_watermark
        )
        cleanup.callback(pool.free_blocks, busy)
        connector.update_connector_output(
            KVConnectorOutput(finished_recving=finished, failed_recving=failed)
        )
        restores = coordinator.build_transfer_command().page_transfers
        assert [t.host_block_id for t in restores if t.is_restore] == [sources[-1]]
        assert not coordinator.all_context_pages_on_device(
            [(request.request_id, matched - 1, 1)]
        )
        scores = index_cache[indexers].flatten().int()
        logical = scores.topk(2).indices.to(torch.int32).view(1, 2)
        first_rows = _read_first_sparse_rows(source, sources, logical)
        torch.testing.assert_close(first_rows.cpu(), torch.stack((kv[1, 3], kv[0, 1])))
        assert transfer.stats()["read_pages"] == 5
        assert transfer.stats()["read_selected_bytes"] == 3 * rows + 2 * width
        if os.getenv("HISPARSE_TEST_REQUIRE_MAPPED") == "1":
            assert transfer.stats().get("read_mapped_pages") == 5
        assert store.window_used == 0
        record_property("backend", "datasystem" if config_path else "fixture")
        record_property("device", str(device))
        record_property("read_counters", json.dumps(transfer.stats(), sort_keys=True))


def _read_first_sparse_rows(source, blocks, logical):
    rows = source.page_rows
    width = source.page_bytes // rows
    device = logical.device

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    if device.type == "cuda":
        import vllm._C  # noqa: F401

        from vllm.v1.hisparse.runtime import HiSparseRuntime, ResolvedHiSparseConfig

        runtime = HiSparseRuntime(
            ResolvedHiSparseConfig(top_k=2, device_buffer_size=rows, max_union_rows=2),
            max_num_reqs=1,
            row_width=width,
            kv_dtype=torch.uint8,
            device=device,
            max_swap_rows=1,
        )
        data = torch.zeros(2 * rows * width, dtype=torch.int8, device=device)
        runtime.bind_hot_cache(
            data,
            byte_offset=0,
            block_stride=rows * width,
            num_blocks=2,
            block_size=rows,
            block_table=ids([[1]]),
        )
        runtime.external_source = source
        runtime.bind_host_cache(
            torch.empty(
                (source.num_pages, rows, width), dtype=torch.uint8, device="meta"
            )
        )
        runtime.request_state_indices = ids([0])
        handle = HiSparseCacheHandle(runtime)
        handle.all_context_pages_on_device = False
        runtime.begin_forward()
        slots, counts = handle.resolve_residency(
            ids([0]),
            ids([blocks]),
            logical,
            block_size=rows,
            num_valid_rows=ids([1]),
            return_valid_counts=True,
        )
        torch.testing.assert_close(counts, ids([2]))
        return data.view(torch.uint8).view(-1, width)[slots[0].long()]
    hot = torch.zeros((1, rows, width), dtype=torch.uint8, device=device)
    source.gather_compact(
        hot,
        ids(blocks)[logical // rows] * rows + logical % rows,
        ids([[2, 0]]),
        ids([2]),
    )
    return hot[0, [2, 0]]


def test_pd_extent_transfer_pins_and_local_prefix_limit(monkeypatch):
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        _allocate_scheduled,
        _publish_hisparse_pages,
        make_hisparse_kv_cache_manager,
        make_request,
        sha256,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.hisparse.external_prefix import PrefixLayout
    from vllm.v1.hisparse.pd import HandoffScheduler, RequestSnapshot

    monkeypatch.setenv("HISPARSE_PD_PUBLIC_PAGES", "1")
    monkeypatch.setenv("HISPARSE_PD_EXTENT_PAGES", "4")
    init_none_hash(sha256)
    rows = HISPARSE_BLOCK_SIZE
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    coord = get_hisparse_coordinator(manager)
    host = coord.host_group_id
    assert host is not None
    layout = PrefixLayout(
        (host, rows, ("kv",)), (0 if host else 1, rows, ("idx",)), "mla"
    )
    handoff = HandoffScheduler(layout)
    handoff.bind(manager, coord)
    tokens = list(range(4 * rows))
    request = make_request("pd", tokens, rows, sha256)
    request.kv_transfer_params = {"hisparse_pd": {"role": "prefill"}}
    handoff.requests["pd"] = RequestSnapshot(
        "ticket", len(tokens), "salt", ("first",), True
    )
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens))
    blocks = manager.get_blocks("pd").blocks[host]
    assert len(blocks) == 4 and blocks[1].ref_cnt == 2
    scheduled = [("pd", 0, len(tokens))]
    expected = tuple(block.block_id for block in blocks[1:])
    assert handoff.mirror_runs(scheduled, manager.get_blocks) == (expected,)
    assert not coord.owns_host_block("pd", 0, blocks[1])
    coord.host_manager.block_pool.touch([blocks[1]])
    assert not coord.owns_host_block("pd", 1, blocks[1])
    coord.host_manager.block_pool.free_blocks([blocks[1]])
    _publish_hisparse_pages(manager)
    assert [b.block_hash is not None for b in blocks] == [True, False, False, False]
    assert handoff.mirror_runs(scheduled, manager.get_blocks) == (expected,)
    manager.free(request)
    warm = make_request("warm", tokens, rows, sha256)
    assert _allocate_scheduled(manager, warm, num_new_tokens=len(tokens))
    _publish_hisparse_pages(manager)
    manager.free(warm)
    hit = make_request("hit", tokens, rows, sha256)
    assert manager.get_computed_blocks(hit)[1] > rows
    hit.kv_transfer_params = {"hisparse_pd": {"role": "decode"}}
    assert manager.get_computed_blocks(hit)[1] == rows
