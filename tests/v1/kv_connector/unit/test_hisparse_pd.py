# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the real scheduler, page source and SDK with a memory KV transport."""

import hashlib
import importlib.util
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import get_ident
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import pytest
import torch

from vllm.v1.hisparse.external_prefix import PrefixLayout, PrefixScheduler, PrefixWorker
from vllm.v1.hisparse.external_source import SourceLayer
from vllm.v1.hisparse.request_handoff import RequestSnapshot

if not (os.getenv("HISPARSE_PD_CONFIG") or os.getenv("HISPARSE_PD_SDK_ROOT")):
    pytest.importorskip("hisparse_onload")
from hisparse_onload import PageTransfer, open_store
from hisparse_onload.testing import (
    Buffer,
    ConfirmedKVFixture,
    NativeKVFixture,
    fail_native_rows,
    load_test_sdk,
)


@pytest.fixture(scope="module")
def sdk():
    if root := os.getenv("HISPARSE_PD_SDK_ROOT"):
        path = Path(root) / "python/yr/datasystem/hisparse.py"
        spec = importlib.util.spec_from_file_location("yr.datasystem.hisparse", path)
        module = importlib.util.module_from_spec(spec)
        with pytest.MonkeyPatch.context() as context:
            context.setitem(sys.modules, spec.name, module)
            spec.loader.exec_module(module)
            yield module
    else:
        module = load_test_sdk()
        if not hasattr(module.HiSparseStore, "publish_request"):
            if os.environ.get("HISPARSE_PD_CONFIG"):
                pytest.fail("Configured real DS without the P/D snapshot SDK")
            pytest.skip("Requires the optional DataSystem request snapshot SDK")
        yield module


class Transport(NativeKVFixture):
    native_read_rows: Mock

    def __init__(self):
        super().__init__()
        self.intervals = []
        self.read_threads = []
        self.grants = {}
        self.prepared = []
        self.committed = []
        self.unbound = set()

    def prepare_native_reads(self, mode, grant_set, keys, *, trusted=False):
        assert trusted == (mode == "client")
        assert all(k in self.objects for k in keys)
        self.grants.setdefault(grant_set, set()).update(keys)
        self.prepared.extend(keys)

    def release_native_grants(self, grant_set, keys=None):
        if keys and grant_set in self.grants:
            self.grants[grant_set].difference_update(keys)
            if self.grants[grant_set]:
                return
        self.grants.pop(grant_set, None)

    def set_immutable_and_bind(
        self, key, value, *, grant_set, trusted, durable=False, dependencies=()
    ):
        assert trusted
        self.set_immutable(key, value, durable=durable, dependencies=dependencies)
        self.grants.setdefault(grant_set, set()).add(key)
        self.committed.append(key)
        return True

    def supports_native_reads(self):
        return True

    def native_read_intervals(self, mode, intervals, *, trusted):
        assert trusted == (mode == "client")
        self.intervals.append((mode, tuple(intervals)))
        self.read_threads.append(get_ident())
        self.unbound.update(
            k for k, _, _ in intervals if not any(k in g for g in self.grants.values())
        )

        class Batch(list):
            native_calls = 1

            def compact_view(self, start, count):
                return b"".join(x.data for x in self[start : start + count])

        return Batch(Buffer(self.objects[k][i : i + n]) for k, i, n in intervals)

    def release_native_reads(self):
        pass

    def native_read_stats(self):
        return {}


@pytest.mark.parametrize("mode", ["worker", "client"])
def test_shared_layer_batch_preserves_per_request_rows(sdk, monkeypatch, mode):
    from vllm.v1.hisparse.external_source import PageSourcePool
    from vllm.v1.hisparse.plan_export import HostPlanExporter

    monkeypatch.setenv("HISPARSE_BATCH_SHARED_LAYERS", "1")
    monkeypatch.setenv("HISPARSE_SCOPED_READS", "1")
    endpoint = Transport()
    store = sdk.HiSparseStore(
        endpoint,
        4096,
        native_read_mode=mode,
        native_read_trusted=mode == "client",
        integrity_mode="standard",
    )
    pool = PageSourcePool(PageTransfer(store, profile=True), HostPlanExporter())
    data = torch.arange(256, dtype=torch.uint8).reshape(2, 2, 4, 16)
    hot = torch.full_like(data, 255)
    with ExitStack() as cleanup:
        cleanup.callback(pool.close)
        layers = []
        for i in range(2):
            source = pool.bind_layer(torch.empty((8, 4, 16), dtype=torch.uint8))
            cleanup.callback(source.close)
            source.mirror(data[i], [(0, 4, 8)])
            layers.append(source)

        plan = [(4, 1, 12), (9, 6, 31)]
        followers = [(layers[1], hot[:, 1])]
        assert layers[0].gather_layers(hot[:, 0], plan, followers)
        assert len(endpoint.intervals) == 1
        assert sum(n for _, _, n in endpoint.intervals[0][1]) == 64
        assert pool.stats()["read_scoped_multi_target_chunks"] == 1
        assert pool.stats()["read_scoped_multi_targets"] == 2
        assert torch.equal(hot[0, :, 1], data[:, 0, 0])
        assert torch.equal(hot[1, :, 2], data[:, 1, 1])
        assert store.window_used == 0

        layers[1].release(2)
        hot.fill_(255)
        with pytest.raises(KeyError):
            layers[0].gather_layers(hot[:, 0], plan, followers)
        assert len(endpoint.intervals) == 1
        assert torch.all(hot == 255)


@pytest.mark.parametrize("page_rows", [64, 128])
def test_native_page_lookup_preserves_partial_validity(sdk, page_rows):
    transfer = PageTransfer(sdk.HiSparseStore(Transport(), 4096))
    transfer.native_rows = True
    transfer.native_rows_min = 1
    checked = []

    def submit(rows, targets, lookup, stream, *, layout):
        block, off = divmod(int(rows[0, 0]), layout.page_rows)
        checked.append((block, off))
        ref = lookup(0, 0, block, 1 << off if page_rows <= 64 else 0, off)
        if ref is None:
            return False
        assert ref == (source.pages[block].transfer, source.pages[block].ref)
        targets[0][0][:16].copy_(data[0, off])
        return True

    transfer.try_native_rows = submit
    source = SourceLayer(transfer, page_rows, 16, 3)
    data = torch.arange(page_rows * 16, dtype=torch.uint8).view(1, page_rows, 16)
    hot = torch.full_like(data, 255)
    try:
        source.mirror(data, [(63, page_rows + 63, 1)])
        source.gather(hot, np.array([[page_rows + 63, 0]], dtype=np.int64))
        assert torch.equal(hot[0, 0], data[0, 63])
        with pytest.raises(ValueError, match="unwritten"):
            source.gather(hot, np.array([[page_rows + 62, 1]], dtype=np.int64))
        assert torch.all(hot[0, 1] == 255)
        assert checked == [(1, 63), (1, 62)]
    finally:
        source.close()


class CPUResidencyDevice:
    """Single hot slot per request, using the device plugin's resolver ABI."""

    stats_dtype = torch.int64

    @classmethod
    def get_hisparse_backend_cls(cls):
        return f"{cls.__module__}.{cls.__name__}"

    def check_available(self):
        pass

    def create_cache_ops(self, runtime):
        return self

    def hisparse_resolve_residency(
        self,
        host,
        hot,
        hot_blocks,
        logical,
        topk,
        resident,
        lru,
        states,
        stride,
        limit,
        stats,
        attention,
        attn_stride,
        requests,
        blocks,
        size,
        valid,
        src,
        dst,
        counts,
        *device_rows,
    ):
        src[:, 0] = blocks[requests, 0] * size + logical[:, 0]
        dst[:, 0] = hot_blocks[requests, 0] * size
        counts.copy_(resident[states, 0] != src[:, 0])
        resident[states, 0] = src[:, 0]
        attention.copy_(dst)


@pytest.mark.parametrize("mode", ["worker", "client"])
@pytest.mark.parametrize("batch_layers", ["0", "1", "auto"])
@pytest.mark.parametrize("native_probe", [False, True])
def test_decode_group_submits_only_misses_on_forward_thread(
    sdk, monkeypatch, mode, batch_layers, native_probe
):
    _exercise_decode_group(sdk, monkeypatch, mode, batch_layers, native_probe)


@pytest.mark.parametrize("route", ["native", "indexed"])
def test_failed_group_read_blocks_attention_and_retries_next_forward(
    sdk, monkeypatch, route
):
    monkeypatch.setenv("HISPARSE_SCOPED_READS", "1")
    monkeypatch.setenv("HISPARSE_NATIVE_ROWS", "required")
    monkeypatch.setenv("HISPARSE_NATIVE_ROWS_MIN", "1")
    monkeypatch.setenv(
        "HISPARSE_NATIVE_INDEX", "required" if route == "indexed" else "0"
    )
    _exercise_decode_group(sdk, monkeypatch, "worker", "1", False, fail=route)


def _exercise_decode_group(
    sdk, monkeypatch, mode, batch_layers, native_probe, *, fail=None
):
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
    from vllm.v1.hisparse import backend
    from vllm.v1.hisparse.external_source import PageSourcePool
    from vllm.v1.hisparse.plan_export import HostPlanExporter
    from vllm.v1.hisparse.runtime import (
        HiSparseCacheHandle,
        HiSparseRuntime,
        ResolvedHiSparseConfig,
    )

    def ids(values):
        return torch.tensor(values, dtype=torch.int32)

    monkeypatch.setenv("HISPARSE_BATCH_SHARED_LAYERS", batch_layers)
    monkeypatch.setenv("HISPARSE_SCOPED_READS", "1")
    monkeypatch.setenv("HISPARSE_LAYER_BATCH_BYTES", "32")
    monkeypatch.setattr(backend, "current_platform", CPUResidencyDevice)
    endpoint = Transport()
    if fail:
        transport = fail_native_rows(endpoint, [(0, 1, 1, 0), (0, 2, 2, 1)], 64)
    store = sdk.HiSparseStore(
        endpoint,
        4096,
        native_read_mode=mode,
        native_read_trusted=mode == "client",
        integrity_mode="standard",
    )
    pool = PageSourcePool(PageTransfer(store, profile=True), HostPlanExporter())
    probes = []

    def probe(rows, targets, lookup, stream, *, layout):
        assert rows.dtype == np.int64 and rows.flags.c_contiguous
        probes.append((rows.tolist(), len(targets)))
        for layer, (raw, dst_layout) in enumerate(targets):
            assert dst_layout == layout and raw.shape == (192,)
            for src, _ in rows.tolist():
                block, off = divmod(src, layout.page_rows)
                transfer, ref = lookup(layer, 0, block, 1 << off, off)
                assert ref.key in endpoint.objects and transfer.store is not store
        return False  # A pre-submit decline must preserve the ordinary scoped READ.

    if native_probe:
        pool.transfer.native_rows = True
        pool.transfer.native_rows_min = 1
        pool.transfer.try_native_rows = probe
    data = torch.arange(256, dtype=torch.uint8).reshape(2, 2, 4, 16)
    blocks = ids([[1], [2]])
    metadata = SparseMLACommonMetadata(
        num_reqs=2,
        max_query_len=1,
        max_seq_len=4,
        num_actual_tokens=2,
        num_decode_tokens=2,
        query_start_loc=ids([0, 1, 2]),
        slot_mapping=ids([7, 11]),
        block_table=blocks,
        block_size=4,
        req_id_per_token=ids([0, 1]),
        topk_tokens=1,
    )
    empty = torch.empty
    with (
        ExitStack() as cleanup,
        patch.object(torch.accelerator, "current_stream"),
        patch.object(torch, "Stream") as stream,
        patch.object(torch, "Event"),
        patch.object(
            torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw)
        ),
    ):
        cleanup.callback(pool.close)
        group = HiSparseMLAIndexGroup(
            ids([[0], [1]]),
            ids([[0], [0]]),
            ids([1, 1]),
            stream(),
            torch.Event(),
            torch.Event(),
            True,
            num_layers=2,
        )
        for layer in range(2):
            runtime = HiSparseRuntime(
                ResolvedHiSparseConfig(top_k=1, device_buffer_size=4, max_union_rows=1),
                2,
                16,
                torch.uint8,
                "cpu",
                index_group=group.hisparse_group,
                copy_stream=group.side_stream,
            )
            group.hisparse_group = runtime.index_group
            runtime.bind_hot_cache(
                torch.zeros(192, dtype=torch.uint8),
                byte_offset=0,
                block_stride=64,
                num_blocks=3,
                block_size=4,
                block_table=blocks,
            )
            host = torch.empty((8, 4, 16), dtype=torch.uint8, device="meta")
            source = pool.bind_layer(host)
            cleanup.callback(source.close)
            source.mirror(data[layer], [(0, 4, 8)])
            runtime.external_source = source
            runtime.bind_host_cache(host)
            runtime.request_state_indices = ids([1, 0])
            cache = HiSparseCacheHandle(runtime)
            cache.all_context_pages_on_device = False
            cache.host_block_table = blocks
            cache.index_group_caches = group.caches
            group.caches.append(cache)

        if fail:

            def convert(layer):
                return group.convert_logical_to_physical_topk(
                    layer,
                    ids([[0], [1]]),
                    metadata,
                    block_stride_rows=None,
                    return_valid_counts=False,
                )

            for attempt in (1, 2):
                group.prepare_for_batch(0, metadata)
                with pytest.raises(TimeoutError, match=fail + " READ timed out"):
                    convert(0)
                with pytest.raises(RuntimeError, match="group READ failed"):
                    convert(1)
                assert store.window_used == 0 and not endpoint.intervals
                assert torch.all(group.hisparse_group.device_global_indices == -1)
                for cache in group.caches:
                    assert not torch.any(cache.runtime.hot.cache)
                indexed = attempt if fail == "indexed" else 0
                assert transport.ReadIndexedRows.call_count == indexed
                assert (
                    transport.PlanIndexedRows.return_value.release.call_count == indexed
                )
                assert endpoint.native_read_rows.call_count == attempt - indexed
            return

        cold = 1 if batch_layers == "1" else 2
        partial = 2 if batch_layers == "0" else 1
        for second, expected in ((1, cold), (1, cold), (2, cold + partial)):
            logical = ids([[0], [second]])
            group.prepare_for_batch(0, metadata)
            for layer, cache in enumerate(group.caches):
                indices = group.convert_logical_to_physical_topk(
                    layer,
                    logical,
                    metadata,
                    block_stride_rows=None,
                    return_valid_counts=False,
                )
                hot = cache.runtime.hot.cache.view(-1, 16)
                assert torch.equal(hot[indices[:, 0]], data[layer, [0, 1], [0, second]])
            assert endpoint.read_threads == [get_ident()] * expected
            assert store.window_used == 0
        assert sum(n for _, batch in endpoint.intervals for _, _, n in batch) == 96
        if native_probe:
            assert probes == (
                [([[4, 4], [9, 8]], 2 // cold)] * cold
                + [([[10, 8]], 2 // partial)] * partial
            )
        assert pool.stats()["resolver"]["packed_plans"] == 3
        if batch_layers == "auto":
            assert pool.stats()["read_layer_auto_join"] == 1
            assert pool.stats()["read_layer_auto_separate"] == 1


class ConfirmedTransport(Transport, ConfirmedKVFixture):
    pass


class RowTableFixture(dict):
    updates = 0
    reject = False

    def set(self, page, transfer, ref, valid):
        if self.reject:
            raise RuntimeError("local index unavailable")
        self[page] = transfer, ref, valid
        self.updates += 1

    def erase(self, page):
        self.pop(page, None)


class IndexedTransfer(PageTransfer):
    def __init__(self, store):
        super().__init__(store)
        self.native_rows = self.native_index = True
        self.native_rows_min = 1
        self.indexed = []

    def new_row_index(self, layout):
        self.table = RowTableFixture()
        return self.table

    def try_native_rows(
        self, rows, targets, lookup, stream=None, *, layout, indexes=None
    ):
        self.indexed.append(indexes is not None)
        if indexes is not None:
            assert indexes[0][0] is self.table
            for src, _ in rows.tolist():
                block, row = divmod(src, layout.page_rows)
                owner, ref, valid = self.table[block]
                assert valid & (1 << row)
                assert lookup(0, 0, block, 1 << row, row) == (owner, ref)
        return False


def request(rid, length, params):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    return Request(
        rid,
        list(range(length)),
        SamplingParams(
            max_tokens=1 if rid == "P" else 130,
            extra_args={"kv_transfer_params": params},
        ),
        None,
    )


class Pair:
    def __init__(
        self,
        sdk,
        *,
        mode="off",
        cache=False,
        length=14,
        index_rows=4,
        index_bytes=132,
        extent_pages=1,
        producer_format="compact",
        transport=None,
        transfer_cls=PageTransfer,
        **decode_options,
    ):
        self.length = length
        self.ds = transport if transport is not None else Transport()
        self.layout = PrefixLayout(
            (0, 4, ("kv",)),
            (1, index_rows, ("idx",)),
            "cpu",
            pd=True,
            cache_prefixes=cache,
        )

        def worker(window_bytes=1 << 20, **opts):
            if extent_pages != 1:
                opts["extent_pages"] = extent_pages
            if mode != "off":
                opts.update(
                    native_read_mode=mode,
                    native_read_trusted=mode == "client",
                    owner_client=self.ds,
                    integrity_mode="standard",
                )
            t = transfer_cls(sdk.HiSparseStore(self.ds, window_bytes, **opts))
            layer = SourceLayer(t, 4, 16, 64)
            index = torch.zeros((64, index_rows, index_bytes), dtype=torch.uint8)
            return PrefixWorker(self.layout, t, {"kv": layer}, {"idx": index}, 64)

        self.p = worker(request_index_format=producer_format)
        self.d = worker(**decode_options)
        self.ps, self.dsched = (
            PrefixScheduler(self.p.transfer.store, self.layout),
            PrefixScheduler(self.d.transfer.store, self.layout),
        )
        self.ps.manager = SimpleNamespace(
            get_block_ids=lambda req: ((1, 2, 3, 4), (5, 6, 7, 8))
        )
        self.dids = SimpleNamespace(
            get_block_ids=lambda: ((11, 12, 13, 14), (15, 16, 17, 18))
        )
        self.kv = (
            torch.arange(64 * 4 * 16, dtype=torch.int32)
            .reshape(64, 4, 16)
            .remainder(251)
            .to(torch.uint8)
        )
        self.p.sources["kv"].mirror(self.kv, [(0, 4, length)])
        self.p.indexers["idx"][5:9].fill_(19)
        self.prod = request(
            "P",
            length,
            {"hisparse_pd": {"mode": "publish", "ticket": "t", "generation": 4}},
        )

    def publish(self):
        stage = self.length // 2
        for start, n in ((0, stage), (stage, self.length - stage)):
            _, self.p.pending = self.ps.commands({"P": self.prod}, [("P", start, n)])
            self.p.flush()
        receipt = self.ps.finish("P")
        assert receipt["hisparse_pd"]["length"] == self.length
        self.p.sources["kv"].close()
        return receipt

    def load(self, receipt, *, computed=0, extra=1):
        consumer = request("D", self.length + extra, receipt)
        expected = self.length - computed
        assert self.dsched.match(consumer, computed) == (expected, bool(expected))
        self.dsched.allocate(consumer, self.dids, expected)
        loads, saves = self.dsched.commands({"D": consumer}, [])
        assert not saves
        self.d.load(loads)
        return self.d.drain()


@pytest.mark.parametrize("mode", ["off", "worker", "client"])
@pytest.mark.parametrize("cache,tail", [(False, False), (True, True)])
def test_snapshot_replay(sdk, mode, cache, tail, monkeypatch):
    monkeypatch.setenv("HISPARSE_PRIVATE_TAIL_BYTES", "1048576" if tail else "0")
    pair = Pair(sdk, mode=mode, cache=cache)
    old = pair.p.sources["kv"].pages[1].ref
    receipt = pair.publish()
    assert pair.load(receipt) == ({"D"}, set())
    pair.p.clean_handoffs()
    assert not pair.p.pd_tickets
    source = pair.d.sources["kv"]
    assert source.pages[14].valid == 3
    if not cache:
        assert source.pages[11].ref == old
    assert torch.all(pair.d.indexers["idx"][15:18] == 19)
    last = pair.d.indexers["idx"][18].flatten()
    assert torch.all(last[:256] == 19) and torch.all(last[256:512] == 0)
    assert torch.all(last[512:520] == 19) and torch.all(last[520:] == 0)
    gpu = torch.zeros_like(pair.kv)
    with pytest.raises(ValueError, match="unwritten"):
        source.gather(gpu, [(58, 0)])
    pair.ds.intervals.clear()
    with patch.object(pair.ds, "get", wraps=pair.ds.get) as get:
        for _ in range(128):
            source.gather(gpu, [(44, 1), (46, 2), (49, 3), (57, 4)])
        if mode != "off":
            get.assert_not_called()
            assert len(pair.ds.intervals) == 128
            assert all(
                sum(n for _, _, n in spans) == 64 for _, spans in pair.ds.intervals
            )
    assert torch.equal(gpu.view(-1, 16)[1:5], pair.kv.view(-1, 16)[[0, 2, 5, 13]])
    source.clone([(14, 21)])
    source.mirror(pair.kv, [(14, 58, 1)])
    assert source.pages[14].valid == 7 and source.pages[21].valid == 3
    source.gather(gpu, [(56, 0), (57, 1), (58, 2)])
    assert torch.equal(gpu.view(-1, 16)[:3], pair.kv.view(-1, 16)[12:15])
    source.close()
    assert not any(pair.ds.refcounts.values())


def test_indexed_handoff_updates_only_cow_and_falls_back_on_failure(sdk):
    pair = Pair(sdk, mode="client", extent_pages=2, transfer_cls=IndexedTransfer)
    assert pair.load(pair.publish()) == ({"D"}, set())
    pair.p.clean_handoffs()
    source = pair.d.sources["kv"]
    tx, table = source.public, source.public.table
    assert {k: v[2] for k, v in table.items()} == {11: 15, 12: 15, 13: 15, 14: 3}
    target = torch.zeros_like(pair.kv)
    try:
        for _ in range(2):
            source.gather(target, np.array([[44, 0], [57, 1]], dtype=np.int64))
        assert table.updates == 4 and tx.indexed == [True, True]
        source.clone([(14, 21)])
        source.mirror(pair.kv, [(14, 58, 1)])
        assert table.updates == 6 and table[14][2] == 7 and table[21][2] == 3
        source.release(21)
        assert 21 not in table
        table.reject = True
        source.clone([(11, 21)])
        assert not table
        source.gather(target, np.array([[84, 0], [58, 1]], dtype=np.int64))
        assert not tx.indexed[-1]
        assert torch.equal(target[0, :2], pair.kv.view(-1, 16)[[0, 14]])
    finally:
        source.close()
    assert not any(pair.ds.refcounts.values())


def test_indexed_seal_updates_surviving_aliases_only(sdk, monkeypatch):
    monkeypatch.setenv("HISPARSE_PRIVATE_TAIL_BYTES", "512")
    monkeypatch.setenv("HISPARSE_ASYNC_SEAL_DEPTH", "2")
    tx = IndexedTransfer(sdk.HiSparseStore(Transport(), 4096))
    source = SourceLayer(tx, 4, 16, 8)
    data = torch.arange(128, dtype=torch.uint8).view(2, 4, 16)
    try:
        source.mirror(data, [(4, 16, 4), (0, 4, 2)])
        source.mirror(data, [(2, 6, 1)])
        assert tx.table[1][2] == 7
        source.mirror(data, [(3, 7, 1)])
        assert tx.table[1][1].complete
        source.clone([(1, 2), (1, 3)])
        source.clone([(4, 1)])
        source.share(2, "public")
        assert tx.table[1] == tx.table[4]
        assert tx.table[2] == tx.table[3]
        assert tx.table[2][1] is source.pages[2].ref
        assert tx.table[2][1].key != tx.table[1][1].key
    finally:
        source.close()
    assert not tx.table and tx.tail_pool.used == 0


@pytest.mark.parametrize("length", [1, 4, 8, 13, 16])
def test_aligned_and_partial_import(sdk, length):
    pair = Pair(sdk, length=length, index_rows=8)
    assert pair.load(pair.publish(), extra=0) == ({"D"}, set())
    pair.p.clean_handoffs()
    source = pair.d.sources["kv"]
    gpu = torch.zeros_like(pair.kv)
    source.gather(gpu, [(44 + i, i) for i in range(length)])
    assert torch.equal(gpu.view(-1, 16)[:length], pair.kv.view(-1, 16)[:length])
    source.close()


def test_stale_generation_does_not_publish(sdk):
    pair = Pair(sdk)
    receipt = pair.publish()
    receipt["hisparse_pd"]["generation"] += 1
    assert pair.load(receipt) == ({"D"}, {"D"})
    assert not pair.d.sources["kv"].pages
    assert pair.p.transfer.store.request_status("t") == "offered"
    pair.dsched.finish("D")
    receipt["hisparse_pd"]["generation"] -= 1
    assert pair.load(receipt) == ({"D"}, set())
    pair.p.clean_handoffs()
    assert not pair.p.pd_tickets
    pair.d.sources["kv"].close()


def test_reject_failed_index_before_binding(sdk):
    pair = Pair(sdk)
    receipt = pair.publish()
    with patch(
        "hisparse_onload.batch_groups.gather_scoped", side_effect=ValueError("index")
    ):
        assert pair.load(receipt) == ({"D"}, {"D"})
    assert not pair.d.sources["kv"].pages
    pair.p.clean_handoffs()
    assert not pair.p.pd_tickets


def test_reject_replayed_claim(sdk):
    pair = Pair(sdk)
    receipt = pair.publish()
    assert pair.load(receipt) == ({"D"}, set())
    pair.dsched.finish("D")
    assert pair.load(receipt) == ({"D"}, {"D"})
    pair.d.sources["kv"].close()
    pair.p.clean_handoffs()


def test_validate_pd_opt_in():
    layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("idx",)), "cpu")
    req = request("D", 8, {"hisparse_pd": {"mode": "publish", "ticket": "t"}})
    with pytest.raises(ValueError, match="Enable hisparse_pd"):
        RequestSnapshot.parse(layout, req)
    layout.pd = True
    with pytest.raises(ValueError, match="must stop"):
        RequestSnapshot.parse(layout, req)


@pytest.mark.parametrize("with_prefix", [False, True])
def test_connector_request_handoff(sdk, with_prefix):
    """Set HISPARSE_PD_CONFIG to replace only the in-memory transport with DS."""
    from tests.v1.core.test_prefix_caching import (
        HISPARSE_BLOCK_SIZE,
        make_hisparse_kv_cache_manager,
        sha256,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
        HiSparseConnector,
        HiSparseConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput

    init_none_hash(sha256)
    rows, blocks = HISPARSE_BLOCK_SIZE, 32
    length = rows * 3 + 5
    ticket = uuid4().hex
    layout = PrefixLayout(
        (0, rows, ("kv",)),
        (1, rows, ("idx",)),
        ticket,
        pd=True,
        cache_prefixes=with_prefix,
    )
    config = os.getenv("HISPARSE_PD_CONFIG")
    transport = Transport()
    device = torch.device(os.getenv("HISPARSE_TEST_DEVICE", "cpu"))
    with ExitStack() as stack:

        def engine(*, producer=False):
            if config:
                params = json.loads(Path(config).read_text())
                if producer:
                    params["native_commit_bind"] = False
                store = open_store(params, require_prefix_candidate=True)
            else:
                store = sdk.HiSparseStore(transport, 1 << 20)
            manager = make_hisparse_kv_cache_manager(
                blocks, blocks, enable_caching=with_prefix
            )
            c = object.__new__(HiSparseConnector)
            c._vllm_config = SimpleNamespace(num_reprefillable_tokens=0)
            c.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
            c.connector_scheduler.external = PrefixScheduler(store, layout)
            c.bind_kv_cache_manager(manager)
            tx = PageTransfer(store)
            layer = SourceLayer(tx, rows, 584, blocks)
            index = torch.zeros((blocks, rows, 132), dtype=torch.uint8, device=device)
            prefix = PrefixWorker(layout, tx, {"kv": layer}, {"idx": index}, blocks)
            c.connector_worker = SimpleNamespace(prefix=prefix)
            stack.callback(store.release_native_reads)
            stack.callback(layer.close)
            return c, manager, prefix

        p, pm, pw = engine(producer=True)
        d, dm, dw = engine()
        producer = request(
            "P", length, {"hisparse_pd": {"mode": "publish", "ticket": ticket}}
        )
        assert p.get_num_new_matched_tokens(producer, 0) == (0, False)
        assert pm.allocate_slots(producer, num_new_tokens=length) is not None
        alloc = pm.get_blocks("P")
        p.update_state_after_alloc(producer, alloc, 0)
        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs = [
            NewRequestData.from_request(
                producer, alloc.get_block_ids(packed=True), producer.prefill_token_ids
            )
        ]
        output.num_scheduled_tokens = {"P": length}
        output.total_num_scheduled_tokens = length
        pmeta = p.build_connector_meta(output)
        data = (
            torch.arange(4 * rows * 584, dtype=torch.int32, device=device)
            .remainder(251)
            .to(torch.uint8)
            .reshape(4, rows, 584)
        )
        src, idx, *_ = alloc.get_block_ids()
        pw.sources["kv"].mirror(
            data,
            [
                (i * rows, b * rows, min(rows, length - i * rows))
                for i, b in enumerate(src)
            ],
        )
        pw.indexers["idx"][idx] = 41
        pw.pending = pmeta.prefix_saves
        pw.flush()
        producer.append_output_token_ids(length)
        delay, receipt = p.request_finished_all_groups(producer, alloc.get_block_ids())
        assert not delay and receipt["hisparse_pd"]["ticket"] == ticket
        pw.sources["kv"].close()

        decoder = request("D", length + 1, receipt)
        assert d.get_num_new_matched_tokens(decoder, 0) == (length, True)
        assert (
            dm.allocate_slots(
                decoder,
                num_new_tokens=0,
                num_external_computed_tokens=length,
                delay_cache_blocks=True,
            )
            is not None
        )
        d_alloc = dm.get_blocks("D")
        d.update_state_after_alloc(decoder, d_alloc, length)
        dmeta = d.build_connector_meta(SchedulerOutput.make_empty())
        dw.load(dmeta.prefix_loads)
        got = d.get_transfer_results(set())
        assert got.finished_recving == {"D"} and not got.failed_recving
        pw.clean_handoffs()
        assert not pw.pd_tickets
        d.update_connector_output(
            KVConnectorOutput(finished_recving=got.finished_recving)
        )
        coordinator = d.connector_scheduler.coordinator
        transfers = coordinator.build_transfer_command().page_transfers
        dst, didx, *_ = d_alloc.get_block_ids()
        assert any(t.host_block_id == dst[-1] and t.is_restore for t in transfers)
        assert torch.all(dw.indexers["idx"][didx[:3]] == 41)
        hot = torch.zeros_like(data)
        source = dw.sources["kv"]
        source.gather(
            hot, [(dst[i // rows] * rows + i % rows, i) for i in range(length)]
        )
        assert torch.equal(hot.view(-1, 584)[:length], data.view(-1, 584)[:length])
        source.mirror(data, [(length, dst[-1] * rows + 5, 1)])
        assert source.pages[dst[-1]].valid == 63


@pytest.mark.parametrize("extent_pages", [1, 3])
@pytest.mark.parametrize("bad", ["prompt", "index", "source"])
def test_local_prefix_mismatch(sdk, bad, extent_pages):
    pair = Pair(sdk, extent_pages=extent_pages)
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 4), (4 + int(bad == "source"), 48, 4)])
    pair.d.indexers["idx"][15:17].fill_(19)
    if bad == "index":
        pair.d.indexers["idx"][16].fill_(40)
    local = source.pages.copy()
    if bad == "prompt":
        pair.layout.identity = b"wrong model"
    assert pair.load(receipt, computed=8) == ({"D"}, {"D"})
    assert source.pages == local and pair.d.transfer.store.window_used == 0
    if bad == "prompt":
        assert pair.p.transfer.store.request_status("t") == "offered"
        pair.p.cancel_handoffs(["t"])
    pair.p.clean_handoffs()
    source.close()


def test_cancel_unclaimed_request(sdk):
    pair = Pair(sdk)
    pair.publish()
    pair.p.cancel_handoffs(["t"])
    assert not pair.p.pd_tickets
    assert pair.p.transfer.store.request_status("t") == "cancelled"


def test_local_prefix_reuse(sdk):
    pair = Pair(sdk)
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 4)])
    pair.d.indexers["idx"][15].fill_(19)
    local = source.pages[11]
    assert pair.load(receipt, computed=4) == ({"D"}, set())
    assert source.pages[11] is local and source.pages[14].valid == 3
    pair.p.clean_handoffs()
    source.close()


@pytest.mark.parametrize("producer_format", ["compact", "hsp3"])
@pytest.mark.parametrize("consumer_format", ["compact", "hsp3"])
def test_extent_reuses_independent_local_pages(sdk, producer_format, consumer_format):
    pair = Pair(
        sdk,
        mode="client",
        extent_pages=3,
        producer_format=producer_format,
        request_index_format=consumer_format,
    )
    original = pair.p.sources["kv"].pages[1].ref
    assert (original.digest is None) == (producer_format == "compact")
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 8)])
    local = source.pages.copy()
    pair.d.indexers["idx"][15:17].fill_(19)
    pair.ds.intervals.clear()
    assert pair.load(receipt, computed=8) == ({"D"}, set())
    assert all(source.pages[i] is page for i, page in local.items())
    assert source.pages[13].ref.parent == original.parent
    assert pair.d.transfer.store.window_used == 0
    reads = [
        (offset, size)
        for _, batch in pair.ds.intervals
        for key, offset, size in batch
        if key == original.parent.key
    ]
    assert reads == ([(0, 128)] if producer_format == "compact" else [])
    pair.p.clean_handoffs()
    source.close()
    assert not any(pair.ds.refcounts.values())


@pytest.mark.parametrize("computed,swapped", [(0, False), (12, False), (12, True)])
def test_extent_reuse_checks_slice_position(sdk, computed, swapped):
    pair = Pair(sdk, mode="client", extent_pages=3)
    parent = pair.p.sources["kv"].pages[1].ref.parent
    receipt = pair.publish()
    if computed:
        source = pair.d.sources["kv"]
        runs = [(0, 48, 4), (4, 44, 4), (8, 52, 4)] if swapped else [(0, 44, computed)]
        source.mirror(pair.kv, runs)
        local = source.pages[11].ref.parent
        assert local.key != parent.key and local.digest == parent.digest
        assert source.pages[11].ref.offset == (64 if swapped else 0)
        pair.d.indexers["idx"][15:18].fill_(19)
    pair.ds.intervals.clear()
    assert pair.load(receipt, computed=computed) == ({"D"}, {"D"} if swapped else set())
    if not swapped:
        assert all(
            key != parent.key for _, batch in pair.ds.intervals for key, _, _ in batch
        )
    pair.p.clean_handoffs()
    pair.d.sources["kv"].close()
    assert not any(pair.ds.refcounts.values())


@pytest.mark.parametrize("different", [False, True])
def test_public_prefix_checks_private_extent_bytes(sdk, different):
    pair = Pair(sdk, extent_pages=3, cache=True)
    key = pair.layout.keys(range(4), "salt")[0]
    pair.p.pending = (pair.layout.page(key, 0, ((1,), (5,)), "P"),)
    pair.p.flush()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(int(different), 44, 8)])
    pair.d.indexers["idx"][15].fill_(19)
    local = source.pages[11]
    assert local.ref.digest is None
    check = pair.layout.page(key, 0, ((11,), (15,)), "D", verify_only=True)
    pair.d.load({"D": [check]})
    assert pair.d.drain() == ({"D"}, {"D"} if different else set())
    assert source.pages[11] is local
    pair.p.sources["kv"].close()
    source.close()
    assert not any(pair.ds.refcounts.values())


@pytest.mark.parametrize("mode", ["client", "off"])
def test_overlap_honors_decoder_window_and_aborts_if_full_read_required(sdk, mode):
    pair = Pair(sdk, mode=mode, extent_pages=3, index_bytes=1, window_bytes=64)
    original = pair.p.sources["kv"].pages[1].ref.parent
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 8)])
    local = source.pages.copy()
    pair.d.indexers["idx"][15:17].fill_(19)
    pair.ds.intervals.clear()
    result = pair.load(receipt, computed=8)
    if mode == "client":
        assert result == ({"D"}, set())
        assert [
            (offset, size)
            for _, batch in pair.ds.intervals
            for key, offset, size in batch
            if key == original.key
        ] == [(0, 64), (64, 64)]
    else:
        assert result == ({"D"}, {"D"})
        assert source.pages == local
    assert pair.d.transfer.store.window_used == 0
    pair.p.clean_handoffs()
    source.close()
    assert not any(pair.ds.refcounts.values())


def test_cache_and_active_dma_must_drain_before_final_release(sdk):
    pair = Pair(sdk)
    assert pair.load(pair.publish()) == ({"D"}, set())
    pair.p.clean_handoffs()
    source = pair.d.sources["kv"]
    page = source.pages[11]
    lease = page.transfer.store.acquire_read(page.ref)
    with (
        patch.object(
            page.transfer, "discard_host_cache", side_effect=BufferError("cache borrow")
        ),
        pytest.raises(BufferError, match="cache borrow"),
    ):
        source.close()
    assert source.retired and page.ref.key in pair.ds.objects
    with pytest.raises(BufferError):
        source.retry_releases()
    assert page.ref.key in pair.ds.objects
    lease.release()
    source.retry_releases()
    assert not source.retired and page.ref.key not in pair.ds.objects


def test_unknown_dma_keeps_claim_and_payloads(sdk):
    from hisparse_onload import DrainError

    pair = Pair(sdk)
    receipt = pair.publish()
    with (
        patch(
            "hisparse_onload.batch_groups.gather_scoped",
            side_effect=sdk.HostCacheDrainError("unknown"),
        ),
        pytest.raises(DrainError),
    ):
        pair.load(receipt)
    assert pair.p.transfer.store.request_status("t") == "claimed"
    assert not pair.d.sources["kv"].pages
    claim, binding = pair.d.pd_quarantine[0]
    assert all(ref.key in pair.ds.objects for ref in claim.shards.values())
    # The fixture injected the error before issuing a DMA.
    binding.drain()
    claim.abort()
    pair.p.clean_handoffs()


@pytest.mark.parametrize("mode", ["worker", "client"])
def test_adopted_history_with_128_incremental_writes(sdk, mode, monkeypatch):
    monkeypatch.setenv("HISPARSE_PRIVATE_TAIL_BYTES", "1048576")
    pair = Pair(sdk, mode=mode)
    assert pair.load(pair.publish()) == ({"D"}, set())
    pair.p.clean_handoffs()
    layer = pair.d.sources["kv"]
    hot = torch.zeros_like(pair.kv)
    expected = pair.kv.view(-1, 16)
    with patch.object(pair.ds, "get", wraps=pair.ds.get) as fetch:
        for p in range(pair.length, pair.length + 128):
            selected = [0, 2, 7, p - 1]
            fetch.reset_mock()
            layer.gather(hot, [(44 + row, i) for i, row in enumerate(selected)])
            fetch.assert_not_called()
            torch.testing.assert_close(hot.view(-1, 16)[:4], expected[selected])
            layer.mirror(pair.kv, [(p, 44 + p, 1)])
            assert layer.pages[11 + p // 4].valid == (1 << (p % 4 + 1)) - 1
        assert all(layer.pages[i].valid == 15 for i in range(11, 46))
    layer.close()
    assert not any(pair.ds.refcounts.values())


def test_pd_requires_explicit_snapshot_capable_path():
    from vllm.v1.hisparse.source_config import source_options

    opts = {"hisparse_pd": True, "hisparse_source_store": {}}
    transfer = SimpleNamespace(
        kv_connector_extra_config=opts,
        kv_connector="HiSparseConnector",
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
    )
    assert source_options(transfer) is opts
    opts.update(hisparse_pd=False, hisparse_source_store={"native_read_prebind": "all"})
    with pytest.raises(ValueError, match="requires hisparse_pd"):
        source_options(transfer)
    opts["hisparse_pd"] = True
    transfer.kv_load_failure_policy = "recompute"
    with pytest.raises(ValueError, match="kv_load_failure_policy=fail"):
        source_options(transfer)
    transfer.kv_load_failure_policy = "fail"
    opts["hisparse_source_store"]["backend"] = "mooncake"
    with pytest.raises(ValueError, match="DataSystem"):
        source_options(transfer)


@pytest.mark.parametrize("mode", ["worker", "client"])
@pytest.mark.parametrize(
    "policy,expected", [("all", [14, 13, 12]), ("prefetch", [14, 13])]
)
def test_pd_prebind_excludes_local_overlap_and_index(sdk, mode, policy, expected):
    pair = Pair(
        sdk,
        mode=mode,
        native_read_prebind=policy,
        native_read_prebind_bytes=128 if policy == "prefetch" else 0,
    )
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 4)])
    pair.d.indexers["idx"][15].fill_(19)
    assert pair.load(receipt, computed=4) == ({"D"}, set())
    assert pair.ds.prepared == [source.pages[i].ref.key for i in expected]
    pair.p.clean_handoffs()
    source.clone([(14, 24)])
    for i in (11, 12, 13, 14):
        source.release(i)
    assert pair.ds.grants
    source.release(24)
    assert not pair.ds.grants
    source.close()


def test_pd_all_local_still_confirms_empty_set(sdk):
    pair = Pair(sdk, mode="client", native_read_prebind="all", length=16)
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 16)])
    pair.d.indexers["idx"][15:19].fill_(19)
    assert pair.load(receipt, computed=16) == (set(), set())
    assert pair.p.transfer.store.request_status("t") == "acked"
    assert not pair.ds.grants and not pair.ds.prepared
    pair.p.clean_handoffs()
    source.close()


def test_failed_prebind_rolls_back_before_ack(sdk):
    pair = Pair(sdk, mode="client", native_read_prebind="all")
    receipt = pair.publish()
    prepare = pair.ds.prepare_native_reads

    def lost_reply(*args, **kwargs):
        prepare(*args, **kwargs)
        raise BufferError("interrupted prebind")

    with patch.object(pair.ds, "prepare_native_reads", lost_reply):
        assert pair.load(receipt) == ({"D"}, {"D"})
    assert pair.ds.prepared and not pair.ds.grants
    assert not pair.d.sources["kv"].pages
    assert pair.p.transfer.store.request_status("t") == "aborted"
    pair.p.clean_handoffs()
    assert not any(pair.ds.refcounts.values())


@pytest.mark.parametrize("mode", ["worker", "client"])
@pytest.mark.parametrize("different", [False, True])
def test_pd_republishes_private_seal_and_compares_local_bytes(
    sdk, monkeypatch, mode, different
):
    monkeypatch.setenv("HISPARSE_CONFIRM_CREATED", "1")
    monkeypatch.setenv("HISPARSE_DECODE_IDENTITY", "1")
    monkeypatch.setenv("HISPARSE_PRIVATE_DATA_RECEIPT", "0")
    monkeypatch.setenv("HISPARSE_PRIVATE_TAIL_BYTES", "1048576")
    monkeypatch.setenv("HISPARSE_ASYNC_SEAL_DEPTH", "2")
    monkeypatch.setenv("HISPARSE_SEAL_BORROW", "1")
    pair = Pair(sdk, mode=mode, length=8, transport=ConfirmedTransport())

    def seal(worker, block, row):
        source = worker.sources["kv"]
        source.mirror(pair.kv, [(row, block * 4, 3)])
        source.mirror(pair.kv, [(3, block * 4 + 3, 1)])
        worker.guard.poll_seals(drain=True)
        assert source.pages[block].ref.digest is None

    pair.p.sources["kv"].release(1)
    seal(pair.p, 1, 0)
    receipt = pair.publish()
    seal(pair.d, 11, int(different))
    pair.d.indexers["idx"][15].fill_(19)
    assert pair.load(receipt, computed=4) == ({"D"}, {"D"} if different else set())
    pair.p.clean_handoffs()
    pair.d.sources["kv"].close()
    assert not any(pair.ds.refcounts.values())


def test_pd_grants_cold_and_seal(sdk, monkeypatch):
    _cold_and_seal(sdk, monkeypatch, 1)


def test_pd_worker_cold_and_seal(sdk, monkeypatch):
    """Start at the worker's snapshot boundary, without importing the engine."""
    _cold_and_seal(sdk, monkeypatch, 1, worker_only=True)


@pytest.mark.parametrize(
    "confirm,identity", [(False, False), (True, False), (True, True)]
)
def test_pd_extent_cold_and_seal(sdk, monkeypatch, confirm, identity):
    if os.getenv("HISPARSE_PD_CONFIG"):
        pytest.skip("use extent_pages in the live configuration")
    monkeypatch.setenv("HISPARSE_PRIVATE_DATA_RECEIPT", "0")
    monkeypatch.setenv("HISPARSE_DECODE_IDENTITY", str(int(identity)))
    _cold_and_seal(sdk, monkeypatch, 16, confirm=confirm)


def test_pd_extent_first_read_each_parent(sdk, monkeypatch):
    if os.getenv("HISPARSE_PD_CONFIG"):
        pytest.skip("use HISPARSE_PD_COLD_KIND=parent")
    _cold_and_seal(sdk, monkeypatch, 3, "parent")


def _cold_and_seal(
    sdk, monkeypatch, extent_pages, cold_kind="page", *, confirm=None, worker_only=False
):
    """Touch each logical history page once and read each newly sealed page."""
    config = os.getenv("HISPARSE_PD_CONFIG")
    device = torch.device(os.getenv("HISPARSE_TEST_DEVICE", "cpu"))
    if confirm is not None:
        monkeypatch.setenv("HISPARSE_CONFIRM_CREATED", str(int(confirm)))
        monkeypatch.setenv("HISPARSE_SEAL_BORROW", str(int(confirm)))
        transport = ConfirmedTransport()
    else:
        transport = Transport()
    ticket = uuid4().hex
    rows, pages, steps = 64, 128, 128
    if config:
        settings = json.loads(Path(config).read_text())
        cold_kind = os.getenv("HISPARSE_PD_COLD_KIND", "page")
        extent_pages = settings.get("extent_pages", 1)
        if (
            cold_kind == "parent"
            and settings["window_bytes"] < extent_pages * rows * 584
        ):
            raise ValueError("parent sweep needs a full extent in the write window")
    if cold_kind not in ("page", "parent") or not 1 <= extent_pages <= 128:
        raise ValueError(
            "cold tests require page or parent and 1..128 pages per extent"
        )
    if cold_kind == "parent":
        pages *= extent_pages
    blocks = pages + steps // rows + 1
    length = pages * rows
    if not config:
        monkeypatch.setenv("HISPARSE_READ_POLICY", "exact")
        monkeypatch.setenv("HISPARSE_SCOPED_READS", "1")
        monkeypatch.setenv("HISPARSE_MERGE_TAILS", "1")
        monkeypatch.setenv("HISPARSE_PRIVATE_TAIL_BYTES", "1048576")
        monkeypatch.setenv("HISPARSE_ASYNC_SEAL_DEPTH", "2")
    layout = PrefixLayout(
        (0, rows, ("kv",)),
        (1, rows, ("idx",)),
        ticket,
        pd=True,
        cache_prefixes=False,
    )
    with ExitStack() as stack:

        def worker(decode):
            if config:
                params = json.loads(Path(config).read_text())
                params.update(profile=True, namespace=ticket)
                if not decode:
                    params["native_commit_bind"] = False
                store = open_store(params, require_prefix_candidate=True)
            else:
                store = sdk.HiSparseStore(
                    transport,
                    8 << 20,
                    profile=True,
                    integrity_mode="standard",
                    native_read_mode="client",
                    native_read_trusted=True,
                    native_read_prebind="all",
                    native_commit_bind=decode,
                    extent_pages=extent_pages,
                )
            tx = PageTransfer(store, profile=True)
            source = SourceLayer(tx, rows, 584, blocks)
            index = torch.zeros((blocks, rows, 132), dtype=torch.uint8, device=device)
            stack.callback(store.release_native_reads)
            stack.callback(source.close)
            return PrefixWorker(layout, tx, {"kv": source}, {"idx": index}, blocks)

        p, d = worker(False), worker(True)
        ids = tuple(range(1, pages + 1))
        index_ids = torch.arange(pages, device=device).remainder(251).to(torch.uint8)
        p.indexers["idx"][1 : pages + 1, 0, 0] = index_ids
        values = (
            torch.arange(length + steps, device=device).remainder(251).to(torch.uint8)
        )
        data = values[:, None].expand(-1, 584).contiguous().view(-1, rows, 584)
        if device.type == "cuda":
            torch.accelerator.synchronize(device)
        start = perf_counter_ns()
        p.sources["kv"].mirror(data, [(0, rows, length)])
        mirrored = perf_counter_ns()
        history = p.sources["kv"].pages
        parents = {
            getattr(page.ref, "parent", page.ref).key for page in history.values()
        }
        width = p.sources["kv"].extent_pages
        assert len(parents) == (pages + width - 1) // width
        if worker_only:
            digest = hashlib.sha256(np.arange(length, dtype="<u4")).hexdigest()
            snapshot = RequestSnapshot(ticket, 1, length, digest, True)
        else:
            snapshot = RequestSnapshot.parse(
                layout,
                request(
                    "P", length, {"hisparse_pd": {"mode": "publish", "ticket": ticket}}
                ),
            )
        p.pending = (snapshot.plan(layout, "P", (ids, ids)),)
        publishing = perf_counter_ns()
        p.flush()
        published = perf_counter_ns()
        p.sources["kv"].close()
        decoder = (
            replace(snapshot, publish=False)
            if worker_only
            else RequestSnapshot.parse(
                layout, request("D", length + 1, snapshot.receipt())
            )
        )
        dest = ids[::-1]
        accepting = perf_counter_ns()
        d.load({"D": decoder.plan(layout, "D", (dest, dest))})
        assert d.drain() == ({"D"}, set())
        accepted = perf_counter_ns()
        assert torch.equal(d.indexers["idx"][1 : pages + 1, 0, 0], index_ids.flip(0))
        admission_sdk = d.transfer.store.profile_snapshot()
        p.clean_handoffs()
        assert not p.pd_tickets
        layer = d.sources["kv"]
        store = d.transfer.store
        before = store.native_read_stats()
        transport.unbound.clear()
        transport.intervals.clear()
        hot = torch.zeros((1, rows, 584), dtype=torch.uint8, device=device)
        for i in range(steps):
            q = (i * 37) % steps
            if cold_kind == "parent":
                q = q * extent_pages + i % extent_pages
            source = dest[q] * rows + i % rows
            latest = length + rows + i
            layer.mirror(data, [(length + i, latest, 1)])
            if (i + 1) % rows == 0:
                layer.guard.poll_seals(drain=True)
            plan = [(source, 0), (latest, 1)]
            if i:
                plan.append((dest[0] * rows, 2))
            layer.gather(hot, np.asarray(plan, dtype=np.int64))
            if i:
                assert torch.equal(hot[0, 2], data[0, 0])
            assert torch.equal(hot[0, 0], data[q, i % rows])
            assert torch.equal(hot[0, 1], data[pages + i // rows, i % rows])
        after = store.native_read_stats()
        layer.close()
        if os.getenv("HISPARSE_NATIVE_INDEX") == "required":
            stats = store.profile_snapshot()
            assert stats.get("read_index_batches", 0) == steps
            assert not stats.get("read_index_declines", 0)
            if d.transfer.merge_tails:
                remote_rows = steps + (steps - 1) + steps // rows
                assert stats["read_index_bytes"] == remote_rows * 584
        if not config:
            assert len(transport.intervals) == steps
            assert sum(len(batch) for _, batch in transport.intervals) == 2 * steps + 1
            assert set(transport.prepared) == parents and len(
                transport.prepared
            ) == len(parents)
            assert len(transport.committed) == steps // rows
            assert not transport.unbound and not transport.grants
            if confirm is not None:
                prefill = p.transfer.store.profile_snapshot()
                expected = length * (584 + 132)
                if confirm:
                    identity = os.getenv("HISPARSE_DECODE_IDENTITY") == "1"
                    assert prefill["write_data_created_bytes"] == expected
                    assert prefill.get("write_confirm_bytes", 0) == 0
                    assert not prefill.get("write_decode_identity_keys", 0)
                    decode = store.profile_snapshot()
                    assert decode["write_data_created_bytes"] == steps * 584
                    assert decode.get("write_decode_identity_keys", 0) == (
                        steps // rows if identity else 0
                    )
                    assert d.transfer.stats()["seal_borrowed_bytes"] == steps * 584
                else:
                    assert prefill["write_confirm_bytes"] == expected
                    assert d.transfer.stats()["seal_copy_bytes"] == steps * 584
        else:
            released = store.native_read_stats()
            print(
                json.dumps(
                    {
                        "mode": store.native_read_mode,
                        "entry": "worker_snapshot" if worker_only else "request",
                        "cold_kind": cold_kind,
                        "logical_pages": pages,
                        "extent_pages": width,
                        "request_index_format": p.transfer.store.request_index_format,
                        "mirror_ns": mirrored - start,
                        "publish_pd_snapshot_ns": published - publishing,
                        "accept_pd_snapshot_ns": accepted - accepting,
                        "prefill_sdk": p.transfer.store.profile_snapshot(),
                        "prefill_transfer": p.transfer.stats(),
                        "decode_transfer": d.transfer.stats(),
                        "admission_sdk": admission_sdk,
                        "history_objects": len(parents),
                        "admitted": before,
                        "decoded": after,
                        "released": released,
                        "sdk": store.profile_snapshot(),
                    }
                )
            )
            if store.native_read_prebind == "all":
                assert released["grant_sets"] == 0
                assert store.profile_snapshot()["read_prebind_keys"] == len(parents)
                if store.native_commit_bind and d.transfer.tail_pool is not None:
                    assert after["commit_bind_installed"] == steps // rows
                    for name in ("binds", "rpc_calls"):
                        assert after.get(name, 0) == before.get(name, 0), name


@pytest.mark.parametrize("mode", ["worker", "client"])
def test_extent_transfers_parent_once_and_reads_slice_offsets(sdk, mode, monkeypatch):
    monkeypatch.setenv("HISPARSE_READ_POLICY", "exact")
    pair = Pair(sdk, mode=mode, native_read_prebind="all", extent_pages=3)
    refs = [pair.p.sources["kv"].pages[i].ref for i in range(1, 5)]
    parent = refs[0].parent
    assert [ref.parent for ref in refs[:3]] == [parent] * 3
    assert [ref.offset for ref in refs[:3]] == [0, 64, 128]
    assert isinstance(refs[3], sdk.ObjectRef)
    receipt = pair.publish()
    source = pair.d.sources["kv"]
    source.mirror(pair.kv, [(0, 44, 4)])
    pair.d.indexers["idx"][15].fill_(19)
    assert pair.load(receipt, computed=4) == ({"D"}, set())
    assert pair.ds.prepared == [refs[3].key, parent.key]
    assert source.pages[12].ref == refs[1]
    assert source.pages[13].ref == refs[2]
    assert torch.all(pair.d.indexers["idx"][15:18] == 19)
    pair.ds.intervals.clear()
    pair.ds.unbound.clear()
    hot = torch.zeros_like(pair.kv)
    source.gather(hot, [(49, 0), (54, 1)])
    assert torch.equal(hot[0, :2], pair.kv.view(-1, 16)[[5, 10]])
    assert sorted(x for _, batch in pair.ds.intervals for x in batch) == [
        (parent.key, 80, 16),
        (parent.key, 160, 16),
    ]
    assert not pair.ds.unbound
    source.clone([(12, 23)])
    source.mirror(pair.kv, [(1, 48, 1)])
    source.gather(hot, [(48, 0), (92, 1)])
    assert torch.equal(hot[0, :2], pair.kv.view(-1, 16)[[1, 4]])
    source.close()
    pair.p.clean_handoffs()
    assert parent.key not in pair.ds.objects
    assert not pair.ds.grants and not any(pair.ds.refcounts.values())


def test_extent_isolation_across_scheduler_requests_and_cow(sdk):
    from vllm.v1.hisparse.external_source import PageSourcePool
    from vllm.v1.hisparse.types import HiSparseRowMirror

    transport = Transport()
    store = sdk.HiSparseStore(transport, 1 << 20, extent_pages=8)
    pool = PageSourcePool(PageTransfer(store), SimpleNamespace())
    layer = pool.bind_layer(torch.zeros((32, 4, 16), dtype=torch.uint8))
    data = torch.arange(256, dtype=torch.uint8).view(4, 4, 16)
    pool.set_mirror_requests(
        {
            "a": (HiSparseRowMirror((0,), 4, 8),),
            "b": (HiSparseRowMirror((8,), 12, 8),),
        }
    )
    with pytest.raises(ValueError, match="Different resident rows"):
        layer.mirror(data, [(0, 4, 16), (1, 4, 1)])
    assert not layer.pages
    layer.mirror(data, [(0, 4, 16), (0, 4, 1)])
    a, b = layer.pages[1].ref.parent, layer.pages[3].ref.parent
    assert a != b and a.size == b.size == 128
    layer.clone([(1, 9)])
    layer.release(1)
    layer.release(2)
    assert a.key in transport.objects
    layer.release(9)
    assert a.key not in transport.objects and b.key in transport.objects
    layer.close()
    pool.close()
    assert b.key not in transport.objects


def test_extent_failure_does_not_publish_an_incomplete_group(sdk, monkeypatch):
    pair = Pair(sdk, extent_pages=2, length=16)
    source = pair.p.sources["kv"]
    old = source.pages.copy()
    original = PageTransfer.write_extent
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("second extent")
        return original(*args, **kwargs)

    monkeypatch.setattr(PageTransfer, "write_extent", fail)
    with pytest.raises(OSError, match="second extent"):
        source.mirror(pair.kv, [(0, 20, 16)])
    assert source.pages == old
    source.close()
    assert not any(pair.ds.refcounts.values())


@pytest.mark.parametrize("public", [False, True])
def test_extent_publication_never_exports_neighboring_slices(sdk, public):
    pair = Pair(sdk, cache=public, extent_pages=3)
    source = pair.p.sources["kv"]
    parent = source.pages[1].ref.parent
    if not public:
        source.mirror(pair.kv, [(4, 8, 4)])
    receipt = pair.publish()
    assert parent.key not in pair.ds.objects
    assert pair.load(receipt) == ({"D"}, set())
    pair.p.clean_handoffs()
    source = pair.d.sources["kv"]
    assert all(isinstance(source.pages[i].ref, sdk.ObjectRef) for i in (11, 12, 13))
    hot = torch.zeros_like(pair.kv)
    source.gather(hot, [(44, 0), (48, 1), (52, 2)])
    assert torch.equal(hot[0, :3], pair.kv[:3, 0])
    source.close()
    assert not any(pair.ds.refcounts.values())
