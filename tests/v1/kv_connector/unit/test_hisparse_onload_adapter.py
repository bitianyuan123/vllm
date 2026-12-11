# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Developer tests for the pooled HiSparse adapter. They run without torch or a GPU:

    python3 vllm/tests/v1/kv_connector/unit/test_hisparse_onload_adapter.py
"""
from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path

import numpy as np

VLLM_ROOT = Path(__file__).resolve().parents[4]
DATASYSTEM_PYTHON = VLLM_ROOT.parent / "yuanrong-datasystem" / "python"
sys.path.insert(0, str(DATASYSTEM_PYTHON))


def _import(name: str):
    """Imports an adapter module without importing the vLLM package (which needs torch)."""
    try:
        import yr.datasystem  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "yr.datasystem._build_features":
            raise
        features = types.ModuleType("yr.datasystem._build_features")
        features.STREAM_EXPORTS = []
        sys.modules["yr.datasystem._build_features"] = features
    for package, path in (("vllm", VLLM_ROOT / "vllm"), ("vllm.v1", VLLM_ROOT / "vllm" / "v1"),
                          ("vllm.v1.hisparse", VLLM_ROOT / "vllm" / "v1" / "hisparse")):
        if package not in sys.modules:
            module = types.ModuleType(package)
            module.__path__ = [str(path)]
            sys.modules[package] = module
    return importlib.import_module(name)


residency = _import("vllm.v1.hisparse.onload.residency")
prefix = _import("vllm.v1.hisparse.onload.prefix")
writeback = _import("vllm.v1.hisparse.onload.writeback")
layer = _import("vllm.v1.hisparse.onload.layer")
keys = _import("vllm.v1.hisparse.onload.keys")
pooled_store = _import("vllm.v1.hisparse.onload.pooled_store")

from yr.datasystem.hisparse_onload.contract import (  # noqa: E402
    AckLevel, Locality, RowLayout, ShardRef, Status,
)
from yr.datasystem.hisparse_onload.native_backend import NativeBackend, digest_bytes  # noqa: E402

PAGE_TOKENS = 2
ROW_BYTES = 2
HOT_SLOTS = 16
GEOMETRY = residency.HotGeometry(PAGE_TOKENS, HOT_SLOTS, 8, 8)


def put_page(backend, key: str, data: bytes, shared: bool = True):
    payload = np.frombuffer(data, dtype=np.uint8).copy()
    writer = writeback.PageWriter(backend, "model-a")
    receipt = writer.write_shard(key, key, payload, shared, AckLevel.OWNER, 1)
    writer.publish(key, PAGE_TOKENS, [ShardRef(key, receipt.content_version, payload.size, digest_bytes(payload))],
                   AckLevel.OWNER)
    return payload


class FakeWorker:
    """The calls the DataSystem source makes to a worker, with the pages held in memory."""

    def __init__(self, pages):
        self.pages = dict(pages)
        self.reads = 0

    def exist(self, keys):
        return [key in self.pages for key in keys]

    def get_read_only_buffers(self, keys, timeout_ms=0):
        self.reads += 1
        return [None if key not in self.pages else _Buffer(self.pages[key]) for key in keys]


class _Buffer:
    def __init__(self, data):
        self.data = data

    def immutable_data(self):
        return memoryview(self.data)


class ResidencyTests(unittest.TestCase):
    def state(self, requests: int = 1):
        return residency.ResidencyState.create(requests, HOT_SLOTS, 64)

    def test_hot_hits_survive_and_remote_rows_wait_for_their_bytes(self):
        state = self.state()
        state.identity[0, 2] = 0
        state.slot_of_pos[0, 0] = 2
        state.lru[0, 2] = 1
        top_k = np.array([[3, 0, 3, -1]])
        source_block = np.array([[0, 1]])
        plan = residency.resolve_layer(epoch=1, top_k=top_k, state=state, source_block=source_block,
                                       readable_pages=np.array([0]), hot_row_base=np.zeros(1, dtype=np.int64),
                                       geometry=GEOMETRY)
        self.assertEqual(plan.status, Status.OK)
        self.assertEqual(plan.attn_idx.tolist(), [[-1, 2, -1, -1]])
        rows = plan.transfer_rows
        self.assertEqual(plan.src_row[rows].tolist(), [3])
        self.assertTrue(plan.local[rows].tolist() == [False])
        self.assertEqual(plan.pos_j.tolist(), [0, 2])
        self.assertFalse(plan.all_rows_done())
        self.assertFalse((plan.attn_idx == -1).all())

    def test_same_step_completion_restores_the_original_selection_order(self):
        state = self.state()
        state.lru[0, :] = 1
        state.lru[0, 7] = -1
        state.lru[0, 2] = 0
        top_k = np.array([[3, 0, 3, -1]])
        source_block = np.array([[0, 1]])
        plan = residency.resolve_layer(epoch=1, top_k=top_k, state=state, source_block=source_block,
                                       readable_pages=np.array([0, 1]), hot_row_base=np.zeros(1, dtype=np.int64),
                                       geometry=GEOMETRY)
        rows = plan.transfer_rows
        self.assertEqual(plan.src_row[rows].tolist(), [3, 0])
        residency.mark_done(plan, rows)
        attn = residency.publish_layer(plan, state, np.zeros(1, dtype=np.int64), GEOMETRY)
        self.assertEqual(attn.tolist(), [[7, 2, 7, -1]])
        self.assertEqual(state.identity[0, plan.slot[rows]].tolist(), [3, 0])

    def test_failure_invalidates_only_slots_that_may_hold_partial_rows(self):
        state = self.state()
        state.identity[0, 5] = 9
        state.slot_of_pos[0, 9] = 5
        top_k = np.array([[1, 9]])
        source_block = np.array([[0]])
        plan = residency.resolve_layer(epoch=1, top_k=top_k, state=state, source_block=source_block,
                                       readable_pages=np.array([0]), hot_row_base=np.zeros(1, dtype=np.int64),
                                       geometry=GEOMETRY)
        rows = plan.transfer_rows
        residency.mark_attempted(plan, rows[:1])
        residency.abort_layer(plan, state)
        self.assertEqual(state.identity[0, plan.slot[rows[0]]], -1)
        self.assertEqual(state.identity[0, 5], 9)
        self.assertEqual(state.slot_of_pos[0, 9], 5)

    def test_missing_page_is_reported_and_padding_is_ignored(self):
        state = self.state(2)
        top_k = np.array([[0, -1], [0, 0]])
        source_block = np.array([[-1], [0]])
        plan = residency.resolve_layer(epoch=1, top_k=top_k, state=state, source_block=source_block,
                                       readable_pages=np.array([0]), hot_row_base=np.zeros(2, dtype=np.int64),
                                       geometry=GEOMETRY)
        self.assertEqual(plan.status, Status.NOT_FOUND)
        self.assertEqual(plan.missing.sum(), 1)
        self.assertEqual(plan.pos_j.tolist(), [0, 0, 1])

    def test_hot_capacity_is_bounded(self):
        state = self.state()
        top_k = np.arange(HOT_SLOTS + 1, dtype=np.int64).reshape(1, -1)
        source_block = np.arange(HOT_SLOTS + 1, dtype=np.int64).reshape(1, -1)
        plan = residency.resolve_layer(epoch=1, top_k=top_k, state=state, source_block=source_block,
                                       readable_pages=np.array([0]), hot_row_base=np.zeros(1, dtype=np.int64),
                                       geometry=GEOMETRY)
        self.assertEqual(plan.status, Status.NO_CAPACITY)
        self.assertLessEqual(plan.transfer_rows.size, HOT_SLOTS)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.backend = NativeBackend(budget_bytes=1 << 16)
        self.directory = layer.PageDirectory()

    def tearDown(self):
        self.backend.close()

    def test_prefix_stops_at_the_first_unpublished_page(self):
        chains = [keys.chain_digest([page]) for page in range(3)]
        page_keys = [keys.page_key("model-a", keys.SHARED, chain) for chain in chains]
        for key in page_keys[:2]:
            put_page(self.backend, key, bytes(range(4)))
        match = prefix.match_prefix(self.backend, page_keys + ["model-a.p.absent"], 7, PAGE_TOKENS)
        self.assertEqual(match.page_keys, page_keys[:2])
        self.assertEqual(match.truncated_at, 2)
        self.assertEqual(match.reusable_tokens, 4)
        self.assertTrue(all(keys.is_legal(key) for key in match.page_keys))
        prefix.release_prefix(self.backend, match, 1)
        self.assertEqual(len(match.logical_refs), 1)

    def test_layer_moves_local_and_remote_rows_in_one_step(self):
        page_a = keys.page_key("model-a", keys.SHARED, "a")
        page_b = keys.page_key("model-a", keys.SHARED, "b")
        put_page(self.backend, page_a, bytes([0x10, 0x11, 0x12, 0x13]))
        put_page(self.backend, page_b, bytes([0x20, 0x21, 0x22, 0x23]))
        self.backend.evict(page_b)
        self.directory.register(0, page_a, 1)
        self.directory.register(1, page_b, 1)
        state = residency.ResidencyState.create(1, HOT_SLOTS, 64)
        state.lru[0, :] = 1
        state.lru[0, 7] = -1
        state.lru[0, 2] = 0
        hot = np.full(HOT_SLOTS * ROW_BYTES, 0xEE, dtype=np.uint8)
        adapter = layer.OnloadLayer(self.backend, self.directory, RowLayout.linear(PAGE_TOKENS, ROW_BYTES), GEOMETRY)
        plan = adapter.plan(1, np.array([[3, 0, 3, -1]]), state, np.array([[0, 1]]), np.zeros(1, dtype=np.int64))
        self.assertEqual(plan.status, Status.OK)
        self.assertEqual(plan.pending_rows().size, 1)
        self.assertEqual(adapter.execute(plan, state, np.zeros(1, dtype=np.int64), hot, HOT_SLOTS), Status.OK)
        attn = residency.publish_layer(plan, state, np.zeros(1, dtype=np.int64), GEOMETRY)
        self.assertEqual(attn.tolist(), [[7, 2, 7, -1]])
        np.testing.assert_array_equal(hot[14:16], [0x22, 0x23])
        np.testing.assert_array_equal(hot[4:6], [0x10, 0x11])
        self.assertEqual(hot[0], 0xEE)

    def test_private_tail_advances_only_for_accepted_rows(self):
        page = keys.page_key("model-a", keys.PRIVATE, "tail")
        writer = writeback.PageWriter(self.backend, "model-a")
        tail = writeback.PrivateTail(writer, page + ".L0", page, PAGE_TOKENS, 1)
        self.assertEqual(tail.accept(np.array([1, 2], dtype=np.uint8), ROW_BYTES, True), 1)
        self.assertEqual(tail.accept(np.array([3, 4], dtype=np.uint8), ROW_BYTES, False), 1)
        self.assertEqual(tail.accept(np.array([5, 6], dtype=np.uint8), ROW_BYTES, True), 2)
        receipt = tail.seal()
        self.assertEqual(receipt.state.value, 0)
        self.assertEqual(self.backend.resolve([page + ".L0"])[0].locality, Locality.LOCAL)
        self.assertEqual(self.backend.resolve([page])[0].manifest_version, -1)


class PooledStoreTests(unittest.TestCase):
    """The gather behind both host-pool reads: compact pairs, a masked plan and padded destinations."""

    CACHE = 0x1000
    HOT_ROWS = 8

    def setUp(self):
        self.backend = NativeBackend(budget_bytes=1 << 16)
        self.store = pooled_store.PooledPageStore(self.backend)
        self.layout = RowLayout.linear(PAGE_TOKENS, ROW_BYTES)
        self.hot = np.full(self.HOT_ROWS * ROW_BYTES, 0xEE, dtype=np.uint8)

    def tearDown(self):
        self.backend.close()

    def deliver(self, pairs, block_stride=PAGE_TOKENS * ROW_BYTES):
        dst_layout = pooled_store.strided_layout(PAGE_TOKENS, ROW_BYTES, block_stride)
        return self.store.deliver(self.CACHE, pairs, self.layout, self.hot, dst_layout, self.HOT_ROWS, self.zero)

    def zero(self, rows):
        self.hot.reshape(self.HOT_ROWS, ROW_BYTES)[rows, :] = 0

    def bind(self, page, logical, data):
        key = keys.page_key("model-a", keys.SHARED, page)
        put_page(self.backend, key, data)
        self.store.bind_page(self.CACHE, logical, key, 1)
        return key

    def test_compact_gather_reads_bound_pages_and_zero_fills_the_rest(self):
        self.bind("pooled-a", 5, bytes([0x10, 0x11, 0x12, 0x13]))
        source = np.array([[10, 11, 0, 3]], dtype=np.int32)
        target = np.array([[1, 6, 0, 2]], dtype=np.int32)
        pairs = pooled_store.compact_pairs(source, target, np.array([3]))
        self.assertEqual(pairs.tolist(), [[10, 1], [11, 6], [0, 0]])
        self.assertEqual(self.deliver(pairs), Status.OK)
        rows = self.hot.reshape(self.HOT_ROWS, ROW_BYTES)
        np.testing.assert_array_equal(rows[1], [0x10, 0x11])
        np.testing.assert_array_equal(rows[6], [0x12, 0x13])
        np.testing.assert_array_equal(rows[0], [0, 0])
        np.testing.assert_array_equal(rows[2], [0xEE, 0xEE])

    def test_remote_page_is_fetched_once_and_rows_land_in_padded_blocks(self):
        key = self.bind("pooled-b", 1, bytes([0x20, 0x21, 0x22, 0x23]))
        self.backend.evict(key)
        self.assertEqual(self.backend.locality(key), Locality.REMOTE)
        padded = 2 * PAGE_TOKENS * ROW_BYTES
        self.assertEqual(self.deliver(np.array([[3, 3], [2, 0]]), padded), Status.OK)
        self.assertEqual(self.backend.locality(key), Locality.LOCAL)
        np.testing.assert_array_equal(self.hot[0:2], [0x20, 0x21])
        np.testing.assert_array_equal(self.hot[padded + ROW_BYTES:padded + 2 * ROW_BYTES], [0x22, 0x23])
        self.assertEqual(self.hot[padded - 1], 0xEE)

    def test_pending_page_waits_for_its_transfer(self):
        key = self.bind("pooled-c", 0, bytes([0x30, 0x31, 0x32, 0x33]))
        self.backend.evict(key)
        self.backend.defer_transfers(True)
        pairs = pooled_store.masked_pairs(np.array([0, 1]), np.array([4, 5]), np.array([1, 1]))
        self.assertEqual(self.deliver(pairs), Status.PENDING)
        self.store.fetch = lambda refs: [self.backend.finish_transfer(ref.key, ref.content_version) for ref in refs]
        self.assertEqual(self.deliver(pairs), Status.OK)
        np.testing.assert_array_equal(self.hot[4 * ROW_BYTES:6 * ROW_BYTES], [0x30, 0x31, 0x32, 0x33])

    def test_failed_fetch_stops_the_step_before_any_row_moves(self):
        self.store.bind_page(self.CACHE, 2, "model-a.p.absent", 1)
        pairs = pooled_store.masked_pairs(np.array([4, 7]), np.array([0, 7]), np.array([1, 0]))
        self.assertEqual(pairs.tolist(), [[4, 0]])
        self.assertEqual(self.deliver(pairs), Status.NOT_FOUND)
        self.assertEqual(self.hot.min(), 0xEE)

    def test_page_held_only_by_the_worker_is_registered_and_delivered(self):
        from yr.datasystem.hisparse_onload.datasystem_source import DataSystemSource

        key = keys.page_key("model-a", keys.SHARED, "worker")
        worker = FakeWorker({key: bytes([0x40, 0x41, 0x42, 0x43])})
        self.store.fetch = DataSystemSource(self.backend, worker)
        self.store.bind_page(self.CACHE, 3, key, 1)
        pairs = pooled_store.masked_pairs(np.array([6, 7]), np.array([1, 2]), np.array([1, 1]))
        self.assertEqual(self.deliver(pairs), Status.OK)
        np.testing.assert_array_equal(self.hot[ROW_BYTES:3 * ROW_BYTES], [0x40, 0x41, 0x42, 0x43])
        self.assertEqual((worker.reads, self.backend.locality(key)), (1, Locality.LOCAL))

    def test_rows_written_through_the_ingestor_are_gathered_by_their_layer(self):
        """The write path and the read path meet in one directory: what a step appends, the next step gathers."""
        from yr.datasystem.hisparse_onload.page_directory import PageDirectory, shard_key
        from yr.datasystem.hisparse_onload.page_ingest import PageIngestor

        directory = self.store.directories.setdefault(self.CACHE, PageDirectory())
        ingestor = PageIngestor(self.backend, directory, PAGE_TOKENS, ROW_BYTES)
        self.assertEqual(ingestor.append(1, b"\x0a", 0, 0, np.array([0x30, 0x31], dtype=np.uint8)), Status.OK)
        self.assertEqual(ingestor.append(1, b"\x0a", 0, 1, np.array([0x32, 0x33], dtype=np.uint8)), Status.OK)
        self.assertEqual(directory.reference(1).key, shard_key(b"\x0a", 0))
        self.assertEqual(self.deliver(np.array([[2, 5], [3, 6]])), Status.OK)
        rows = self.hot.reshape(self.HOT_ROWS, ROW_BYTES)
        np.testing.assert_array_equal(rows[5], [0x30, 0x31])
        np.testing.assert_array_equal(rows[6], [0x32, 0x33])
        self.assertEqual(ingestor.append(1, b"\x0a", 0, 0, np.array([0xEE, 0xEE], dtype=np.uint8)), Status.CONFLICT)
        self.assertEqual(self.deliver(np.array([[2, 0]])), Status.OK)
        np.testing.assert_array_equal(rows[0], [0x30, 0x31])

    def test_pages_that_do_not_fit_the_window_arrive_in_waves(self):
        backend = NativeBackend(budget_bytes=256)
        try:
            store = pooled_store.PooledPageStore(backend, byte_budget=256)
            layout = RowLayout.linear(2, 50)
            hot = np.full(4 * 50, 0xEE, dtype=np.uint8)
            pairs = np.arange(8, dtype=np.int64).reshape(4, 2)
            for page in range(4):
                key = keys.page_key("model-a", keys.SHARED, f"wave-{page}")
                put_page(backend, key, bytes([page + 1]) * 100)
                backend.evict(key)
                store.bind_page(self.CACHE, page, key, 1)
            pairs[:, 1] = np.arange(4)
            status = store.deliver(self.CACHE, pairs, layout, hot, layout, 4, None)
            self.assertEqual(status, Status.OK)
            self.assertEqual(backend.local_bytes(), 200)
            for page in range(4):
                np.testing.assert_array_equal(hot[page * 50:(page + 1) * 50], [page + 1] * 50)
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
