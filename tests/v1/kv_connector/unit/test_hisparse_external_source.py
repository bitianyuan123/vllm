# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic HiSparse worker tests for CPU or a DataSystem-connected GPU."""

import json
import os
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import torch

from vllm.v1.hisparse.external_prefix import (
    PrefixLayout,
    PrefixPage,
    PrefixScheduler,
    PrefixWorker,
)
from vllm.v1.hisparse.external_source import SourceLayer


class TestExternalSource(unittest.TestCase):
    def setUp(self):
        config = os.environ.get("HISPARSE_DS_CONFIG")
        try:
            from hisparse_onload import PageTransfer, open_store
        except ImportError as exc:
            if config:
                raise
            self.skipTest(str(exc))

        if config:
            settings = json.loads(Path(config).read_text())
            self.connect = lambda: open_store(settings)
        else:
            try:
                from hisparse_onload.testing import NativeKVFixture, fixture_store
            except ImportError as exc:
                self.skipTest(str(exc))
            client = NativeKVFixture()
            self.connect = lambda: fixture_store(64 << 10, client=client)
        self.transfer = PageTransfer(self.connect())
        self.device = torch.device(os.environ.get("HISPARSE_TEST_DEVICE", "cpu"))

    def layer(self, transfer=None):
        source = SourceLayer(
            transfer or self.transfer, page_rows=4, row_bytes=16, num_pages=16
        )
        self.addCleanup(source.close)
        return source

    def test_mapped_resolver_uses_current_table_across_cow_release_and_rebind(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.mapped_history import MappedHistoryPool
        from hisparse_onload.testing import fixture_store

        from vllm.v1.hisparse.external_source import PageSourcePool
        from vllm.v1.hisparse.plan_export import HostPlanExporter, MissRows

        mapping = MappedHistoryPool(device="cpu", budget_bytes=1 << 17)
        tx = PageTransfer(fixture_store(1 << 18), profile=True)
        pool = PageSourcePool(tx, HostPlanExporter(), mapped_pool=mapping, graph=True)
        self.addCleanup(pool.close)
        source = pool.bind_layer(
            torch.empty((16, 4, 16), dtype=torch.uint8, device="meta")
        )
        self.addCleanup(source.close)
        data = torch.arange(8 * 16, dtype=torch.uint8).view(2, 4, 16)
        source.mirror(data, [(0, 4, 4), (4, 8, 1)])
        source.clone([(1, 3)])
        source.prepare_device()
        self.assertEqual(mapping.stats()["mapped_history_leases"], 2)
        raw = torch.full((4, 5, 16), 255, dtype=torch.uint8)
        dest = raw[:, :4]
        plan = MissRows.bind(torch.full((2, 5), -1, dtype=torch.int32))
        plan.source[:] = torch.tensor([[4, 8], [12, 9]])
        plan.destination[:] = torch.tensor([[4, 7], [0, 1]])
        plan.counts[:] = torch.tensor([2, 1])
        for _ in range(2):
            self.assertTrue(source.gather_device(dest, plan))
            self.assertTrue(torch.equal(dest[1, 0], data[0, 0]))
            self.assertTrue(torch.equal(dest[1, 3], data[1, 0]))
            self.assertTrue(torch.equal(dest[0, 0], data[0, 0]))
        plan.destination[0, 1] = 4
        with self.assertRaisesRegex(ValueError, "same hot slot"):
            source.gather_device(dest, plan)
        plan.destination[0, 1] = 7
        plan.counts[1] = 2
        with self.assertRaisesRegex(ValueError, "unwritten"):
            source.gather_device(dest, plan)
        source.mirror(data, [(5, 9, 1), (7, 12, 1)])
        source.prepare_device()
        source.gather_device(dest, plan)
        self.assertTrue(torch.equal(dest[0, 0], data[1, 3]))
        self.assertTrue(torch.equal(dest[0, 1], data[1, 1]))
        self.assertTrue(torch.equal(dest[1, 0], data[0, 0]))
        self.assertTrue((raw[:, 4] == 255).all())
        source.release(1)
        with self.assertRaisesRegex(ValueError, "unwritten"):
            source.gather_device(dest, plan)
        source.mirror(data, [(2, 4, 1)])
        source.gather_device(dest, plan)
        self.assertTrue(torch.equal(dest[1, 0], data[0, 2]))
        plan.counts.fill_(0)
        dest.fill_(255)
        source.gather_device(dest, plan)
        self.assertTrue((dest == 255).all())
        self.assertEqual(pool.stats()["resolver"]["device_plans"], 5)
        self.assertNotIn("packed_plans", pool.stats()["resolver"])
        source.close()
        self.assertEqual(tx.store.window_used, 0)
        self.assertEqual(pool.stats()["mapped_history_leases"], 0)
        self.assertEqual(pool.stats()["mapped_history_registered_bytes"], 0)

    def test_mapped_batch_retirement_reuses_one_fence_and_drains_on_pressure(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.mapped_history import MappedHistoryPool
        from hisparse_onload.testing import fixture_store

        from vllm.v1.hisparse.external_source import PageSourcePool
        from vllm.v1.hisparse.plan_export import HostPlanExporter

        mapping = MappedHistoryPool(device="cpu", budget_bytes=1 << 17)
        tx = PageTransfer(fixture_store(1 << 18))
        pool = PageSourcePool(tx, HostPlanExporter(), mapped_pool=mapping)
        self.addCleanup(pool.close)
        layout = torch.empty((16, 4, 16), dtype=torch.uint8, device="meta")
        with self.assertRaisesRegex(ValueError, "write page"):
            pool.bind_layer(
                torch.empty((1, 4, 65536), dtype=torch.uint8, device="meta")
            )
        source = pool.bind_layer(layout)
        self.addCleanup(source.close)
        payload = torch.zeros((8, 4, 16), dtype=torch.uint8)
        source.mirror(payload, [(0, 4, 32)])
        source.prepare_device()
        reader = source.device_reader
        stream = reader.stream = Mock()
        event = stream.record_event.return_value
        event.query.side_effect = [False, True]
        source.mirror(payload, [(0, 4, 32)])
        self.assertEqual(len(source.retired), 8)
        stream.record_event.assert_called_once()
        source.retry_releases()
        self.assertFalse(source.retired)
        self.assertEqual(event.query.call_count, 2)
        self.assertEqual(mapping.stats()["mapped_history_leases"], 0)
        source.prepare_device()
        reader.last_use = None
        fence = stream.record_event.return_value = Mock()
        fence.query.return_value = False
        source.mirror(payload, [(0, 4, 32)])
        other = pool.bind_layer(layout)
        self.addCleanup(other.close)
        other.mirror(payload, [(0, 4, 4)])
        original = mapping.bind_addresses

        def bind(store, refs):
            if source.retired:
                raise BufferError("mapping budget exceeded")
            return original(store, refs)

        with patch.object(mapping, "bind_addresses", side_effect=bind) as acquire:
            other.prepare_device()
        self.assertEqual(acquire.call_count, 2)
        fence.synchronize.assert_called_once()
        self.assertFalse(source.retired)

    def test_mapping_budget_failure_keeps_source_releasable(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.mapped_history import MappedHistoryPool
        from hisparse_onload.testing import fixture_store

        from vllm.v1.hisparse.external_source import PageSourcePool
        from vllm.v1.hisparse.plan_export import HostPlanExporter

        mapping = MappedHistoryPool(device="cpu", budget_bytes=16)
        tx = PageTransfer(fixture_store(1 << 18))
        pool = PageSourcePool(tx, HostPlanExporter(), mapped_pool=mapping)
        self.addCleanup(pool.close)
        source = pool.bind_layer(
            torch.empty((3, 4, 16), dtype=torch.uint8, device="meta")
        )
        self.addCleanup(source.close)
        source.mirror(torch.zeros((1, 4, 16), dtype=torch.uint8), [(0, 4, 4)])
        with self.assertRaises(BufferError):
            source.prepare_device()
        self.assertIn(1, source.pages)
        source.release(1)
        source.close()
        self.assertEqual(tx.store.window_used, 0)

    def test_mirror_pipeline_preserves_shared_cow_and_failed_group(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store
        from hisparse_onload.write_pipeline import WritePipeline

        transfer = PageTransfer(fixture_store(4096), profile=True)
        source = self.layer(transfer)
        pipeline = WritePipeline(2)
        source.guard.writes = pipeline
        self.addCleanup(pipeline.close)
        original = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(original, [(0, 4, 8)])
        source.clone([(1, 3)])
        first, second = source.pages[1], source.pages[2]
        self.assertEqual(first.users, 2)
        updated = torch.full_like(original, 77)
        runs = [(0, 5, 1), (4, 8, 1)]
        finish = PageTransfer._finish_write

        def fail_one(writer, op_id, write, done, *args):
            if op_id.endswith("-3"):
                done.wait()
                writer.store.abort(write)
                raise RuntimeError("injected mirror failure")
            return finish(writer, op_id, write, done, *args)

        with (
            patch.object(PageTransfer, "_finish_write", fail_one),
            self.assertRaisesRegex(RuntimeError, "injected mirror failure"),
        ):
            source.mirror(updated, runs)
        self.assertIs(source.pages[1], first)
        self.assertIs(source.pages[2], second)
        self.assertEqual((first.users, second.users), (2, 1))
        self.assertEqual(transfer.store.window_used, 0)

        source.mirror(updated, runs)
        self.assertEqual((first.users, second.users), (1, 0))
        self.assertIs(source.pages[3], first)
        dst = torch.zeros_like(original)
        source.gather(dst, [(4, 0), (5, 1), (8, 2), (13, 3)])
        self.assertEqual(dst[0, :, 0].tolist(), [0, 77, 77, 16])
        self.assertEqual(transfer.stats()["write_pipeline_peak"], 2)
        self.assertEqual(transfer.store.window_used, 0)

    def test_private_tail_gather_fork_and_publish_after_seal(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.private_tail import PrivateTail
        from hisparse_onload.testing import fixture_store

        with patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128"):
            transfer = PageTransfer(fixture_store(1024), profile=True)
        source = self.layer(transfer)
        device = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(device, [(0, 4, 1)])
        self.assertIsInstance(source.pages[1].ref, PrivateTail)
        restored = torch.full_like(device, 255)
        source.gather(restored, [(4 + i, i) for i in range(4)], require_valid=False)
        self.assertTrue(torch.equal(restored[0, 0], device[0, 0]))
        self.assertEqual(restored[0, 1:].count_nonzero().item(), 0)
        with self.assertRaisesRegex(ValueError, "unwritten"):
            source.gather(restored, [(5, 1)])
        source.clone([(1, 2)])
        with self.assertRaisesRegex(ValueError, "partially"):
            source.share(2, "never")
        source.mirror(device, [(5, 9, 1)])
        original_owner = source.pages[1].owner
        source.mirror(device, [(1, 5, 1)])
        self.assertIs(source.pages[1].owner, original_owner)
        dst = torch.zeros_like(device)
        source.gather(dst, [(4, 0), (5, 1), (8, 2), (9, 3)])
        self.assertEqual(dst[0, :, 0].tolist(), [0, 16, 0, 80])
        self.assertEqual(transfer.stats()["write_tail_fork_bytes"], 64)
        source.mirror(device, [(2, 6, 2)])
        self.assertNotIsInstance(source.pages[1].ref, PrivateTail)
        ref = source.share(1, "sealed")
        with transfer.store.acquire_read(ref) as view:
            self.assertEqual(bytes(view.view), bytes(range(64)))
        source.close()
        self.assertEqual(transfer.tail_pool.used, 0)

    def test_failed_group_leaves_reused_tail_owner_readable(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        with patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128"):
            transfer = PageTransfer(fixture_store(1024), profile=True)
        source = self.layer(transfer)
        device = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(device, [(0, 4, 1)])
        owner = source.pages[1].owner
        with (
            patch.object(transfer.store, "private_request", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            source.mirror(device, [(1, 5, 1), (4, 8, 1)])
        self.assertIs(source.pages[1].owner, owner)
        self.assertEqual(source.pages[1].valid, 1)
        restored = torch.zeros_like(device)
        source.gather(restored, [(4, 0)])
        self.assertTrue(torch.equal(restored[0, 0], device[0, 0]))
        source.mirror(device, [(2, 5, 1)])
        source.gather(restored, [(5, 1)])
        self.assertTrue(torch.equal(restored[0, 1], device[0, 2]))

    @patch.dict(
        os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128", HISPARSE_ASYNC_SEAL_DEPTH="2"
    )
    def test_pending_seal_is_readable_by_clone_and_drained_before_publication(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.private_tail import PrivateTail
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(1024), profile=True)
        source = self.layer(tx)
        rows = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(rows, [(0, 4, 3)])
        private = type(source.pages[1].transfer.store)
        commit = private.commit
        started, allow = Event(), Event()

        def delayed(store, lease):
            started.set()
            if not allow.wait(5):
                raise TimeoutError("seal not released")
            return commit(store, lease)

        with patch.object(private, "commit", delayed):
            try:
                source.mirror(rows, [(3, 7, 1)])
                self.assertTrue(started.wait(5))
                self.assertTrue(source.pages[1].ref.complete)
                source.clone([(1, 2)])
                restored = torch.zeros_like(rows)
                source.gather(restored, [(4, 0), (11, 3)])
                torch.testing.assert_close(restored[0, [0, 3]], rows[0, [0, 3]])
                self.assertEqual(source.pages[1].users, 2)
            finally:
                allow.set()
            public = source.share(2, "after-seal")
        self.assertNotIsInstance(source.pages[1].ref, PrivateTail)
        self.assertIs(source.pages[1], source.pages[2])
        with tx.store.acquire_read(public) as read:
            self.assertEqual(bytes(read.view), bytes(range(64)))
        self.assertEqual(tx.stats()["seal_confirmed"], 1)
        self.assertEqual(tx.tail_pool.used, 0)
        self.assertEqual(tx.store.window_used, 0)

    @patch.dict(
        os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128", HISPARSE_ASYNC_SEAL_DEPTH="2"
    )
    def test_shared_or_overwritten_tail_cannot_defer(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.private_tail import PrivateTail
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(1024), profile=True)
        source = self.layer(tx)
        rows = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(rows, [(0, 4, 3)])
        source.clone([(1, 2)])
        source.mirror(rows, [(3, 7, 1)])
        self.assertNotIsInstance(source.pages[1].ref, PrivateTail)
        self.assertIsInstance(source.pages[2].ref, PrivateTail)
        source.mirror(rows, [(4, 10, 2)])
        self.assertNotIsInstance(source.pages[2].ref, PrivateTail)
        self.assertEqual(tx.stats().get("seal_submitted", 0), 0)
        restored = torch.zeros_like(rows)
        source.gather(restored, [(6, 0), (10, 1), (11, 2)])
        self.assertEqual(restored[0, :3, 0].tolist(), [32, 64, 80])

    @patch.dict(
        os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128", HISPARSE_ASYNC_SEAL_DEPTH="2"
    )
    def test_last_user_release_drains_pending_seal_and_reclaims_committed_page(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(1024), profile=True)
        source = self.layer(tx)
        rows = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(rows, [(0, 4, 3)])
        source.mirror(rows, [(3, 7, 1)])
        page = source.pages[1]
        self.assertTrue(page.ref.complete)
        source.clone([(1, 2)])
        source.release(1)
        self.assertEqual((page.users, page.ref.complete), (1, True))
        source.release(2)
        self.assertEqual(page.users, 0)
        self.assertEqual(tx.stats()["seal_confirmed"], 1)
        self.assertFalse(source.guard.writes.seals.jobs)
        self.assertEqual((tx.tail_pool.used, tx.store.window_used), (0, 0))
        with self.assertRaises((KeyError, ValueError, RuntimeError)):
            page.owner.store.acquire_read(page.ref)

    @patch.dict(
        os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128", HISPARSE_ASYNC_SEAL_DEPTH="2"
    )
    def test_failed_seal_rejects_reads_and_sharing_but_releases_owners(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(1024), profile=True)
        source = SourceLayer(tx, page_rows=4, row_bytes=16, num_pages=16)
        rows = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(rows, [(0, 4, 3)])
        private = type(source.pages[1].transfer.store)
        with patch.object(private, "commit", side_effect=OSError("offline")):
            source.mirror(rows, [(3, 7, 1)])
            with self.assertRaisesRegex(RuntimeError, "seal failed"):
                source.share(1, "not-published")
        with self.assertRaisesRegex(RuntimeError, "seal failed"):
            source.gather(rows, [(4, 0)])
        with self.assertRaisesRegex(RuntimeError, "seal failed"):
            source.close()
        self.assertFalse(source.pages or source.retired)
        self.assertIsNone(source.guard.writes.seals.executor)
        self.assertEqual(tx.store.window_used, 0)
        self.assertIsNone(tx.store.query_commit("not-published"))

    def test_seal_failure_does_not_skip_sibling_layer_shutdown(self):
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker
        except ModuleNotFoundError as exc:
            self.skipTest(f"vLLM worker dependency unavailable: {exc.name}")

        first, second = Mock(), Mock()
        first.close.side_effect = RuntimeError("seal failed")
        engine = SimpleNamespace(
            _initialized=True,
            _slot_mapping_staging=None,
            dma_stream=None,
            pinned_host_pools=(),
            shared_host_region=None,
            external_sources=(first, second),
        )
        with (
            patch.object(worker, "release_pinned_state"),
            self.assertRaisesRegex(RuntimeError, "seal failed"),
        ):
            worker.HiSparseConnectorWorker.shutdown(engine)
        second.close.assert_called_once()

    def test_import_batches_prefix_metadata_and_indexer_reads(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import NativeKVFixture, fixture_store

        client = NativeKVFixture()
        store = fixture_store(256, client=client)
        with patch.dict(os.environ, HISPARSE_BATCH_ACQUIRE="1"):
            transfer = PageTransfer(store)
        layer = self.layer(transfer)
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("idx",)), "test")
        index = torch.zeros((4, 16), dtype=torch.uint8)
        worker = PrefixWorker(layout, transfer, {"kv": layer}, {"idx": index}, 4)
        pages = []
        for i, key in enumerate(layout.keys(range(12), "same")):
            block = i + 1
            refs = {
                "source/kv/0": store.put(f"kv{block}", bytes([block]) * 64),
                "index/idx/0": store.put(f"idx{block}", bytes([block]) * 16),
            }
            store.publish_manifest(key, refs, op_id=f"pub{block}")
            pages.append(PrefixPage(key, (block,), (block,), "reader", i))
        with patch.object(client, "get", wraps=client.get) as get:
            worker.load({"reader": pages})
        self.assertEqual(worker.drain(), ({"reader"}, set()))
        self.assertEqual(index[:, 0].tolist(), [0, 1, 2, 3])
        metadata = [3] if hasattr(store, "resolve_snapshot") else [1, 1, 1]
        self.assertEqual([len(c.args[0]) for c in get.call_args_list], metadata + [3])
        self.assertEqual(set(layer.pages), {1, 2, 3})
        for block in (1, 2, 3):
            layer.release(block)
        self.assertFalse(any(client.refcounts.values()))

    def test_decode_batches_adjacent_public_page_reads(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import NativeKVFixture, fixture_store

        client = NativeKVFixture()
        transfer = PageTransfer(fixture_store(256, client=client))
        source = self.layer(transfer)
        for block in (1, 2):
            ref = transfer.store.put(str(block), bytes([block]) * 64)
            source.bind_public(block, ref, Mock())
        dst = torch.full((1, 4, 16), 255, dtype=torch.uint8)
        with (
            patch.dict(os.environ, {"HISPARSE_BATCH_ACQUIRE": "1"}),
            patch.object(
                client, "get_read_only_buffers", wraps=client.get_read_only_buffers
            ) as get,
        ):
            source.gather(dst, [(4, 2), (9, 0)])
        self.assertEqual([len(call.args[0]) for call in get.call_args_list], [2])
        self.assertEqual(dst[0, :, 0].tolist(), [2, 255, 1, 255])
        self.assertEqual(transfer.store.window_used, 0)

    def test_staged_cache_retires_only_after_final_page_alias(self):
        from hisparse_onload import PageTransfer

        with patch.dict(os.environ, HISPARSE_STAGED_CACHE_BYTES="64"):
            transfer = PageTransfer(self.connect(), profile=True)
        source = self.layer(transfer)
        rows = torch.arange(64, dtype=torch.uint8).view(1, 4, 16)
        source.mirror(rows, [(0, 4, 4)])
        source.clone([(1, 2)])
        dst = torch.zeros_like(rows)
        source.gather(dst, [(5, 0)])
        source.release(1)
        source.gather(dst, [(9, 1)])
        self.assertTrue(torch.equal(dst[0, 1], rows[0, 1]))
        self.assertEqual(transfer.stats()["read_staged_cache_hits"], 1)
        source.release(2)
        self.assertEqual(transfer.stats()["read_staged_cache_used_bytes"], 0)

    def test_resident_private_cache_survives_reread_and_retires_with_page(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.host_cache import HostPageCache

        cache = HostPageCache(64, pin_memory=False)
        self.addCleanup(cache.close)
        transfer = PageTransfer(
            self.connect(), host_cache=cache, admission_hits=1, profile=True
        )
        source = self.layer(transfer)
        rows = torch.arange(128, dtype=torch.uint8).view(2, 4, 16)
        source.mirror(rows, [(4, 4, 4)])
        dst = torch.zeros_like(rows)
        for target in (0, 1):
            source.gather(dst, [(6, target)])
            self.assertTrue(torch.equal(dst[0, target], rows[1, 2]))
        self.assertEqual(transfer.stats()["read_host_cache_pages"], 1)
        source.release(1)
        self.assertEqual(cache.stats()["resident_bytes"], 0)

    def test_pd_full_history_private_pages_and_cow(self):
        from hisparse_onload import PageTransfer

        self._check_pd_history(PageTransfer(self.connect()))

    def _pd_loopback(self, mode, entries=4096):
        from hisparse_onload import PageTransfer, ReadPolicy

        if self.device.type != "cpu" or os.environ.get("HISPARSE_DS_CONFIG"):
            self.skipTest("Two-rail CPU loopback only")
        try:
            from onload_tests.r9_client_loopback import setup
            from onload_tests.r9_pull_loopback import direct_mock
        except ModuleNotFoundError as exc:
            if exc.name != "onload_tests":
                raise
            self.skipTest(str(exc))

        channel, reader = setup(mode, source="prepared", entries=entries)
        return (
            channel.kv,
            PageTransfer(reader, read_policy=ReadPolicy("exact")),
            direct_mock(),
        )

    def test_pd_adopted_client_reads_drain_after_cow(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import load_test_sdk

        for mode in ("staged", "required"):
            for batch, pipeline, capacity in (
                (128, 0, 6),
                (128, 0, 5),
                (128, 1, 5),
                (1, 0, 5),
                (1, 1, 5),
                (1, 1, 3),
            ):
                with (
                    self.subTest(mode=mode, batch=batch, pipeline=pipeline),
                    patch.dict(
                        os.environ,
                        HISPARSE_PD_INDEX_BATCH=str(batch),
                        HISPARSE_PD_PIPELINE=str(pipeline),
                        HISPARSE_PD_LAYER_KEYS="2",
                        HISPARSE_PD_GRANT_KEYS="128",
                        HISPARSE_PD_JOIN_READS="1",
                    ),
                ):
                    kv, tx, direct = self._pd_loopback(mode, capacity)
                    producer = load_test_sdk().HiSparseStore(
                        kv,
                        65536,
                        namespace="ds-client-loopback",
                        integrity_mode="standard",
                    )
                    self.transfer = PageTransfer(producer)
                    with direct:
                        self._check_pd_history(tx, batch, capacity)
                    self.assertFalse(kv.imported)
                    self.assertFalse(kv.regions)
                    self.assertFalse(any(kv.refcounts.values()))
                    self.assertEqual(
                        tx.stats()["pull_ds_released"], 2 if capacity < 4 else 7
                    )
                    tx.close_reads()

    @patch.dict(os.environ, HISPARSE_WRITE_PIPELINE="2")
    def test_pd_prefill_retires_exclusive_read_grants_together(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.hisparse.pd import Handoff, HandoffWorker, RequestSnapshot

        kv, tx, _ = self._pd_loopback("staged")
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("i",)), "mla")
        source = self.layer(tx)
        rows = torch.arange(192, dtype=torch.uint8).view(3, 4, 16)
        index = torch.ones((8, 4, 132), dtype=torch.uint8)
        prefix = PrefixWorker(layout, tx, {"kv": source}, {"i": index}, 8)
        snap = RequestSnapshot(uuid4().hex, 12, "origin", (), True)
        blocks = KVCacheBlocks(
            tuple([KVCacheBlock(i, 1) for i in range(1, 4)] for _ in range(2))
        )
        producer = HandoffWorker(prefix)
        self.addCleanup(producer.senders.close)
        source.mirror(rows, [(0, 4, 12)])
        self.assertEqual(tx.stats()["pull_ds_prepare_calls"], 1)
        self.assertEqual(len(kv.regions), 3)
        restored = torch.zeros_like(rows)
        source.gather(restored, [(4 + i, i) for i in range(12)])
        torch.testing.assert_close(restored, rows)
        original = [page.ref.key for page in source.pages.values()]
        producer.publish(Handoff.bind(layout, "p", snap, blocks))
        self.assertEqual(producer.moved_source_bytes, 192)
        self.assertEqual(producer.copied_source_bytes, 0)
        self.assertFalse(kv.regions)
        self.assertEqual(tx.stats()["pull_ds_granted"], 3)
        self.assertEqual(tx.stats()["pull_retire_calls"], 1)
        producer.senders.close()
        self.assertEqual(tx.stats()["pull_ds_release_calls"], 1)
        tx.close_reads()
        self.assertEqual(tx.store.handoff_status(snap.ticket), "cancelled")
        self.assertFalse(set(original).intersection(kv.objects))

    @patch.dict(
        os.environ,
        HISPARSE_PD_EXTENT_PAGES="3",
        HISPARSE_PD_PUBLIC_PAGES="0",
        HISPARSE_WRITE_PIPELINE="2",
    )
    def test_pd_private_extents(self):
        for mode in ("staged", "required"):
            for shared in (True, False):
                with self.subTest(mode=mode, shared=shared):
                    self._check_pd_extent(mode, shared)

    def _check_pd_extent(self, mode, shared):
        from dataclasses import replace

        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import load_test_sdk

        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.hisparse.pd import (
            Handoff,
            HandoffScheduler,
            HandoffWorker,
            RequestSnapshot,
        )

        kv, tx, direct = self._pd_loopback(mode)
        producer = PageTransfer(
            load_test_sdk().HiSparseStore(
                kv, 65536, namespace="ds-client-loopback", integrity_mode="standard"
            )
        )
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("i",)), "mla")
        src, dst = self.layer(producer), self.layer(tx)
        index = (
            torch.arange(8 * 4 * 132, device=self.device)
            .to(torch.uint8)
            .view(8, 4, 132)
        )
        other = torch.zeros_like(index)
        p = HandoffWorker(PrefixWorker(layout, producer, {"kv": src}, {"i": index}, 8))
        self.addCleanup(p.senders.close)
        d = HandoffWorker(PrefixWorker(layout, tx, {"kv": dst}, {"i": other}, 8))
        snap = RequestSnapshot(uuid4().hex, 12, "origin", (), True)
        blocks = KVCacheBlocks(
            tuple(
                [KVCacheBlock(i, 2 if shared else 1) for i in range(1, 4)]
                for _ in range(2)
            )
        )
        schedule = HandoffScheduler(layout)
        schedule.requests["p"] = snap
        runs = schedule.mirror_runs([("p", 0, 12)], lambda _: blocks)
        self.assertEqual(runs, () if shared else ((1, 2, 3),))
        p.plan_mirrors(runs)
        data = torch.arange(192, dtype=torch.uint8, device=self.device).view(3, 4, 16)
        src.mirror(data, [(0, 4, 12)])
        refs = [page.ref for page in src.pages.values()]
        self.assertEqual(len({ref.key for ref in refs}), 3 if shared else 1)
        restored = torch.zeros_like(data)
        src.gather(restored, [(i + 4, i) for i in range(12)])
        torch.testing.assert_close(restored, data)
        p.publish(Handoff.bind(layout, "p", snap, blocks))
        self.assertEqual(p.extent_objects, 1)
        self.assertEqual(p.copied_source_bytes, 192 if shared else 0)
        self.assertEqual(len(src.pages), 3 if shared else 0)
        with direct:
            d.receive(Handoff("d", replace(snap, producer=False), (4, 6, 8), (3, 1, 2)))
            p.senders.close()
            src.close()
            torch.testing.assert_close(other[[3, 1, 2]], index[1:4])
            self.assertEqual(tx.stats()["pull_ds_live"], 1)
            self.assertEqual(dst.pages[6].ref.size, 192)
            if not shared:
                self.assertEqual(dst.pages[6].ref, refs[0])
            restored.zero_()
            dst.gather(
                restored,
                [
                    (b * 4 + i, j * 4 + i)
                    for j, b in enumerate((4, 6, 8))
                    for i in range(4)
                ],
            )
            torch.testing.assert_close(restored, data)
            dst.clone([(6, 9)])
            dst.release(4)
            dst.release(8)
            self.assertEqual(tx.stats()["pull_ds_live"], 1)
            dst.mirror(torch.full_like(data, 37), [(0, 25, 1)])
            self.assertEqual(dst.pages[6].ref.size, 64)
            dst.gather(
                restored,
                [
                    (b * 4 + i, j * 4 + i)
                    for j, b in enumerate((6, 9))
                    for i in range(4)
                ],
            )
            expected = data[1].clone()
            expected[1].fill_(37)
            torch.testing.assert_close(restored[0], expected)
            torch.testing.assert_close(restored[1], data[1])
            dst.close()
            tx.close_reads()
        self.assertFalse(kv.imported)
        self.assertFalse(kv.regions)
        self.assertFalse(any(kv.refcounts.values()))

    def test_pd_extent_directory_rejects_invalid_ranges(self):
        from vllm.v1.hisparse.pd_extents import extent_table

        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("i",)), "mla")
        for records in (
            [["kv", 0, 2]],
            [["kv", 2, 2]],
            [["kv", 1, 3]],
            [["kv", 1, 2]] * 2,
            [["kv", True, 2]],
            [["i", 1, 2]],
            [None],
        ):
            with self.subTest(records=records), self.assertRaises(ValueError):
                extent_table(records, layout, 4, 15, 2)

    def _check_pd_history(self, tx, batch=None, capacity=None):
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.hisparse.pd import HandoffScheduler, HandoffWorker
        from vllm.v1.request import Request, RequestStatus

        layout = PrefixLayout((0, 4, ("kv",)), (1, 8, ("i",)), "single-mla")
        salt = uuid4().hex
        history = list(range(14))
        prompt = Request(
            "p",
            history,
            SamplingParams(
                max_tokens=1,
                extra_args={"kv_transfer_params": {"hisparse_pd": {"role": "prefill"}}},
            ),
            None,
            cache_salt=salt,
        )
        schedule = HandoffScheduler(layout)
        self.assertIsNone(schedule.match(prompt, 0))
        snapshot = schedule.requests["p"]
        data = torch.arange(16 * 16, device=self.device).to(torch.uint8).view(4, 4, 16)
        src = self.layer()
        src.mirror(data, [(0, 4, 14)])
        index = (
            torch.arange(8 * 8 * 132, device=self.device)
            .to(torch.uint8)
            .view(8, 8, 132)
        )
        prefix = PrefixWorker(layout, self.transfer, {"kv": src}, {"i": index}, 8)
        prefix.pending = (PrefixPage(snapshot.keys[0], (1, 2), (1,), "p", 0),)
        prefix.flush()
        controller = HandoffWorker(prefix)
        self.addCleanup(controller.senders.close)
        allocation = KVCacheBlocks(
            (
                [KVCacheBlock(i, 1) for i in range(1, 5)],
                [KVCacheBlock(i, 1) for i in (1, 2)],
            )
        )
        refs = [src.pages[b].ref for b in (3, 4)]
        self.assertEqual(schedule.commands([("p", 0, 8)], None), ((), ()))
        _, offers = schedule.commands([("p", 8, 6)], lambda _: allocation)
        controller.publish(offers[0])
        self.assertEqual(schedule.commands([("p", 8, 6)], None), ((), ()))
        self.assertEqual(controller.copied_source_bytes, 0)
        self.assertEqual(controller.moved_source_bytes, 128)
        self.assertEqual(set(src.pages), {1, 2})
        prompt.status = RequestStatus.FINISHED_LENGTH_CAPPED
        response = schedule.finish(prompt, self.transfer.store)
        self.assertEqual(response["hisparse_pd"]["length"], 14)
        decode = Request(
            "d",
            history + [17],
            SamplingParams(max_tokens=4, extra_args={"kv_transfer_params": response}),
            None,
            cache_salt=salt,
        )
        d_schedule = HandoffScheduler(layout)
        self.assertEqual(d_schedule.match(decode, 0), (14, True))
        incoming = KVCacheBlocks(
            (
                [KVCacheBlock(i, 1) for i in range(7, 11)],
                [KVCacheBlock(i, 1) for i in (6, 4)],
            )
        )
        self.assertEqual(d_schedule.allocate("d", incoming, 14), 1)
        receives, sending = d_schedule.commands([], None)
        self.assertEqual(sending, ())
        dst = self.layer(tx)
        padded = torch.full((8, 9, 132), 42, dtype=index.dtype, device=self.device)
        other = padded[:, :8]
        decoded = PrefixWorker(layout, tx, {"kv": dst}, {"i": other}, 8)
        receiver = HandoffWorker(decoded)
        if capacity is not None and capacity < 4:
            with self.assertRaises(BufferError):
                receiver.receive(receives[0])
            self.assertFalse(dst.pages)
            self.assertFalse(decoded.finished)
            self.assertEqual(tx.store.handoff_status(snapshot.ticket), "aborted")
            controller.senders.close()
            for b in (1, 2):
                src.release(b)
            return
        receiver.receive(receives[0])
        self.assertEqual(decoded.drain(), ({"d"}, set()))
        controller.senders.close()
        for b in (1, 2):
            src.release(b)
        if batch is not None:
            stats = tx.stats()
            self.assertEqual(stats["pull_ds_released"], 2)
            self.assertEqual(stats["pull_ds_live"], 4)
            self.assertEqual(stats["pull_calls"], 1 if batch > 1 else 2)
            if batch > 1:
                self.assertEqual(
                    stats["pull_ds_prepare_calls"], 1 if capacity == 6 else 2
                )
            elif tx.pd_pipeline:
                self.assertEqual(stats["pull_pd_pipeline_requests"], 1)
        self.assertTrue(torch.equal(other[6], index[1]))
        self.assertTrue((other[5] == 42).all())
        self.assertTrue((padded[:, 8] == 42).all())
        tail = other[4].view(-1)
        original = index[2].view(-1)
        self.assertTrue(torch.equal(tail[:768], original[:768]))
        self.assertTrue(torch.equal(tail[1024:1048], original[1024:1048]))
        self.assertEqual(tail[768:1024].count_nonzero().item(), 0)
        self.assertEqual(tail[1048:].count_nonzero().item(), 0)
        self.assertEqual([dst.pages[b].ref for b in (9, 10)], refs)
        self.assertEqual(dst.pages[10].valid, 3)
        out = torch.zeros_like(data)
        dst.gather(out, [(28 + i, i) for i in range(14)])
        self.assertTrue(torch.equal(out.view(16, -1)[:14], data.view(16, -1)[:14]))
        with self.assertRaisesRegex(ValueError, "unwritten"):
            dst.gather(out, [(42, 0)])
        dst.clone([(10, 11)])
        dst.mirror(data, [(6, 46, 1)])
        dst.gather(out, [(44, 0), (45, 1), (46, 2)])
        self.assertTrue(torch.equal(out[0, :2], data[3, :2]))
        self.assertTrue(torch.equal(out[0, 2], data[1, 2]))
        self.assertEqual(dst.pages[10].valid, 3)
        for b in (7, 8, 9, 10, 11):
            dst.release(b)
        self.assertEqual(tx.store.window_used, 0)

    def test_pd_rejects_prompt_divergence_and_preserves_shared_source(self):
        from hisparse_onload import PageTransfer

        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.hisparse.pd import Handoff, HandoffWorker, RequestSnapshot

        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("i",)), "mla")
        src = self.layer()
        src.mirror(
            torch.ones((1, 4, 16), dtype=torch.uint8, device=self.device), [(0, 4, 4)]
        )
        src.clone([(1, 2)])
        index = torch.ones((8, 4, 132), device=self.device, dtype=torch.uint8)
        prefix = PrefixWorker(layout, self.transfer, {"kv": src}, {"i": index}, 8)
        snap = RequestSnapshot(uuid4().hex, 4, "original", (), True)
        blocks = KVCacheBlocks(([KVCacheBlock(1, 2)], [KVCacheBlock(3, 1)]))
        controller = HandoffWorker(prefix)
        self.addCleanup(controller.senders.close)
        controller.publish(Handoff.bind(layout, "p", snap, blocks))
        self.assertEqual(controller.copied_source_bytes, 64)
        tx = PageTransfer(self.connect())
        dst = self.layer(tx)
        other = torch.zeros_like(index)
        received = PrefixWorker(layout, tx, {"kv": dst}, {"i": other}, 8)
        wrong = RequestSnapshot(snap.ticket, 4, "other", (), False)
        HandoffWorker(received).receive(Handoff.bind(layout, "d", wrong, blocks))
        self.assertEqual(received.drain(), ({"d"}, {"d"}))
        self.assertFalse(dst.pages)
        self.assertEqual(other.count_nonzero().item(), 0)
        controller.senders.close()
        src.release(1)
        out = torch.zeros((1, 4, 16), dtype=torch.uint8, device=self.device)
        src.gather(out, [(8, 0)])
        self.assertEqual(out[0, 0].sum().item(), 16)

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128")
    def test_pd_cancel_unclaimed_offer_and_seal_local_tail(self):
        from hisparse_onload import PageTransfer

        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.hisparse.pd import Handoff, HandoffWorker, RequestSnapshot

        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("i",)), "mla")
        transfer = PageTransfer(self.connect())
        source = self.layer(transfer)
        source.mirror(
            torch.ones((1, 4, 16), dtype=torch.uint8, device=self.device), [(0, 4, 2)]
        )
        index = torch.zeros((8, 4, 132), device=self.device, dtype=torch.uint8)
        prefix = PrefixWorker(layout, transfer, {"kv": source}, {"i": index}, 8)
        snap = RequestSnapshot(uuid4().hex, 2, "prompt", (), True)
        blocks = KVCacheBlocks(([KVCacheBlock(1, 1)], [KVCacheBlock(3, 1)]))
        pd = HandoffWorker(prefix)
        self.addCleanup(pd.senders.close)
        pd.publish(Handoff.bind(layout, "p", snap, blocks))
        self.assertEqual(pd.sealed_tail_bytes, 64)
        self.assertEqual(pd.copied_source_bytes, 0)
        self.assertEqual(transfer.store.handoff_status(snap.ticket), "offered")
        pd.senders.close()
        self.assertEqual(transfer.store.handoff_status(snap.ticket), "cancelled")
        self.assertEqual(source.pages[1].valid, 3)

    def test_cross_worker_prefix_indexer_and_sparse_decode(self):
        source = self.layer()
        # Device layers share backing. The 16 padding bytes per page must survive.
        payload = (
            torch.arange(8 * 5 * 16, device=self.device).to(torch.uint8).view(8, 5, 16)
        )
        resident = payload[:, :4]
        index = (
            torch.arange(16 * 12, device=self.device)
            .to(torch.uint8)
            .view(16, 12)[:, :8]
        )
        source.mirror(resident, [(4, 4, 8)])
        layout = PrefixLayout((0, 4, ("kv",)), (1, 8, ("index",)), "test-model-v1")
        first = PrefixWorker(layout, self.transfer, {"kv": source}, {"index": index}, 8)
        salt = uuid4().hex
        keys = layout.keys(range(16), salt)
        key = keys[0]
        first.pending = (PrefixPage(key, (1, 2), (3,), "writer", 0),)
        first.flush()
        scheduler = PrefixScheduler(self.transfer.store, layout)
        self.assertEqual(scheduler.matched_pages(layout.keys(range(16), salt)), 1)
        self.assertEqual(scheduler.matched_pages(layout.keys(range(16), salt + "x")), 0)

        received = self.layer()
        index_slab = torch.full((16, 12), 255, dtype=torch.uint8, device=self.device)
        imported_index = index_slab[:, :8]
        imported_index.zero_()
        second = PrefixWorker(
            layout, self.transfer, {"kv": received}, {"index": imported_index}, 8
        )
        second.load({"new-request": (PrefixPage(key, (6, 7), (5,), "new-request", 0),)})
        self.assertEqual(second.drain(), ({"new-request"}, set()))
        self.assertTrue(torch.equal(index[6:8], imported_index[10:12]))
        self.assertEqual(imported_index[9].count_nonzero().item(), 0)
        self.assertTrue((index_slab[:, 8:] == 255).all())

        # One completed decode row shadows the old public version using CoW.
        received.clone([(7, 8)])
        received.mirror(resident, [(11, 33, 1)])
        private = received.pages[8]
        hot = torch.full_like(payload, 255)
        dst = hot[:, :4]
        rows = torch.tensor(
            [[24, 33, 31], [29, -1, -1]], dtype=torch.int, device=self.device
        )
        slots = torch.tensor(
            [[4, 0, 6], [3, -1, -1]], dtype=torch.int, device=self.device
        )
        counts = torch.tensor([2, 1], dtype=torch.int, device=self.device)
        received.gather_compact(dst, rows, slots, counts)
        self.assertTrue(torch.equal(dst[1, 0], resident[1, 0]))
        self.assertTrue(torch.equal(dst[0, 0], resident[2, 3]))
        self.assertTrue(torch.equal(dst[0, 3], resident[2, 1]))
        self.assertTrue((dst[1, 2] == 255).all())
        self.assertTrue((hot[:, 4] == 255).all())
        received.gather_mask(
            dst, rows[:1], slots[:1], torch.tensor([[0, 0, 1]], device=self.device)
        )
        self.assertTrue(torch.equal(dst[1, 2], resident[2, 3]))
        if self.device.type == "cuda":
            self.check_native_resolver(received, resident)
        received.release(8)
        self.assertNotIn(8, received.pages)
        with self.assertRaises((KeyError, ValueError, RuntimeError)):
            private.owner.store.acquire_read(private.ref)
        self.assertEqual(self.transfer.store.window_used, 0)

    def test_cuda_mapped_indexer_replays_replaced_page(self):
        if self.device.type != "cuda":
            self.skipTest(
                "requires the CUDA resolver and the host registration library"
            )
        from hisparse_onload import PageTransfer
        from hisparse_onload.mapped_history import MappedHistoryPool
        from hisparse_onload.testing import fixture_store
        from onload_tests.test_read_segments import PoolKV

        from vllm.v1.hisparse.external_source import PageSourcePool
        from vllm.v1.hisparse.plan_export import HostPlanExporter

        client = PoolKV()
        tx = PageTransfer(fixture_store(1 << 18, client=client), profile=True)
        mapping = MappedHistoryPool(device=self.device, budget_bytes=1 << 17)
        pool = PageSourcePool(tx, HostPlanExporter(), mapped_pool=mapping, graph=True)
        self.addCleanup(pool.close)
        source = pool.bind_layer(
            torch.empty((16, 4, 16), dtype=torch.uint8, device="meta")
        )
        self.addCleanup(source.close)
        resident = (
            torch.arange(8 * 5 * 16, device=self.device)
            .to(torch.uint8)
            .view(8, 5, 16)[:, :4]
        )
        source.mirror(resident, [(4, 24, 4), (11, 33, 1)])
        for i, page in enumerate(source.pages.values()):
            client.map_page(page.ref, offset=128 + i * 64)
        source.prepare_device()

        def replace():
            source.mirror(resident, [(0, 24, 4)])
            client.map_page(source.pages[6].ref, offset=256)
            source.prepare_device()

        with patch.object(source, "prepare_misses", side_effect=AssertionError):
            self.check_native_resolver(source, resident, replace)
        counters = pool.stats()["resolver"]
        self.assertEqual(counters["captures"], 1)
        self.assertEqual(counters["replays"], 2)
        self.assertEqual(counters["device_plans"], 3)
        self.assertEqual(source.device_reader.generation.item(), 3)
        source.close()
        self.assertEqual(pool.stats()["mapped_history_leases"], 0)
        self.assertEqual(pool.stats()["mapped_history_registered_bytes"], 0)
        self.assertEqual(tx.store.window_used, 0)

    def check_native_resolver(self, source, resident, replace=None):
        try:
            import vllm._C  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "vllm._C":
                raise
            import vllm._C_stable_libtorch  # noqa: F401

        from vllm.v1.hisparse.runtime import (
            HiSparseCacheHandle,
            HiSparseRuntime,
            ResolvedHiSparseConfig,
        )

        def ids(data):
            return torch.tensor(data, dtype=torch.int32, device=self.device)

        runtime = HiSparseRuntime(
            ResolvedHiSparseConfig(top_k=2, device_buffer_size=4, max_union_rows=2),
            max_num_reqs=1,
            row_width=16,
            kv_dtype=torch.uint8,
            device=self.device,
            max_swap_rows=1,
        )
        raw = torch.zeros(2 * 4 * 16, dtype=torch.int8, device=self.device)
        runtime.bind_hot_cache(
            raw,
            byte_offset=0,
            block_stride=64,
            num_blocks=2,
            block_size=4,
            block_table=ids([[1]]),
        )
        runtime.external_source = source
        runtime.bind_host_cache(
            torch.empty((16, 4, 16), dtype=torch.uint8, device="meta")
        )
        runtime.request_state_indices = ids([0])
        cache = HiSparseCacheHandle(runtime)
        cache.all_context_pages_on_device = False
        expected = torch.stack((resident[1, 0], resident[2, 3]))
        for step in range(3 if replace else 2):
            if step == 2 and replace is not None:
                replace()
                expected[0] = resident[0, 1]
            runtime.begin_forward()
            slots, counts = cache.resolve_residency(
                ids([0]),
                ids([[6, 8]]),
                ids([[1 if step == 2 else 0, 5]]),
                block_size=4,
                num_valid_rows=ids([1]),
                return_valid_counts=True,
            )
            torch.testing.assert_close(counts, ids([2]))
            torch.testing.assert_close(
                raw.view(torch.uint8).view(-1, 16)[slots[0].long()], expected
            )

    @patch.dict(os.environ, HISPARSE_INDEXER_QUEUE="1")
    def test_indexer_queue_routes_sparse_misses_by_stable_request_slot(self):
        self.test_runtime_routes_sparse_misses_by_stable_request_slot()

    def test_runtime_routes_sparse_misses_by_stable_request_slot(self):
        try:
            from vllm.v1.hisparse.runtime import HiSparseRuntime, _SharedTopKState
        except ModuleNotFoundError as exc:
            self.skipTest(f"vLLM runtime dependency unavailable: {exc.name}")

        def ids(values):
            return torch.tensor(values, dtype=torch.int32)

        self.transfer.request_affinity = True
        source = self.layer()
        data = torch.arange(4 * 4 * 16).to(torch.uint8).view(4, 4, 16)
        source.mirror(data, [(0, 4, 4)])
        target = torch.full_like(data, 255)
        shared = _SharedTopKState(torch.device("cpu"), 4, 1)
        shared.bind_external_storage()
        runtime = HiSparseRuntime.__new__(HiSparseRuntime)
        runtime.hot = SimpleNamespace(
            cache=target, block_size=4, attention_block_stride=64
        )
        runtime._host_cache = torch.empty_like(data, device="meta")
        runtime.index_group = SimpleNamespace(
            leader=runtime,
            shared_topk=shared,
            external_plans={},
            followers=[],
            device_global_indices=ids([0]),
            logical_topk_ready=None,
            lru_slots=ids([0]),
            swap_stats=ids([0, 0]),
            copy_stream=MagicMock(),
        )
        runtime.hot_block_table = ids([[0]])
        runtime.hot_buffer_stride = runtime.max_union_rows = 4
        runtime.external_source = source
        runtime.is_group_leader = True
        runtime._swap_step = defaultdict(int)
        runtime._swap_staged = defaultdict(bool)
        runtime._layer_ready_events = defaultdict(Mock)

        def native_resolve(*args):
            shared.swap_host_physical_rows.copy_(ids([[4], [5], [6], [7]]))
            shared.swap_device_physical_rows.copy_(ids([[0], [1], [2], [3]]))
            shared.physical_topk_indices.copy_(ids([[0], [1], [2], [-1]]))
            shared.swap_counts.copy_(ids([1, 1, 1, 0]) if has_miss else ids([0] * 4))

        has_miss = True
        runtime.cache_ops = SimpleNamespace(hisparse_resolve_residency=native_resolve)
        transfer = source.pages[1].transfer
        with (
            patch.object(torch.accelerator, "current_stream", return_value=Mock()),
            patch.object(transfer, "gather", wraps=transfer.gather) as gather,
        ):

            def resolve(state_indices, req_ids, first_request=0, *, resident=False):
                runtime.begin_forward()
                runtime.request_state_indices = ids(state_indices)
                return runtime.resolve_residency(
                    device_handle=SimpleNamespace(
                        block_table=ids([[1], [1]]) if resident else None,
                        view=SimpleNamespace(block_size=4) if resident else None,
                        all_context_pages_on_device=resident,
                        forward=SimpleNamespace(
                            prefetch_decode_group=False,
                            token_offset=0,
                            request_offset=first_request,
                        ),
                    ),
                    req_id_per_token=ids(req_ids),
                    block_table=ids([[1], [1]]),
                    logical_topk_indices=ids([[0], [1], [2], [-1]]),
                    block_size=4,
                    num_valid_rows=ids([3]),
                )

            for state, reqs in (([7, 31], [1, 0, 1, -1]), ([31, 7], [0, 1, 0, -1])):
                gather.reset_mock()
                slots = resolve(state, reqs)
                self.assertEqual(slots.flatten().tolist(), [0, 1, 2, -1])
                self.assertEqual(
                    [
                        (c.kwargs["request_id"], c.args[4])
                        for c in gather.call_args_list
                    ],
                    [("31", [(0, 0), (2, 2)]), ("7", [(1, 1)])],
                )
                torch.testing.assert_close(target[0, :3], data[0, :3])
                self.assertTrue((target[0, 3] == 255).all())

            gather.reset_mock()
            with patch("vllm.v1.hisparse.runtime._ubatch_key", return_value=1):
                resolve([99, 7, 31], [1, 0, 1, -1], first_request=1)
                self.assertEqual(
                    [c.kwargs["request_id"] for c in gather.call_args_list], ["31", "7"]
                )
            self.assertEqual(set(runtime.index_group.external_plans), {None, 1})
            self.assertEqual(set(runtime._layer_ready_events), {None, 1})
            gather.reset_mock()
            with self.assertRaisesRegex(ValueError, "active request slot"):
                resolve([-1, 7], [0, 1, 0, -1])
            gather.assert_not_called()
            self.assertEqual(runtime.index_group.device_global_indices.tolist(), [-1])

            has_miss = False
            with patch.object(
                source, "prepare_misses", wraps=source.prepare_misses
            ) as export:
                slots = resolve([7, 31], [1, 0, 1, -1], resident=True)
                self.assertEqual(slots.flatten().tolist(), [0, 1, 2, -1])
                export.assert_not_called()
                gather.assert_not_called()
                source.guard.exporter.device_fast_path = False
                resolve([7, 31], [1, 0, 1, -1], resident=True)
                export.assert_called_once()
                source.guard.exporter.device_fast_path = True
                has_miss = True
                with self.assertRaisesRegex(
                    RuntimeError, "Unexpected HiSparse host miss"
                ):
                    resolve([7, 31], [1, 0, 1, -1], resident=True)

    def test_source_pool_drains_transport_and_legacy_cache(self):
        from vllm.v1.hisparse.external_source import PageSourcePool
        from vllm.v1.hisparse.plan_export import HostPlanExporter

        for reads in (False, True):
            cache = Mock()
            transfer = SimpleNamespace(host_cache=cache, profile=False)
            if reads:
                transfer.close_reads = Mock()
            pool = PageSourcePool(transfer, HostPlanExporter("packed"))
            pool.close()
            if reads:
                transfer.close_reads.assert_called_once_with()
                cache.close.assert_not_called()
            else:
                cache.close.assert_called_once_with()

    def test_source_pool_shares_guard_but_not_layer_mappings(self):
        from vllm.v1.hisparse.external_source import PageSourcePool
        from vllm.v1.hisparse.plan_export import HostPlanExporter

        pool = PageSourcePool(self.transfer, HostPlanExporter("packed"))
        self.addCleanup(pool.close)
        host = torch.empty((16, 4, 8), dtype=torch.float16, device="meta")
        first, second = pool.bind_layer(host), pool.bind_layer(host)
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        self.assertIs(first.guard, second.guard)
        self.assertEqual(first.row_bytes, 16)
        first.mirror(torch.zeros((1, 4, 16), dtype=torch.uint8), [(0, 4, 4)])
        self.assertIn(1, first.pages)
        self.assertNotIn(1, second.pages)

    def test_malformed_gather_plan_rejected_before_first_copy(self):
        source = self.layer()
        data = torch.zeros((4, 4, 16), dtype=torch.uint8)
        source.mirror(data, [(0, 4, 4)])
        for malformed in ((4,), (4, 3, 1, 7)):
            with self.subTest(malformed=malformed):
                target = torch.ones_like(data)
                with self.assertRaises(ValueError):
                    source.gather(target, [(4, 2), malformed])
                self.assertTrue((target == 1).all())

    def test_conflicting_destinations_fail_before_first_copy(self):
        source = self.layer()
        data = torch.zeros((4, 4, 16), dtype=torch.uint8, device=self.device)
        source.mirror(data, [(0, 4, 8)])
        target = torch.ones_like(data)
        with self.assertRaisesRegex(ValueError, "same hot slot"):
            source.gather(target, [(4, 1), (8, 1)])
        self.assertTrue((target == 1).all())
        source.clone([(1, 3)])
        ref = source.pages[1]
        source.release(1)
        self.assertEqual(ref.users, 1)
        source.release(3)
        self.assertEqual(ref.users, 0)

    def test_private_fork_overwrites_row_zero_and_preserves_other_rows(self):
        source = self.layer()
        rows = (
            torch.arange(3 * 4 * 16, device=self.device).to(torch.uint8).view(3, 4, 16)
        )
        source.mirror(rows, [(4, 4, 4)])
        source.clone([(1, 2)])
        source.mirror(rows, [(9, 8, 1)])
        dst = torch.full_like(rows, 255)
        source.gather(dst, [(4 + i, i) for i in range(8)])
        self.assertTrue(torch.equal(dst[0], rows[1]))
        self.assertTrue(torch.equal(dst[1, 0], rows[2, 1]))
        self.assertTrue(torch.equal(dst[1, 1:], rows[1, 1:]))
        source.release(2)
        source.mirror(rows, [(9, 8, 1)])
        with self.assertRaisesRegex(ValueError, "unwritten"):
            source.gather(dst, [(9, 4)])
        with self.assertRaisesRegex(ValueError, "partially written"):
            source.share(2, "incomplete")

    @patch.dict(
        os.environ, HISPARSE_PRIVATE_TAIL_BYTES="128", HISPARSE_ASYNC_SEAL_DEPTH="2"
    )
    def test_existing_prefix_waits_for_chunked_tail_seal(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.private_tail import PrivateTail
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(1024))
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        index = torch.ones((3, 16), dtype=torch.uint8)
        for req_id, value in (("first", 1), ("same", 1), ("different", 2)):
            source = self.layer(tx)
            rows = torch.full((3, 4, 16), value, dtype=torch.uint8)
            if req_id == "first":
                source.mirror(rows, [(4, 4, 4)])
            else:
                source.mirror(rows, [(4, 4, 3)])
                source.mirror(rows, [(7, 7, 1)])
                self.assertIsInstance(source.pages[1].ref, PrivateTail)
                self.assertTrue(source.pages[1].ref.complete)
            worker = PrefixWorker(layout, tx, {"kv": source}, {"index": index}, 3)
            worker.pending = (PrefixPage("shared", (1,), (1,), req_id, 0),)
            worker.flush()
            self.assertNotIsInstance(source.pages[1].ref, PrivateTail)
            self.assertEqual(source.pages[1].owner is None, value == 1)
            self.assertEqual(worker.verified_pages[req_id], 1 if value == 1 else None)
            self.assertEqual(tx.store.window_used, 0)

    def test_second_producer_keeps_its_own_computed_rows(self):
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        key = uuid4().hex
        first = self.layer()
        second = self.layer()
        for source, value in [(first, 1), (second, 2)]:
            rows = torch.full((3, 4, 16), value, dtype=torch.uint8, device=self.device)
            source.mirror(rows, [(4, 4, 4)])
            index = rows[:, 0]
            worker = PrefixWorker(
                layout, self.transfer, {"kv": source}, {"index": index}, 3
            )
            worker.pending = (PrefixPage(key, (1,), (1,), "writer", 0),)
            worker.flush()
        self.assertIsNone(first.pages[1].owner)
        self.assertIsNotNone(second.pages[1].owner)
        target = torch.zeros_like(rows)
        first.gather(target, [(4, 0)])
        second.gather(target, [(4, 1)])
        self.assertTrue((target[0, 0] == 1).all())
        self.assertTrue((target[0, 1] == 2).all())

    def test_same_batch_prefix_candidates(self):
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        key = layout.keys(range(4), uuid4().hex)[0]
        rows = torch.ones((3, 4, 16), dtype=torch.uint8, device=self.device)
        rows[2].fill_(2)
        source = self.layer()
        source.mirror(rows, [(4, 4, 3)])
        self.assertEqual(self.transfer.store.resolve([key]), [None])
        source.mirror(rows, [(7, 7, 1), (8, 8, 4)])
        worker = PrefixWorker(
            layout, self.transfer, {"kv": source}, {"index": rows[:, 0]}, 3
        )
        worker.pending = tuple(
            PrefixPage(key, (block,), (block,), str(block), 0) for block in (1, 2)
        )
        store = self.transfer.store
        with patch.object(
            store, "prefix_candidate", wraps=store.prefix_candidate
        ) as put:
            worker.flush()
            put.assert_called_once_with(key, roles=layout.shards)
        self.assertEqual(worker.verified_pages, {"1": 1, "2": None})
        self.assertIsNone(source.pages[1].owner)
        self.assertIsNotNone(source.pages[2].owner)
        target = torch.zeros_like(rows)
        source.gather(target, [(7, 0), (11, 1)])
        torch.testing.assert_close(target[0, :2], rows[1:3, 3])

    def _flush_after_first_miss(self, worker, barrier):
        store = worker.transfer.store
        method = "resolve_snapshot" if hasattr(store, "resolve_snapshot") else "resolve"
        resolve = getattr(store, method)
        first_lookup = True

        def lookup(keys):
            nonlocal first_lookup
            current = resolve(keys)
            if first_lookup:
                first_lookup = False
                pages = (
                    list(current.values()) if method == "resolve_snapshot" else current
                )
                self.assertEqual(pages, [None])
                barrier.wait()
            return current

        with patch.object(store, method, lookup):
            worker.flush()

    def test_concurrent_prefix_candidates(self):
        from hisparse_onload import PageTransfer

        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        for difference in ("kv", "index", "identical"):
            with self.subTest(difference=difference):
                key, next_key = layout.keys(range(8), uuid4().hex)
                barrier = Barrier(2, timeout=30)
                workers = {}
                values = {}
                for i, writer in enumerate(("a", "b")):
                    transfer = PageTransfer(self.connect())
                    source = self.layer(transfer)
                    kv_byte = 1 + i * (difference == "kv")
                    index_byte = 3 + i * (difference == "index")
                    values[writer] = (kv_byte, index_byte)
                    rows = torch.full(
                        (3, 4, 16), kv_byte, device=self.device, dtype=torch.uint8
                    )
                    index = torch.full_like(rows[:, 0], index_byte)
                    source.mirror(rows, [(4, 4, 8)])
                    workers[writer] = PrefixWorker(
                        layout, transfer, {"kv": source}, {"index": index}, 3
                    )
                    workers[writer].pending = (PrefixPage(key, (1,), (1,), writer, 0),)

                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(self._flush_after_first_miss, worker, barrier)
                        for worker in workers.values()
                    ]
                    for future in futures:
                        future.result()

                (winner,) = self.transfer.store.resolve([key])
                payload = []
                for role in ("source/kv/0", "index/index/0"):
                    with self.transfer.store.acquire_read(winner[role]) as lease:
                        data = bytes(lease.view)
                    self.assertEqual(data, data[:1] * len(data))
                    payload.append(data[0])
                self.assertIn(tuple(payload), values.values())
                for writer, worker in workers.items():
                    matches = values[writer] == tuple(payload)
                    source = worker.sources["kv"]
                    self.assertEqual(source.pages[1].owner is None, matches)
                    self.assertEqual(
                        worker.verified_pages[writer], 1 if matches else None
                    )
                    if not matches:
                        worker.pending = (PrefixPage(next_key, (2,), (2,), writer, 1),)
                        worker.flush()
                        self.assertEqual(
                            self.transfer.store.resolve([next_key]), [None]
                        )

    def test_only_verified_history_can_publish_a_later_step(self):
        for difference in ("kv", "index", "identical"):
            with self.subTest(difference=difference):
                layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
                first_key, next_key = layout.keys(range(8), uuid4().hex)
                workers = {}
                for writer in ("first", "second"):
                    source = self.layer()
                    rows = torch.ones((4, 4, 16), dtype=torch.uint8, device=self.device)
                    index = torch.ones((4, 16), dtype=torch.uint8, device=self.device)
                    if writer == "second" and difference == "kv":
                        rows[1, 0, 0] = 7
                    if writer == "second" and difference == "index":
                        index[1, 0] = 9
                    source.mirror(rows, [(4, 4, 8)])
                    worker = PrefixWorker(
                        layout, self.transfer, {"kv": source}, {"index": index}, 4
                    )
                    workers[writer] = worker
                    worker.pending = (PrefixPage(first_key, (1,), (1,), writer, 0),)
                    worker.flush()
                worker.pending = (PrefixPage(next_key, (2,), (2,), "second", 1),)
                worker.flush()
                (manifest,) = self.transfer.store.resolve([next_key])
                if difference == "identical":
                    self.assertIsNotNone(manifest)
                    self.assertIsNone(source.pages[2].owner)
                    continue
                self.assertIsNone(manifest)
                self.assertIsNotNone(source.pages[1].owner)
                self.assertIsNotNone(source.pages[2].owner)
                original = workers["first"]
                original.pending = (PrefixPage(next_key, (2,), (2,), "first", 1),)
                original.flush()
                self.assertIsNotNone(self.transfer.store.resolve([next_key])[0])
                # A new request hitting this physical local page must verify its bytes.
                worker.load(
                    {
                        "mixed": (
                            PrefixPage(
                                first_key, (1,), (1,), "mixed", 0, verify_only=True
                            ),
                            PrefixPage(next_key, (2,), (2,), "mixed", 1),
                        )
                    }
                )
                self.assertEqual(worker.drain(), ({"mixed"}, {"mixed"}))
                self.assertIsNone(worker.verified_pages["mixed"])

    def test_undrained_worker_rejects_next_step(self):
        from hisparse_onload import DrainError

        from vllm.v1.hisparse.external_source import TransferGuard

        guard = TransferGuard()
        with self.assertRaises(DrainError), guard:
            raise DrainError("injected completion timeout")
        with self.assertRaisesRegex(RuntimeError, "restart"):
            guard.check()

    def test_recoverable_prefix_read_error_affects_only_the_failed_request(self):
        from hisparse_onload import DrainError, PageTransfer
        from hisparse_onload.testing import fixture_store

        transfer = PageTransfer(fixture_store(256))
        layer = self.layer(transfer)
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        index = torch.full((4, 16), 255, dtype=torch.uint8)
        worker = PrefixWorker(layout, transfer, {"kv": layer}, {"index": index}, 4)
        key = "shared"
        shards = {
            "source/kv/0": transfer.store.put("source", bytes(64)),
            "index/index/0": transfer.store.put("index", bytes(range(16))),
        }
        transfer.store.publish_manifest(key, shards, op_id="publish")
        requests = {
            req: (PrefixPage(key, (block,), (block,), req, 0),)
            for req, block in (("failed", 1), ("healthy", 2))
        }
        gather = transfer.gather_batch

        def exhaust_window_then_recover(items, **kwargs):
            if not calls:
                calls.append(1)
                held = transfer.store.begin_write("busy", transfer.store.window_bytes)
                try:
                    return gather(items, **kwargs)
                finally:
                    transfer.store.abort(held)
            return gather(items, **kwargs)

        calls = []
        with patch.object(transfer, "gather_batch", exhaust_window_then_recover):
            worker.load(requests)
        self.assertEqual(worker.drain(), ({"failed", "healthy"}, {"failed"}))
        self.assertEqual(set(layer.pages), {2})
        self.assertEqual(index[2].tolist(), list(range(16)))
        self.assertEqual(transfer.store.window_used, 0)

        from hisparse_onload import DrainedWriteError

        fresh = {"next": (PrefixPage(key, (1,), (1,), "next", 0),)}
        with patch.object(transfer, "gather_batch", side_effect=DrainedWriteError()):
            worker.load(fresh)
        self.assertEqual(worker.drain(), ({"next"}, {"next"}))
        self.assertEqual(set(layer.pages), {2})

        for exc in (DrainError(), PermissionError(), BufferError()):
            fresh = {"unexpected": (PrefixPage(key, (3,), (3,), "unexpected", 0),)}
            with (
                self.subTest(type(exc).__name__),
                patch.object(transfer, "gather_batch", side_effect=exc),
                self.assertRaises(type(exc)),
            ):
                worker.load(fresh)
            self.assertEqual(worker.drain(), (set(), set()))

    def _lease_worker(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import NativeKVFixture, fixture_store

        client = NativeKVFixture()
        store = fixture_store(4096, client=client)
        with patch.dict(os.environ, HISPARSE_STAGED_LEASE_BYTES="1024"):
            transfer = PageTransfer(store, profile=True)
        layer = self.layer(transfer)
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        index = torch.empty((8, 16), dtype=torch.uint8)
        worker = PrefixWorker(layout, transfer, {"kv": layer}, {"index": index}, 8)
        for key in ("a", "b"):
            shards = {
                "source/kv/0": store.put(key + "-source", bytes(range(64))),
                "index/index/0": store.put(key + "-index", bytes(range(16))),
            }
            store.publish_manifest(key, shards, op_id=key + "-publish")
        return worker, layer, client

    def test_prefix_lease_lifetime_spans_aliases_and_independent_bindings(self):
        worker, layer, client = self._lease_worker()
        store = worker.transfer.store
        worker.load(
            {
                req: (PrefixPage(key, (i,), (i,), req, 0),)
                for i, key, req in [(1, "a", "one"), (2, "a", "two"), (3, "b", "other")]
            }
        )
        output = torch.zeros((1, 4, 16), dtype=torch.uint8)
        layer.gather(output, [(4, 0), (8, 1), (12, 2)])
        self.assertEqual(store.window_used, 160)
        layer.clone([(1, 4)])
        layer.release(1)
        layer.release(2)
        self.assertEqual(store.window_used, 160)
        layer.release(4)
        self.assertEqual(store.window_used, 80)
        with patch.object(client, "get_read_only_buffers", side_effect=AssertionError):
            layer.gather(output, [(13, 3)])
        self.assertEqual(output[0, 3].tolist(), list(range(16, 32)))
        layer.release(3)
        self.assertEqual(store.window_used, 0)
        self.assertFalse(any(client.refcounts.values()))
        self.assertTrue(all(store.resolve(["a", "b"])))

    def test_prefix_lease_last_worker_only_and_failed_cache_detach(self):
        worker, layer, client = self._lease_worker()
        tx = worker.transfer
        peer_layer = self.layer(tx)
        peer = PrefixWorker(worker.layout, tx, {"kv": peer_layer}, worker.indexers, 8)
        worker.load({"one": (PrefixPage("a", (1,), (1,), "one", 0),)})
        peer.load({"two": (PrefixPage("a", (2,), (2,), "two", 0),)})
        layer.release(1)
        self.assertEqual(tx.store.window_used, 16)
        with (
            patch.object(tx.lease_cache, "clear", side_effect=RuntimeError("busy")),
            self.assertRaisesRegex(RuntimeError, "busy"),
        ):
            peer_layer.release(2)
        self.assertEqual(sum(client.refcounts.values()), 2)
        self.assertEqual(tx.store.window_used, 16)
        peer_layer.retry_releases()
        self.assertEqual(tx.store.window_used, 0)
        self.assertFalse(any(client.refcounts.values()))
        self.assertFalse(tx._binding_users)

    def test_prefix_lease_retry_keeps_new_retain_after_partial_release(self):
        from hisparse_onload.testing import load_test_sdk

        worker, layer, client = self._lease_worker()
        worker.load({"first": (PrefixPage("a", (1,), (1,), "first", 0),)})
        store = worker.transfer.store
        self.assertEqual(store.window_used, 16)
        decrease = client.decrease_refs

        def fail_one(keys):
            self.assertEqual(store.window_used, 0)
            decrease(keys[:1])
            return keys[1:]

        with (
            patch.object(client, "decrease_refs", side_effect=fail_one),
            self.assertRaises(load_test_sdk().IncompleteRelease),
        ):
            layer.release(1)
        self.assertEqual(layer.retired[-1].binding.readers, 1)
        worker.load({"retry": (PrefixPage("a", (2,), (2,), "retry", 0),)})
        layer.retry_releases()
        self.assertFalse(layer.retired)
        self.assertEqual(store.window_used, 16)
        layer.release(2)
        self.assertEqual(store.window_used, 0)
        self.assertFalse(any(client.refcounts.values()))

    def test_prefix_lease_failed_import_retries_temporary_binding(self):
        from hisparse_onload.testing import load_test_sdk

        worker, layer, client = self._lease_worker()
        transfer = worker.transfer
        gather = transfer.gather_batch

        def fail_after_gather(items, **kwargs):
            gather(items, **kwargs)
            self.assertEqual(transfer.store.window_used, 16)
            raise ValueError("invalid import")

        with (
            patch.object(transfer, "gather_batch", side_effect=fail_after_gather),
            patch.object(client, "decrease_refs", side_effect=TimeoutError),
            self.assertRaises(load_test_sdk().IncompleteRelease),
        ):
            worker.load({"one": (PrefixPage("a", (1,), (1,), "one", 0),)})
        self.assertFalse(layer.pages)
        self.assertEqual(transfer.store.window_used, 0)
        self.assertEqual(len(layer.guard.prefix_releases), 1)
        layer.retry_releases()
        self.assertFalse(layer.guard.prefix_releases)
        self.assertFalse(any(client.refcounts.values()))

    def test_missing_indexer_is_a_failed_receive(self):
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test-model-v1")
        key = uuid4().hex
        ref = self.transfer.store.put(key + "/source", bytes(64))
        self.transfer.store.publish_manifest(
            key, {"source/kv/0": ref}, op_id=key + "/publish"
        )
        layer = self.layer()
        worker = PrefixWorker(
            layout,
            self.transfer,
            {"kv": layer},
            {"index": torch.empty((8, 32), device=self.device)},
            8,
        )
        worker.load({"req": (PrefixPage(key, (1,), (2,), "req", 0),)})
        self.assertEqual(worker.drain(), ({"req"}, {"req"}))
        self.assertFalse(layer.pages)

    def test_partial_retain_preserves_writer_and_isolates_failed_receive(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import NativeKVFixture, fixture_store

        client = NativeKVFixture()
        transfer = PageTransfer(fixture_store(4096, client=client))
        layout = PrefixLayout((0, 4, ("kv",)), (1, 4, ("index",)), "test")
        key = layout.keys(range(4), "test")[0]
        rows = torch.arange(256).to(torch.uint8).view(4, 4, 16)
        index = rows[:, 0].clone()
        source = self.layer(transfer)
        source.mirror(rows, [(4, 4, 4)])
        writer = PrefixWorker(layout, transfer, {"kv": source}, {"index": index}, 4)
        writer.pending = (PrefixPage(key, (1,), (1,), "producer", 0),)
        increase = client.increase_refs

        def partial(keys):
            self.assertEqual(len(keys), 2)
            increase(keys[1:])
            return keys[:1]

        with patch.object(client, "increase_refs", side_effect=partial):
            writer.flush()
        self.assertIsNotNone(source.pages[1].owner)
        self.assertIsNone(writer.verified_pages["producer"])
        self.assertFalse(any(client.refcounts.values()))

        target = self.layer(transfer)
        imported = torch.zeros_like(index)
        reader = PrefixWorker(layout, transfer, {"kv": target}, {"index": imported}, 4)
        attempts = iter((partial, increase))
        with patch.object(
            client, "increase_refs", side_effect=lambda keys: next(attempts)(keys)
        ):
            reader.load(
                {
                    "failed": (PrefixPage(key, (2,), (2,), "failed", 0),),
                    "healthy": (PrefixPage(key, (3,), (3,), "healthy", 0),),
                }
            )
        self.assertEqual(reader.drain(), ({"failed", "healthy"}, {"failed"}))
        self.assertEqual(set(target.pages), {3})
        self.assertEqual(imported[2].count_nonzero().item(), 0)
        torch.testing.assert_close(imported[3], index[1])
        actual = torch.zeros_like(rows)
        target.gather(actual, [(12, 0)])
        source.gather(actual, [(4, 1)])
        torch.testing.assert_close(actual[0, :2], rows[1, :1].expand(2, -1))
        target.release(3)
        self.assertFalse(any(client.refcounts.values()))


if __name__ == "__main__":
    unittest.main()
