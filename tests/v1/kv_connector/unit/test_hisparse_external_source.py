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
    def test_batch_history_publish_and_recover_index(self):
        from vllm.v1.hisparse.external_source import Page

        for mode in ("success", "decline", "exception", "legacy"):
            with self.subTest(mode=mode):
                layer = self.layer()
                owner = object()
                binding = Mock()
                entries = [
                    (b, Page(object(), owner, m, binding=binding, users=1))
                    for b, m in ((5, 15), (3, 1))
                ]
                derived = layer._row_index = Mock(spec=["set", "clear"])
                if mode != "legacy":

                    def install(tx, pairs):
                        self.assertIs(tx, owner)
                        self.assertEqual(dict(pairs), layer.pages)
                        if mode == "exception":
                            raise BufferError("partial optional index")
                        return mode == "success"

                    derived.install_history = install
                layer.install_history(entries)
                self.assertEqual(layer.pages, dict(entries))
                if mode == "exception":
                    self.assertIsNone(layer._row_index)
                    derived.clear.assert_called_once()
                else:
                    self.assertIs(layer._row_index, derived)
                self.assertEqual(derived.set.call_count, 2 if mode in ("legacy", "decline") else 0)
                layer.close()
                self.assertEqual(binding.drop.call_count, 2)

    @patch.dict(
        os.environ,
        HISPARSE_MIRROR_PLAN="1",
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
    )
    def test_layer_rechecks_reused_runs_and_handles_conflicts_before_writing(self):
        from vllm.v1.hisparse.mirror_plan import MirrorRuns

        layer = self.layer()
        kv = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        second = [4, 8, 1]
        runs = MirrorRuns(iter([(0, 4, 1), second]))
        second[1] = 12
        self.assertEqual(list(runs), [(0, 4, 1), (4, 8, 1)])
        validated = runs.single_rows(8, 16, 4)
        self.assertEqual(validated, {1: (0, 0), 2: (0, 4)})
        self.assertIs(runs.single_rows(8, 16, 4), validated)
        self.assertIsNone(runs.single_rows(8, 2, 4))
        self.assertIsNone(runs.single_rows(8, 16, 8))
        layer.mirror(kv, runs)
        with self.assertRaises(IndexError):
            layer.mirror(kv[:1], runs)
        with self.assertRaises(IndexError):
            layer.mirror(kv, iter([(1, 5, 1), (5, 0, 1)]))
        with self.assertRaises(ValueError):
            layer.mirror(kv, iter([(1, 5, 1), (5, 5, 1)]))
        self.assertEqual([page.valid for page in layer.pages.values()], [1, 1])
        layer.mirror(kv, iter([(1, 5, 1), (1, 5, 1), (5, 9, 1)]))
        self.assertEqual([page.valid for page in layer.pages.values()], [3, 3])

    @patch.dict(
        os.environ,
        HISPARSE_MIRROR_PLAN="1",
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
    )
    def test_worker_reuses_only_step_local_group_addresses(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
            HiSparseConnectorWorker,
        )
        from vllm.v1.hisparse.types import HiSparseRowMirror

        w = HiSparseConnectorWorker.__new__(HiSparseConnectorWorker)
        w.is_host_writer = w._mirror_plan = True
        layers = w.external_sources = tuple(self.layer() for _ in range(3))
        w.cache_handles = [
            SimpleNamespace(runtime=SimpleNamespace(device_group_index=group))
            for group in (0, 1, 0)
        ]
        kv = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        w.device_caches = [kv, kv, 255 - kv]
        with patch("torch.cuda.current_stream", return_value=None):
            for row in range(2):
                w._set_row_mirrors(
                    (
                        HiSparseRowMirror((row, row + 4), 4 + row, 1),
                        HiSparseRowMirror((row + 4, row), 8 + row, 1),
                    )
                )
                self.assertEqual(w._mirror_groups, {})
                w._enqueue_row_dma([0, 1])
                first = w._mirror_groups[0]
                w._enqueue_row_dma([2])
                self.assertIs(w._mirror_groups[0], first)
                self.assertIsNot(w._mirror_groups[1], first)
                if not row:
                    layers[2].clone([(1, 3)])
        self.assertEqual(layers[2].pages[3].valid, 1)
        for layer, expected in zip(layers, [kv, kv.flip(0), 255 - kv], strict=True):
            output = torch.empty_like(kv)
            layer.gather(output, [(r + 4, r) for r in (0, 1, 4, 5)])
            self.assertTrue(torch.equal(output[:, :2], expected[:, :2]))
        with self.assertRaises(RuntimeError):
            w._set_row_mirrors(
                (HiSparseRowMirror((0,), 4, 1), HiSparseRowMirror((4, 0), 8, 1))
            )
        w.external_sources = ()
        w._set_row_mirrors((HiSparseRowMirror((4, 0), 8, 1),))
        self.assertIsNone(w._mirror_groups)
        self.assertEqual(w._row_mirror_source_starts.tolist(), [[4, 0]])

    def test_close_readers_before_releasing_session(self):
        from vllm.v1.hisparse.external_source import PageSourcePool

        events = []
        store = SimpleNamespace(release_native_reads=lambda: events.append("release"))
        transfer = SimpleNamespace(
            profile=False,
            store=store,
            close_index_readers=lambda: events.append("readers"),
        )
        PageSourcePool(transfer, SimpleNamespace()).close()
        self.assertEqual(events, ["readers", "release"])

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

    @patch.dict(
        os.environ,
        HISPARSE_INDEX_BATCH_APPEND="1",
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
        HISPARSE_TAIL_BOUNDARIES="1",
        HISPARSE_ASYNC_SEAL_DEPTH="4",
    )
    def test_append_index_is_optional_and_never_delays_seal_publication(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.row_batch import RowIndex
        from hisparse_onload.testing import fixture_store

        kv = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        for action in ("accept", "fallback", "error", "off"):
            with self.subTest(action=action):
                tx = PageTransfer(fixture_store(4096), profile=True)
                tx.merge_tails = tx.scoped_reads = True
                source = self.layer(tx)
                source._batch_append = action != "off"
                index = source._row_index = RowIndex.__new__(RowIndex)
                index.sdk = Mock()
                index.tails, index._lock, index._layout = {}, tx._lock, source.layout
                index.sdk.append_local.return_value = action == "accept"
                if action == "error":
                    index.sdk.append_local.side_effect = RuntimeError(
                        "index unavailable"
                    )
                for row in range(4):
                    source.mirror(kv, [(4 + row, 8 + row, 1), (row, 4 + row, 1)])
                    for block in (1, 2):
                        page = source.pages[block]
                        self.assertEqual(page.valid, (1 << (row + 1)) - 1)
                        if row < 3 and source._row_index is not None:
                            self.assertIs(index.tails[block], page.ref)
                source.guard.poll_seals(drain=True)
                count = dict(accept=2, fallback=2, error=1, off=0)
                self.assertEqual(index.sdk.append_local.call_count, count[action])
                if action == "error":
                    self.assertIsNone(source._row_index)
                    index.sdk.clear.assert_called_once()
                else:
                    self.assertIs(source._row_index, index)
                    self.assertEqual(
                        index.sdk.set_local.call_count, 4 if action == "accept" else 8
                    )
                    self.assertEqual(index.sdk.set.call_count, 2)
                self.assertFalse(index.tails)
                out = torch.empty_like(kv)
                source.gather(out, [(i + 4, i) for i in range(8)])
                torch.testing.assert_close(kv, out)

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

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="512", HISPARSE_TAIL_BATCH="1")
    def test_batched_private_append_excludes_shared_and_sealed_pages(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.private_tail import PrivateTail
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(4096), profile=True)
        source = self.layer(tx)
        kv = torch.arange(192, dtype=torch.uint8).reshape(3, 4, 16)[::2]
        source.mirror(kv, [(0, 4, 1), (4, 8, 1)])
        source.mirror(kv, [(1, 5, 1), (5, 9, 1)])
        self.assertEqual(tx.stats()["write_tail_batch_rows"], 2)
        source.clone([(1, 3)])
        source.mirror(kv, [(2, 6, 1), (6, 10, 1)])
        self.assertEqual(source.pages[3].valid, 3)
        source.mirror(kv, [(3, 7, 1), (7, 11, 1)])
        self.assertEqual(tx.stats()["write_tail_batches"], 1)
        self.assertNotIsInstance(source.pages[1].ref, PrivateTail)
        out = torch.empty_like(kv)
        source.gather(out, [(i + 4, i) for i in range(8)])
        self.assertTrue(torch.equal(kv, out))

    @patch.dict(os.environ, HISPARSE_PRIVATE_TAIL_BYTES="512", HISPARSE_TAIL_BATCH="1")
    def test_failed_tail_batch_does_not_publish_masks(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(4096), profile=True)
        source = self.layer(tx)
        kv = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(kv, [(0, 4, 1), (4, 8, 1)])
        with (
            patch("hisparse_onload.tail_batch.write_blocks", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            source.mirror(kv, [(1, 5, 1), (5, 9, 1)])
        self.assertEqual([page.valid for page in source.pages.values()], [1, 1])
        source.mirror(kv, [(1, 5, 1), (5, 9, 1)])
        self.assertEqual([page.valid for page in source.pages.values()], [3, 3])

    @patch.dict(
        os.environ,
        HISPARSE_PRIVATE_DATA_RECEIPT="0",
        HISPARSE_DECODE_DATA_RECEIPT="1",
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
        HISPARSE_TAIL_BOUNDARIES="1",
        HISPARSE_ASYNC_SEAL_DEPTH="4",
        HISPARSE_SEAL_BATCH="4",
    )
    def test_new_decode_scopes_do_not_change_history_receipts(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import ConfirmedKVFixture, load_test_sdk

        store = load_test_sdk().HiSparseStore(
            ConfirmedKVFixture(), 4096, profile=True, integrity_mode="standard"
        )
        source = self.layer(PageTransfer(store))
        kv = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        for row in range(4):
            source.mirror(kv, [(row, 4 + row, 1), (4 + row, 8 + row, 1)])
        source.guard.poll_seals(drain=True)
        out = torch.empty_like(kv)
        source.gather(out, [(i + 4, i) for i in range(8)])
        self.assertTrue(torch.equal(out, kv))
        stats = store.profile_snapshot()
        if hasattr(store, "private_decode_request"):
            self.assertEqual(stats["write_data_receipts"], 2)
            self.assertFalse(stats.get("write_receipt_set_keys"))
        else:
            self.assertEqual(stats["write_receipt_set_keys"], 2)
        self.assertFalse(store.window_used)

    @patch.dict(
        os.environ,
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
        HISPARSE_TAIL_BOUNDARIES="1",
        HISPARSE_TAIL_SLAB_PAGES="4",
        HISPARSE_ASYNC_SEAL_DEPTH="4",
        HISPARSE_SEAL_BATCH="4",
    )
    def test_tail_batch_handles_new_append_and_complete_rows(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(4096), profile=True)
        source = self.layer(tx)
        kv = torch.arange(192, dtype=torch.uint8).reshape(3, 4, 16)[::2]
        source.mirror(kv, [(0, 4, 1), (4, 8, 1)])
        first = source.pages[1].owner
        second = source.pages[2].owner
        self.assertIsNot(first, second)
        self.assertEqual(tx.tail_pool.used, 128)
        for row in range(1, 4):
            source.mirror(kv, [(4 + row, 8 + row, 1), (row, 4 + row, 1)])
        source.guard.poll_seals(drain=True)
        self.assertIs(source.pages[1].owner, first)
        self.assertIs(source.pages[2].owner, second)
        out = torch.empty_like(kv)
        source.gather(out, [(i + 4, i) for i in range(8)])
        self.assertTrue(torch.equal(kv, out))
        stats = tx.stats()
        self.assertEqual(stats["write_tail_new_pages"], 2)
        self.assertEqual(stats["write_tail_full_pages"], 2)
        self.assertEqual(stats["write_tail_slab_rows"], 8)
        self.assertEqual(stats["seal_groups"], 1)
        self.assertEqual(stats["seal_confirmed"], 2)
        self.assertEqual((tx.tail_pool.used, tx.store.window_used), (0, 0))

    @patch.dict(
        os.environ,
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
        HISPARSE_TAIL_BOUNDARIES="1",
        HISPARSE_TAIL_SLAB_PAGES="4",
        HISPARSE_ASYNC_SEAL_DEPTH="4",
        HISPARSE_SEAL_BATCH="4",
    )
    def test_mixed_last_rows_only_commit_complete_pages(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(4096), profile=True)
        source = self.layer(tx)
        kv = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        for row in range(2):
            source.mirror(kv, [(row, row + 4, 1), (4 + row, row + 8, 1)])
        source.mirror(kv, [(2, 6, 1)])
        source.mirror(kv, [(3, 7, 1), (6, 10, 1)])
        source.guard.poll_seals(drain=True)
        self.assertEqual(tx.stats()["seal_confirmed"], 1)
        self.assertEqual([page.valid for page in source.pages.values()], [15, 7])
        out = torch.empty_like(kv)
        source.gather(out, [(i + 4, i) for i in range(7)])
        torch.testing.assert_close(out.flatten()[:112], kv.flatten()[:112])
        source.mirror(kv, [(7, 11, 1)])
        source.guard.poll_seals(drain=True)
        self.assertEqual(tx.stats()["seal_confirmed"], 2)
        self.assertEqual((tx.tail_pool.used, tx.store.window_used), (0, 0))

    @patch.dict(
        os.environ,
        HISPARSE_PRIVATE_TAIL_BYTES="512",
        HISPARSE_TAIL_BATCH="1",
        HISPARSE_TAIL_BOUNDARIES="1",
        HISPARSE_TAIL_SLAB_PAGES="4",
        HISPARSE_ASYNC_SEAL_DEPTH="4",
    )
    def test_mixed_boundary_and_cow_failure_preserves_old_masks(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import fixture_store

        tx = PageTransfer(fixture_store(4096), profile=True)
        source = self.layer(tx)
        kv = torch.arange(192, dtype=torch.uint8).reshape(3, 4, 16)
        for row in range(3):
            source.mirror(kv, [(row, row + 4, 1), (row + 4, row + 8, 1)])
        source.clone([(2, 3)])
        old = source.pages[2]
        runs = [(3, 7, 1), (7, 11, 1), (8, 16, 1)]

        def fail(*args, **kwargs):
            raise OSError("CoW")

        with patch.object(PageTransfer, "write", fail), self.assertRaises(OSError):
            source.mirror(kv, runs)
        self.assertEqual([p.valid for p in source.pages.values()], [7, 7, 7])
        self.assertNotIn(4, source.pages)
        self.assertFalse(source.guard.writes.seals.jobs)
        source.mirror(kv, runs)
        source.guard.poll_seals(drain=True)
        self.assertEqual(old.users, 1)
        self.assertIs(old, source.pages[3])
        self.assertEqual(old.valid, 7)
        self.assertEqual(tx.stats()["seal_confirmed"], 1)
        self.assertEqual(tx.tail_pool.used, 192)
        source.release(3)
        del old
        self.assertEqual(tx.tail_pool.used, 64)
        out = torch.zeros_like(kv)
        source.gather(out, [(i + 4, i) for i in range(8)] + [(16, 8)])
        self.assertTrue(torch.equal(kv.flatten()[:144], out.flatten()[:144]))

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
        os.environ,
        HISPARSE_PRIVATE_TAIL_BYTES="256",
        HISPARSE_ASYNC_SEAL_DEPTH="2",
        HISPARSE_ASYNC_SEAL_WORKERS="2",
    )
    def test_release_and_share_do_not_drain_an_unrelated_store(self):
        from hisparse_onload import PageTransfer
        from hisparse_onload.testing import NativeKVFixture, fixture_store

        started, allow = Event(), Event()

        class BlockFirstSeal(NativeKVFixture):
            def set_immutable(self, key, value, **options):
                if not started.is_set():
                    started.set()
                    if not allow.wait(5):
                        raise TimeoutError("first seal was not released")
                super().set_immutable(key, value, **options)

        tx = PageTransfer(fixture_store(1024, client=BlockFirstSeal()), profile=True)
        source = self.layer(tx)
        rows = torch.arange(128, dtype=torch.uint8).reshape(2, 4, 16)
        source.mirror(rows, [(0, 4, 3), (4, 8, 3)])
        try:
            source.mirror(rows, [(3, 7, 1)])
            self.assertTrue(started.wait(5))
            source.mirror(rows, [(7, 11, 1)])
            public = source.share(2, "second")
            source.release(2)
            with tx.store.acquire_read(public) as read:
                self.assertEqual(bytes(read.view), bytes(range(64, 128)))
            self.assertTrue(source.pages[1].ref.complete)
            self.assertEqual(tx.stats()["seal_confirmed"], 1)
        finally:
            allow.set()
        source.release(1)
        self.assertEqual(tx.stats()["seal_confirmed"], 2)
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

    def check_native_resolver(self, source, resident):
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
        for _ in range(2):
            runtime.begin_forward()
            slots, counts = cache.resolve_residency(
                ids([0]),
                ids([[6, 8]]),
                ids([[0, 5]]),
                block_size=4,
                num_valid_rows=ids([1]),
                return_valid_counts=True,
            )
            torch.testing.assert_close(counts, ids([2]))
            torch.testing.assert_close(
                raw.view(torch.uint8).view(-1, 16)[slots[0].long()], expected
            )

    def test_runtime_routes_sparse_misses_by_stable_request_slot(self):
        from hisparse_onload import batch_groups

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
        with (
            patch.object(torch.accelerator, "current_stream", return_value=Mock()),
            patch.object(
                batch_groups, "gather_scoped", wraps=batch_groups.gather_scoped
            ) as gather,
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
                        (request, item[4])
                        for _, request, item in gather.call_args.args[0]
                    ],
                    [("31", [(0, 0), (2, 2)]), ("7", [(1, 1)])],
                )
                torch.testing.assert_close(target[0, :3], data[0, :3])
                self.assertTrue((target[0, 3] == 255).all())

            gather.reset_mock()
            with patch("vllm.v1.hisparse.runtime._ubatch_key", return_value=1):
                resolve([99, 7, 31], [1, 0, 1, -1], first_request=1)
                self.assertEqual(
                    [request for _, request, _ in gather.call_args.args[0]], ["31", "7"]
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
