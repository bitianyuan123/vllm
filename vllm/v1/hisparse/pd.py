# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot HiSparse request handoff for the joint DataSystem connector."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.hisparse.external_prefix import PrefixBinding
from vllm.v1.hisparse.external_source import Page

if TYPE_CHECKING:
    from vllm.v1.hisparse.external_prefix import PrefixLayout, PrefixWorker
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass(frozen=True)
class RequestSnapshot:
    ticket: str = field(repr=False)
    length: int
    fingerprint: str
    keys: tuple[str, ...]
    producer: bool


@dataclass(frozen=True)
class Handoff:
    request_id: str
    snapshot: RequestSnapshot
    source: tuple[int, ...]
    index: tuple[int, ...]
    local: int = 0
    exclusive: frozenset[int] = frozenset()

    @classmethod
    def bind(cls, layout, req_id, snapshot, allocation, local=0):
        ids = allocation.get_block_ids()

        def blocks(group, rows):
            count = (snapshot.length + rows - 1) // rows
            result = tuple(ids[group][:count])
            if len(set(result)) != count or min(result) <= 0:
                raise ValueError("Incomplete or aliased HiSparse handoff blocks")
            return result

        exclusive = (
            frozenset(
                block.block_id
                for block in allocation.blocks[layout.source_id]
                if block.ref_cnt == 1 and block.block_hash is None
            )
            if snapshot.producer
            else frozenset()
        )
        return cls(
            req_id,
            snapshot,
            blocks(layout.source_id, layout.source_rows),
            blocks(layout.index_id, layout.index_rows),
            local,
            exclusive,
        )


class HandoffScheduler:
    def __init__(self, layout: PrefixLayout):
        self.layout = layout
        self.requests: dict[str, RequestSnapshot] = {}
        self.offsets: dict[str, int] = {}
        self.receives: dict[str, Handoff] = {}
        self.sent: set[str] = set()

    def _parse(self, request: Request, options):
        producer = options.get("role") == "prefill"
        tokens = request.prompt_token_ids
        if (
            tokens is None
            or len(tokens) == 0
            or request.resumable
            or request.lora_request
            or request.has_encoder_inputs
            or request.prompt_embeds is not None
            or request.skip_reading_external_kv
        ):
            raise ValueError("HiSparse P/D requires a cacheable text prompt")
        if producer:
            if set(options) != {"role"} or request.max_tokens != 1:
                raise ValueError("HiSparse prefill must generate exactly one token")
            length = len(tokens)
            ticket = secrets.token_hex(32)
        else:
            length = options.get("length")
            ticket = options.get("ticket")
            if (
                options.get("role") != "decode"
                or set(options) != {"role", "length", "ticket"}
                or type(length) is not int
                or length < 1
                or len(tokens) - length not in (0, 1)
                or not isinstance(ticket, str)
                or len(ticket) != 64
                or any(char not in "0123456789abcdef" for char in ticket)
            ):
                raise ValueError("Invalid HiSparse decode ticket")
        history = np.ascontiguousarray(tokens[:length], dtype="<u4")
        digest = hashlib.sha256(self.layout.identity)
        digest.update(json.dumps([request.cache_salt, length]).encode())
        digest.update(memoryview(history).cast("B"))
        return RequestSnapshot(
            ticket,
            length,
            digest.hexdigest(),
            self.layout.keys(history, request.cache_salt),
            producer,
        )

    def match(self, request, computed):
        req_id = request.request_id
        params = request.kv_transfer_params or {}
        if "hisparse_pd" not in params:
            return None
        if req_id not in self.requests:
            if not isinstance(params["hisparse_pd"], dict):
                raise ValueError("Invalid HiSparse handoff parameters")
            self.requests[req_id] = self._parse(request, params["hisparse_pd"])
        snap = self.requests[req_id]
        if snap.producer or req_id in self.sent:
            return None
        if computed % self.layout.rows or not 0 <= computed <= snap.length:
            raise ValueError("HiSparse local prefix must cover whole joint pages")
        self.offsets[req_id] = computed
        missing = snap.length - computed
        return missing, bool(missing)

    def allocate(self, req_id, blocks, count):
        if req_id not in self.offsets:
            return None
        offset = self.offsets.pop(req_id)
        snap = self.requests[req_id]
        if count != snap.length - offset:
            raise ValueError("HiSparse handoff length changed during allocation")
        self.receives[req_id] = Handoff.bind(self.layout, req_id, snap, blocks, offset)
        self.sent.add(req_id)
        return snap.length // self.layout.rows

    def commands(self, scheduled, get_blocks):
        offers = []
        for req_id, start, count in scheduled:
            snapshot = self.requests.get(req_id)
            if (
                snapshot
                and snapshot.producer
                and req_id not in self.sent
                and start < snapshot.length <= start + count
            ):
                offers.append(
                    Handoff.bind(self.layout, req_id, snapshot, get_blocks(req_id))
                )
                self.sent.add(req_id)
        receives, self.receives = self.receives, {}
        return tuple(receives.values()), tuple(offers)

    def finish(self, request, store):
        from vllm.v1.request import RequestStatus

        req_id = request.request_id
        snap = self.requests.pop(req_id, None)
        self.receives.pop(req_id, None)
        self.offsets.pop(req_id, None)
        sent = req_id in self.sent
        self.sent.discard(req_id)
        if (
            not snap
            or not snap.producer
            or not sent
            or request.status
            not in (
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_STOPPED,
            )
        ):
            return None
        if store.handoff_status(snap.ticket) != "offered":
            raise RuntimeError("HiSparse prefill did not publish a ready snapshot")
        return {
            "hisparse_pd": {
                "role": "decode",
                "ticket": snap.ticket,
                "length": snap.length,
            }
        }


class _Senders:
    """Reap offers even when no new model steps run on the prefill worker."""

    def __init__(self):
        self.pending = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def add(self, sender):
        with self.lock:
            self.pending[sender] = time.monotonic() + 120
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self._run, daemon=True, name="hisparse-pd"
                )
                self.thread.start()

    def _run(self):
        while not self.stop.wait(0.25):
            with self.lock:
                offers = tuple(self.pending.items())
                if not offers:
                    self.thread = None
                    return
            for sender, deadline in offers:
                try:
                    if time.monotonic() >= deadline:
                        sender.cancel()
                    if sender.poll():
                        with self.lock:
                            del self.pending[sender]
                except (OSError, RuntimeError, BufferError):
                    logger.warning_once("HiSparse handoff retirement pending")

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        for sender in tuple(self.pending):
            sender.close()
            del self.pending[sender]


class PrivateBinding:
    def __init__(self, claim):
        self.claim = claim
        self.transfers = {}
        self.release_reads = None
        self.readers = 1
        self.adopted = False
        self.confirming = False

    def confirm(self):
        self.claim.ack()
        self.confirming = False
        self.adopted = True

    def hold(self):
        self.readers += 1

    def drop(self):
        if self.readers == 1:
            if self.confirming:
                self.confirm()
            if self.release_reads is not None:
                self.release_reads()
                self.release_reads = None
            while self.transfers:
                reader = next(iter(self.transfers))
                self.transfers[reader].discard_host_cache()
                del self.transfers[reader]
            if self.adopted:
                self.claim.release()
            else:
                self.claim.abort()
        self.readers -= 1


def _blocks(command, layout, start):
    for kind, names, blocks, rows in (
        ("source", layout.sources, command.source, layout.source_rows),
        ("index", layout.indexers, command.index, layout.index_rows),
    ):
        for i in range(start // rows, len(blocks)):
            valid = min(rows, command.snapshot.length - i * rows)
            for name in names:
                yield f"{kind}/{name}/{i}", kind, name, blocks[i], valid


class HandoffWorker:
    def __init__(self, prefix: PrefixWorker):
        self.prefix = prefix
        self.senders = _Senders()
        self.pending: tuple[Handoff, ...] = ()
        self.copied_source_bytes = 0
        self.moved_source_bytes = 0
        self.sealed_tail_bytes = 0

    def _metadata(self, snap):
        p = self.prefix
        return dict(
            format="vllm-hisparse-pd-v1",
            length=snap.length,
            fingerprint=snap.fingerprint,
            index_shapes={
                name: [t.shape[0] // p.num_device_blocks, *t.shape[1:], str(t.dtype)]
                for name, t in p.indexers.items()
            },
        )

    def _index_payload(self, name, block, valid):
        p = self.prefix
        raw, physical, packed, pairs, size = p._index(name, block)
        if valid == p.layout.index_rows:
            return raw, physical, packed, pairs, size
        ratio = len(pairs)
        tensor = p.indexers[name]
        rows, remainder = divmod(p.layout.index_rows, ratio)
        if remainder or tensor.dtype != torch.uint8 or tensor[0].numel() != rows * 132:
            raise ValueError("Partial indexer requires DeepSeek V3.2 FP8 (128+4)")
        data = (
            tensor[block * ratio : (block + 1) * ratio]
            .clone(memory_format=torch.contiguous_format)
            .view(ratio, -1)
        )
        for i in range(ratio):
            keep = max(0, min(rows, valid - i * rows))
            data[i, keep * 128 : rows * 128].zero_()
            data[i, rows * 128 + keep * 4 :].zero_()
        return data.view(-1), packed, packed, pairs, size

    def publish(self, cmd):
        from hisparse_onload.pd import HandoffPending, publish_request
        from hisparse_onload.private_tail import PrivateTail

        p = self.prefix
        p.guard.poll_seals(drain=True)
        snap = cmd.snapshot
        keys = snap.keys[: p.verified_pages.get(cmd.request_id) or 0]
        private, moved = {}, []
        store = p.transfer.store
        owner = None
        writer = None
        try:
            for role, kind, name, block, valid in _blocks(
                cmd, p.layout, len(keys) * p.layout.rows
            ):
                if kind == "index":
                    if owner is None:
                        owner = store.private_request()
                    if writer is None:
                        writer = p.transfer.for_store(owner.store, prepare_writes=False)
                    private[role] = (
                        owner,
                        writer.write(role, *self._index_payload(name, block, valid)),
                    )
                    continue
                source = p.sources[name]
                page = source.pages[block]
                mask = (1 << valid) - 1
                if page.valid != mask:
                    raise ValueError("Invalid HiSparse prefill coverage")
                if isinstance(page.ref, PrivateTail):
                    if owner is None:
                        owner = store.private_request()
                    self.sealed_tail_bytes += source.page_bytes
                    ref = owner.put(
                        role,
                        bytes(page.ref.data[: valid * source.row_bytes]).ljust(
                            source.page_bytes, b"\0"
                        ),
                    )
                elif page.users == 1 and page.owner and block in cmd.exclusive:
                    page.transfer.discard_host_cache()
                    private[role] = (page.owner, page.ref)
                    moved.append((source, block))
                    self.moved_source_bytes += page.ref.size
                    continue
                else:
                    if owner is None:
                        owner = store.private_request()
                    with page.transfer.store.acquire_read(page.ref) as lease:
                        ref = owner.put(role, bytes(lease.view))
                    self.copied_source_bytes += page.ref.size
                private[role] = (owner, ref)
        except BaseException as error:
            from hisparse_onload import DrainError

            if isinstance(error, DrainError):
                p.guard.undrained = {cmd.request_id: owner}
            elif owner is not None:
                owner.close()
            raise
        try:
            sender = publish_request(
                store,
                snap.ticket,
                metadata=self._metadata(snap),
                public_keys=keys,
                private=private,
            )
        except HandoffPending as error:
            self.senders.add(error.handle)
            raise
        finally:
            for source, block in moved:
                del source.pages[block]
        self.senders.add(sender)
        logger.info(
            "HiSparse P/D published %d manifests, %d private roles, "
            "cumulative source bytes moved=%d copied=%d sealed=%d",
            len(keys),
            len(private),
            self.moved_source_bytes,
            self.copied_source_bytes,
            self.sealed_tail_bytes,
        )

    def _plan(self, cmd, claim, private, holds):
        from vllm.v1.hisparse.external_prefix import PrefixPage

        p, snap = self.prefix, cmd.snapshot
        layout = p.layout
        public = claim.public_keys
        start = len(public) * layout.rows
        if (
            claim.metadata != self._metadata(snap)
            or public != snap.keys[: len(public)]
            or cmd.local > start
        ):
            raise ValueError("HiSparse history or layout changed")
        entries = tuple(_blocks(cmd, layout, start))
        if set(claim.shards) != {entry[0] for entry in entries}:
            raise ValueError("Missing or extra private HiSparse role")

        index_reads, updates = [], []
        remote = public[cmd.local // layout.rows :]
        if remote and p.transfer.pull is not None:
            holds.callback(
                p.transfer.retain_scoped_reads(
                    (p.transfer.store, ref)
                    for key in remote
                    for ref in claim.public[key].values()
                )
            )
        for i, key in enumerate(public):
            first = i * layout.rows
            stop = first + layout.rows
            page = PrefixPage(
                key,
                cmd.source[first // layout.source_rows : stop // layout.source_rows],
                cmd.index[first // layout.index_rows : stop // layout.index_rows],
                cmd.request_id,
                i,
            )
            shards = claim.public[key]
            if shards.keys() != layout.shards:
                raise ValueError("Incomplete HiSparse public page")
            if first < cmd.local:
                if not p._matches_local(page, shards):
                    raise ValueError("D prefix differs from P")
                continue
            binding = PrefixBinding(claim.detach_public(key))
            holds.callback(p._drop_temporary, binding)
            binding.release_reads = p.transfer.retain_read_cache(
                binding.shards.values()
            )
            for name in layout.sources:
                layer = p.sources[name]
                for pos, block in enumerate(page.source_blocks):
                    ref = shards[f"source/{name}/{pos}"]
                    updates.append(
                        (
                            layer,
                            block,
                            Page(ref, p.transfer, layer.full_mask, binding=binding),
                        )
                    )
            index_reads.extend(
                (p.transfer, cmd.request_id, item)
                for item in p._index_reads([(page, binding)])
            )

        for role, kind, name, block, valid in entries:
            store = claim.store_for(role)
            if store not in private.transfers:
                private.transfers[store] = p.transfer.for_store(store)
            transfer = private.transfers[store]
            ref = claim.shards[role]
            if kind == "source":
                layer = p.sources[name]
                updates.append(
                    (
                        layer,
                        block,
                        Page(ref, transfer, (1 << valid) - 1, binding=private),
                    )
                )
            else:
                raw, physical, packed, pairs, size = p._index(name, block)
                if ref.size != size:
                    raise ValueError("HiSparse private indexer size mismatch")
                index_reads.append(
                    (transfer, cmd.request_id, (ref, raw, packed, physical, pairs))
                )
        for layer, block, page in updates:
            layer._check_page(block)
            if page.ref.size != layer.page_bytes or block in layer.pages:
                raise ValueError("Invalid or busy HiSparse destination page")
        private.release_reads = p.transfer.retain_scoped_reads(
            (claim.store_for(role), ref) for role, ref in claim.shards.items()
        )
        return index_reads, updates

    def _accept(self, cmd):
        from hisparse_onload import DrainError
        from hisparse_onload.batch_groups import gather_scoped
        from hisparse_onload.pd import HandoffPending, claim_request

        p = self.prefix
        nonce = secrets.token_hex(32)
        for attempt in range(3):
            try:
                claim = claim_request(p.transfer.store, cmd.snapshot.ticket, nonce)
                break
            except HandoffPending as error:
                if attempt == 2:
                    p.guard.prefix_releases.append(PrivateBinding(error.handle))
                    raise
        with ExitStack() as holds:
            private = PrivateBinding(claim)
            holds.callback(p._drop_temporary, private)
            try:
                reads, updates = self._plan(cmd, claim, private, holds)
                gather_scoped(reads)
            except DrainError:
                p._undrained_holds.append(holds.pop_all())
                raise
            private.confirming = True
            for attempt in range(3):
                try:
                    private.confirm()
                    break
                except (OSError, RuntimeError, BufferError):
                    if attempt == 2:
                        raise
            installed = []
            try:
                for layer, block, page in updates:
                    page.binding.hold()
                    layer._replace(block, page)
                    installed.append((layer, block))
            except BaseException:
                for layer, block in reversed(installed):
                    layer.release(block)
                raise
            p.verified_pages[cmd.request_id] = len(claim.public_keys)

    def receive(self, cmd):
        from hisparse_onload import DrainedWriteError

        p = self.prefix
        try:
            self._accept(cmd)
        except (KeyError, ValueError, RuntimeError) as error:
            if (
                isinstance(error, RuntimeError)
                and not isinstance(error, DrainedWriteError)
                and type(error).__name__ != "CommitConflict"
            ):
                raise
            if cmd.local == cmd.snapshot.length:
                raise
            p.verified_pages[cmd.request_id] = None
            p.failed.add(cmd.request_id)
        if cmd.local < cmd.snapshot.length:
            p.finished.add(cmd.request_id)
