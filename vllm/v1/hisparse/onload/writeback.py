# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write-back of complete or private pages: per-shard commit first, conditional publication afterwards."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from yr.datasystem.hisparse_onload.contract import (
    Access, AckLevel, CommitReceipt, Manifest, ManifestReceipt, RowLayout, ShardRef, Status, Terminal, WriteIntent,
    WriteRange,
)
from yr.datasystem.hisparse_onload.native_backend import digest_bytes


class WritebackError(RuntimeError):
    def __init__(self, status: Status, message: str):
        super().__init__(f"{message}: {status.name}")
        self.status = status


class PageWriter:
    def __init__(self, backend, compatibility_id: str):
        self.backend = backend
        self.compatibility_id = compatibility_id

    def write_shard(self, object_key: str, page_key: str, data: np.ndarray, shared: bool, ack: AckLevel,
                    request_epoch: int, branch_epoch: int = 0) -> CommitReceipt:
        intent = WriteIntent(object_key, page_key, "kv", int(data.size), shared, request_epoch, branch_epoch)
        status, lease = self.backend.begin_write(intent)
        if status != Status.OK:
            raise WritebackError(status, "begin_write")
        status, binding = self.backend.bind(lease, Access.WRITE)
        if status != Status.OK:
            self.backend.abort(lease)
            raise WritebackError(status, "bind")
        layout = RowLayout.linear(1, int(data.size))
        completion = self.backend.write_blocks(binding, layout, layout, [WriteRange(0, 0, 0, 1)], data)
        if completion.terminal != Terminal.OK:
            self.backend.abort(lease)
            raise WritebackError(completion.status, "write_blocks")
        status, receipt = self.backend.commit(lease, int(data.size), digest_bytes(data), ack)
        if status != Status.OK:
            self.backend.abort(lease)
            raise WritebackError(status, "commit")
        return receipt

    def publish(self, page_key: str, valid_tokens: int, shards: Sequence[ShardRef], ack: AckLevel) -> ManifestReceipt:
        status, receipt = self.backend.publish_manifest(Manifest(page_key, self.compatibility_id, valid_tokens, tuple(shards)), ack)
        if status != Status.OK:
            raise WritebackError(status, "publish_manifest")
        return receipt

    def write_shared_page(self, page_key: str, shards: Dict[str, np.ndarray], valid_tokens: int, ack: AckLevel,
                          request_epoch: int, key_of) -> ManifestReceipt:
        receipts = [self.write_shard(key_of(shard), page_key, data, True, ack, request_epoch) for shard, data in shards.items()]
        return self.publish(page_key, valid_tokens, [
            ShardRef(key_of(shard), receipt.content_version, int(shards[shard].size), digest_bytes(shards[shard]))
            for shard, receipt in zip(shards, receipts)
        ], ack)


class PrivateTail:
    """Rows of the request's unfinished last page. Only accepted rows advance the watermark."""

    def __init__(self, writer: PageWriter, object_key: str, page_key: str, page_tokens: int, request_epoch: int):
        self.writer = writer
        self.object_key = object_key
        self.page_key = page_key
        self.page_tokens = page_tokens
        self.request_epoch = request_epoch
        self.buffer = np.zeros(0, dtype=np.uint8)
        self.accepted = 0

    def accept(self, rows: np.ndarray, row_bytes: int, accepted: bool) -> int:
        if accepted:
            self.buffer = np.concatenate([self.buffer, np.ascontiguousarray(rows, dtype=np.uint8)])
            self.accepted = self.buffer.size // row_bytes
        return self.accepted

    def seal(self, ack: AckLevel = AckLevel.OWNER, branch_epoch: int = 0) -> CommitReceipt:
        if self.buffer.size == 0:
            raise WritebackError(Status.INVALID_ARG, "seal without rows")
        receipt = self.writer.write_shard(self.object_key, self.page_key, self.buffer, False, ack,
                                          self.request_epoch, branch_epoch)
        return receipt
