# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

from vllm.distributed.kv_events import KVCacheEvent
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock


class SharedEventQueueBlockPool(BlockPool):
    """A pool that publishes into another pool's live KV event queue.

    The owner rebinds its queue on every drain, so this reads it through the
    owner rather than holding a reference.
    """

    def __init__(self, *args, event_owner: BlockPool, **kwargs) -> None:
        self.released_sources: set[int] | None = None
        self._event_owner = event_owner
        super().__init__(*args, **kwargs)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        blocks = super().get_new_blocks(num_blocks)
        if self.released_sources is not None:
            self.released_sources.update(b.block_id for b in blocks)
        return blocks

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        if self.released_sources is None:
            return super().free_blocks(ordered_blocks, evict_first)
        blocks = tuple(ordered_blocks)
        super().free_blocks(blocks, evict_first)
        self.released_sources.update(
            b.block_id
            for b in blocks
            if (b.pool is None or b.pool is self._weak_self)
            and not b.is_null
            and b.ref_cnt == 0
            and b.block_hash is None
        )

    @property
    def kv_event_queue(self) -> list[KVCacheEvent]:
        return self._event_owner.kv_event_queue

    @kv_event_queue.setter
    def kv_event_queue(self, events: list[KVCacheEvent]) -> None:
        # ``BlockPool.__init__`` seeds an empty queue and ``take_events``
        # swaps in a fresh one; both belong to the owner, which drains it.
        assert not events
