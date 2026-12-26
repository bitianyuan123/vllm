# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connector boundary for HiSparse scheduler and worker state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.stats import (
    HiSparseKVConnectorStats,
    HiSparsePromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.external_prefix import PrefixLayout, PrefixPage, PrefixScheduler
from vllm.v1.hisparse.external_source import source_store_config
from vllm.v1.hisparse.graph_policy import requires_piecewise
from vllm.v1.hisparse.layout import get_hisparse_steady_state_concurrency
from vllm.v1.hisparse.pd import Handoff, HandoffScheduler
from vllm.v1.hisparse.source_config import source_options, uses_external_prefix
from vllm.v1.hisparse.types import (
    HiSparseResidencyUpdate,
    HiSparseRowMirror,
    HiSparseTransferCommand,
)
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass
class HiSparseConnectorMetadata(KVConnectorMetadata):
    command: HiSparseTransferCommand | None
    host_cow_copies: tuple[KVCacheBlockCopy, ...]
    host_block_ids: tuple[int, ...]
    row_mirrors: dict[str, tuple[HiSparseRowMirror, ...]]
    all_context_pages_on_device: bool
    residency_updates: dict[str, HiSparseResidencyUpdate]
    prefix_loads: dict[str, tuple[PrefixPage, ...]] | None = None
    prefix_saves: tuple[PrefixPage, ...] = ()
    released_sources: tuple[int, ...] = ()
    finished_prefix_requests: tuple[str, ...] = ()
    pd_receives: tuple[Handoff, ...] = ()
    pd_offers: tuple[Handoff, ...] = ()
    pd_extents: tuple[tuple[int, ...], ...] = ()


@dataclass
class HiSparseConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    enqueued_transfer_counts: dict[int, int]
    completed_transfer_counts: dict[int, int]
    completed_host_cow_dst_ids: tuple[int, ...] = ()

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, HiSparseConnectorWorkerMetadata)

        def add_counts(first: dict[int, int], second: dict[int, int]) -> dict[int, int]:
            combined = first.copy()
            for transfer_id, count in second.items():
                combined[transfer_id] = combined.get(transfer_id, 0) + count
            return combined

        return HiSparseConnectorWorkerMetadata(
            enqueued_transfer_counts=add_counts(
                self.enqueued_transfer_counts, other.enqueued_transfer_counts
            ),
            completed_transfer_counts=add_counts(
                self.completed_transfer_counts, other.completed_transfer_counts
            ),
            # Every worker runs the same copies, so a union is the ack.
            completed_host_cow_dst_ids=tuple(
                {*self.completed_host_cow_dst_ids, *other.completed_host_cow_dst_ids}
            ),
        )


class HiSparseConnectorScheduler:
    def __init__(
        self,
        *,
        async_speculative: bool,
        draft_kv_lookahead: int = 0,
        import_step_tokens: int = 0,
    ) -> None:
        self.coordinator: HiSparseCoordinator | None = None
        self.async_speculative = async_speculative
        self.draft_kv_lookahead = draft_kv_lookahead
        self.import_step_tokens = import_step_tokens
        self.requests: dict[str, Request] = {}
        self.external: PrefixScheduler | None = None
        self.handoff: HandoffScheduler | None = None
        self.released_sources: set[int] | None = None

    def bind_coordinator(self, coordinator: HiSparseCoordinator) -> None:
        assert self.coordinator is None
        self.coordinator = coordinator

    def get_kv_connector_stats(self) -> HiSparseKVConnectorStats | None:
        if self.coordinator is None:
            return None
        host_pool = self.coordinator.get_host_block_pool()
        assert host_pool is not None
        stats = HiSparseKVConnectorStats()
        stats.record_host_usage(
            host_pool.get_usage(), len(self.coordinator.pending_transfers)
        )
        if host_pool.metrics_collector is not None:
            stats.record_host_evictions(host_pool.metrics_collector.drain_events())
        return stats

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> HiSparseConnectorMetadata:
        assert self.coordinator is not None
        # HiSparse rebinds worker state every step, so the load must start
        # before the forward rather than being deferred to post-forward.
        scheduler_output.has_sync_kv_loads = True
        num_computed_tokens = {
            request.req_id: request.num_computed_tokens
            for request in scheduler_output.scheduled_new_reqs
        }
        num_computed_tokens.update(
            zip(
                scheduler_output.scheduled_cached_reqs.req_ids,
                scheduler_output.scheduled_cached_reqs.num_computed_tokens,
            )
        )
        scheduled_requests = tuple(
            (
                request_id,
                num_computed_tokens[request_id],
                scheduled_count,
            )
            for request_id, scheduled_count in (
                scheduler_output.num_scheduled_tokens.items()
            )
        )
        # Runs first: it plans this step's transfers and residency changes.
        self.coordinator.advance_scheduled(
            (
                request_id,
                min(start + count, self.requests[request_id].num_tokens),
            )
            for request_id, start, count in scheduled_requests
        )
        command = self.coordinator.build_transfer_command()
        host_cow_copies = self.coordinator.take_host_cow_copies()
        host_group_id = self.coordinator.host_group_id
        assert host_group_id is not None
        host_block_ids = [
            block_id
            for request in scheduler_output.scheduled_new_reqs
            for block_id in request.block_ids[host_group_id]
        ]
        for new_block_ids in scheduler_output.scheduled_cached_reqs.new_block_ids:
            if new_block_ids is not None:
                host_block_ids.extend(new_block_ids[host_group_id])
        row_mirrors = {}
        for request_id, scheduled_start, scheduled_count in scheduled_requests:
            mirror_start = scheduled_start
            if self.async_speculative:
                mirror_start = max(
                    0,
                    scheduled_start - self.requests[request_id].num_output_placeholders,
                )
            row_mirrors[request_id] = self.coordinator.build_row_mirrors(
                (
                    (
                        request_id,
                        mirror_start,
                        scheduled_count
                        + scheduled_start
                        - mirror_start
                        + self.draft_kv_lookahead,
                    ),
                ),
            )
        loads, saves, releases = (None, (), ())
        if self.external is not None:
            loads, saves = self.external.commands(self.requests, scheduled_requests)
        receives, offers, extents = (), (), ()
        if self.handoff is not None:
            assert self.external is not None and self.external.manager is not None
            get_blocks = self.external.manager.get_blocks
            receives, offers = self.handoff.commands(scheduled_requests, get_blocks)
            extents = self.handoff.mirror_runs(scheduled_requests, get_blocks)
        if self.released_sources:
            releases = tuple(self.released_sources)
            self.released_sources.clear()
        return HiSparseConnectorMetadata(
            command,
            host_cow_copies,
            tuple(host_block_ids),
            row_mirrors,
            self.coordinator.all_context_pages_on_device(scheduled_requests),
            self.coordinator.take_residency_updates(
                scheduler_output.num_scheduled_tokens
            ),
            loads,
            saves,
            releases,
            tuple(scheduler_output.finished_req_ids)
            if self.external is not None
            else (),
            receives,
            offers,
            extents,
        )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.coordinator is not None
        if self.external is not None:
            self.external.failed.update(
                req
                for req in connector_output.failed_recving or ()
                if req in self.requests
            )
        for request_id in connector_output.finished_recving or ():
            self.coordinator.finish_host_import(
                request_id,
                failed=request_id in connector_output.failed_recving,
                restore=request_id in self.requests,
            )
        metadata = connector_output.kv_connector_worker_meta
        if metadata is None:
            return
        assert isinstance(metadata, HiSparseConnectorWorkerMetadata)
        self.coordinator.free_completed_host_cow_copies(
            metadata.completed_host_cow_dst_ids
        )
        self.coordinator.update_transfers(
            metadata.enqueued_transfer_counts,
            metadata.completed_transfer_counts,
        )


class HiSparseConnector(KVConnectorBase_V1, SupportsHMA):
    """Join the scheduler coordinator to the worker's transfer engine."""

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        return requires_piecewise(extra_config)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str:
        return "BLHNC" if vllm_config.model_config.use_mla else "BLNHC"

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        config = source_store_config(vllm_config)
        joint_prefix = config is not None and uses_external_prefix(vllm_config)
        if (
            config is not None
            and not joint_prefix
            and vllm_config.cache_config.enable_prefix_caching
        ):
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
                get_offloading_group_ids,
            )

            groups = kv_cache_config.kv_cache_groups
            hosts = [i for i, group in enumerate(groups) if group.host_resident]
            indexers = get_offloading_group_ids(kv_cache_config)
            if (
                len(hosts) != 1
                or not groups[hosts[0]].prefix_cacheable
                or not indexers
                or hosts[0] in indexers
            ):
                raise ValueError(
                    "HiSparse offloader mode requires one prefix-cacheable "
                    "host group and an indexer group."
                )
        self.connector_scheduler: HiSparseConnectorScheduler | None = None
        self.connector_worker: HiSparseConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            speculative_config = vllm_config.speculative_config
            self.connector_scheduler = HiSparseConnectorScheduler(
                async_speculative=bool(
                    vllm_config.scheduler_config.async_scheduling
                    and speculative_config is not None
                ),
                draft_kv_lookahead=vllm_config.num_lookahead_tokens,
                import_step_tokens=(
                    1
                    + vllm_config.num_speculative_tokens
                    + vllm_config.num_lookahead_tokens
                    if vllm_config.num_speculative_tokens
                    else 0
                ),
            )
            if config is not None:
                self.connector_scheduler.released_sources = set()
            if joint_prefix:
                from hisparse_onload import open_store

                layout = PrefixLayout.from_config(vllm_config, kv_cache_config)
                self.connector_scheduler.external = PrefixScheduler(
                    open_store(config, require_prefix_candidate=True, host_only=True),
                    layout,
                )
                options = source_options(vllm_config.kv_transfer_config)
                if options and options.get("hisparse_pd_handoff"):
                    self.connector_scheduler.handoff = HandoffScheduler(layout)
            max_model_len = vllm_config.model_config.max_model_len
            steady_concurrency = get_hisparse_steady_state_concurrency(
                vllm_config, kv_cache_config
            )
            logger.info_once(
                "HiSparse steady-state maximum concurrency for %s tokens per "
                "request: %.2fx (running requests reading from host).",
                f"{max_model_len:,}",
                steady_concurrency,
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = HiSparseConnectorWorker(
                vllm_config, kv_cache_config
            )
        else:
            raise ValueError(f"Unsupported KV connector role: {role}")

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        assert self.connector_scheduler is not None
        if self.connector_scheduler.external is not None:
            self.connector_scheduler.external.manager = kv_cache_manager
        self.connector_scheduler.bind_coordinator(
            get_hisparse_coordinator(
                kv_cache_manager,
                import_step_tokens=self.connector_scheduler.import_step_tokens,
                num_reprefillable_tokens=self._vllm_config.num_reprefillable_tokens,
            )
        )

        if self.connector_scheduler.released_sources is not None:
            coordinator = self.connector_scheduler.coordinator
            assert coordinator is not None and coordinator.host_manager is not None
            pool = coordinator.host_manager.block_pool
            if not isinstance(pool, SharedEventQueueBlockPool):
                raise ValueError("External HiSparse requires host block release events")
            if self.connector_scheduler.handoff is not None:
                self.connector_scheduler.handoff.bind(kv_cache_manager, coordinator)
            coordinator.prompt_prefix_only = True
            pool.released_sources = self.connector_scheduler.released_sources

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def has_pending_push_work(self) -> bool:
        assert self.connector_scheduler is not None
        assert self.connector_scheduler.coordinator is not None
        external = self.connector_scheduler.external
        return (
            bool(self.connector_scheduler.released_sources)
            or bool(external and external.loads)
            or bool(
                self.connector_scheduler.handoff
                and self.connector_scheduler.handoff.receives
            )
            or self.connector_scheduler.coordinator.has_pending_work()
        )

    def has_pending_block_frees(self) -> bool:
        assert self.connector_scheduler is not None
        assert self.connector_scheduler.coordinator is not None
        return self.connector_scheduler.coordinator.has_pending_block_frees()

    def finish_forward(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.finish_forward()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def reset_capture_state(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.reset_hot_state()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is not None:
            return self.connector_worker.get_kv_connector_stats()
        if self.connector_scheduler is not None:
            return self.connector_scheduler.get_kv_connector_stats()
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            HiSparseKVConnectorStats(data=data)
            if data is not None
            else HiSparseKVConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return HiSparsePromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, HiSparseConnectorMetadata)
        request_state_indices = kwargs.get("request_state_indices")
        assert request_state_indices is None or isinstance(
            request_state_indices, torch.Tensor
        )
        request_ids = kwargs.get("request_ids")
        assert request_ids is None or isinstance(request_ids, list)
        attn_metadata = kwargs.get("attn_metadata")
        assert attn_metadata is None or isinstance(attn_metadata, dict)
        num_tokens = int(kwargs.get("num_tokens") or 0)
        self.connector_worker.start_step(
            metadata, request_state_indices, request_ids, num_tokens=num_tokens
        )
        self.connector_worker.prepare_forward(
            attn_metadata, num_tokens, len(request_ids or ())
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        assert self.connector_worker is not None
        enqueued, completed = self.connector_worker.take_transfer_updates()
        host_copies = self.connector_worker.take_completed_host_cow_copies()
        if not enqueued and not completed and not host_copies:
            return None
        return HiSparseConnectorWorkerMetadata(
            enqueued_transfer_counts={transfer_id: 1 for transfer_id in enqueued},
            completed_transfer_counts={transfer_id: 1 for transfer_id in completed},
            completed_host_cow_dst_ids=tuple(host_copies),
        )

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        external = self.connector_scheduler.external
        handoff = self.connector_scheduler.handoff
        if handoff is not None:
            pd_match = handoff.match(request, num_computed_tokens)
            if snapshot := handoff.requests.get(request.request_id):
                assert external is not None
                external.keys[request.request_id] = snapshot.keys
            if pd_match is not None:
                return pd_match
        elif "hisparse_pd" in (getattr(request, "kv_transfer_params", None) or {}):
            raise ValueError("HiSparse P/D handoff is not enabled")
        return external.match(request, num_computed_tokens) if external else (0, False)

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        assert self.connector_scheduler is not None
        external = self.connector_scheduler.external
        if external is None:
            return ()
        return external.layout.source_id, external.layout.index_id

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        prefix = self.connector_worker.prefix
        if prefix is None:
            return super().get_transfer_results(finished_req_ids)
        finished, failed = prefix.drain()
        return KVConnectorTransferResults(
            finished_recving=finished, failed_recving=failed
        )

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        assert self.connector_scheduler is not None
        external = self.connector_scheduler.external
        if external is not None:
            handoff = self.connector_scheduler.handoff
            pages = (
                handoff.allocate(request.request_id, blocks, num_external_tokens)
                if handoff is not None
                else None
            )
            if pages is not None:
                external.sent_pages[request.request_id] = pages
            else:
                external.allocate(request, blocks, num_external_tokens)
        self.connector_scheduler.requests[request.request_id] = request

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        if self.connector_scheduler.external is not None:
            self.connector_scheduler.external.finish(request.request_id)
        self.connector_scheduler.requests.pop(request.request_id, None)
        handoff = self.connector_scheduler.handoff
        if handoff is not None:
            assert self.connector_scheduler.external is not None
            return False, handoff.finish(
                request, self.connector_scheduler.external.store
            )
        return False, None
