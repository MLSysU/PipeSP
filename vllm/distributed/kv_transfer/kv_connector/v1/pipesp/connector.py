"""PipeSPConnector"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.pipesp.metadata import (
    PipeSPConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.pipesp.scheduler import (
    PipeSPConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.pipesp.worker import (
    PipeSPConnectorWorker,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class PipeSPConnector(KVConnectorBase_V1, SupportsHMA):
    """PipeSP connector facade, delegates to scheduler / worker.

    SupportsHMA: a hard startup requirement for hybrid models (multiple HMA
    groups); only full-attention groups use this connector; mamba groups bypass.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self.kv_cache_config = kv_cache_config

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler: PipeSPConnectorScheduler | None = (
                PipeSPConnectorScheduler(vllm_config, kv_cache_config)
            )
            self.connector_worker: PipeSPConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = PipeSPConnectorWorker(vllm_config, kv_cache_config)

    # ---- Scheduler-side methods ----

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """HMA entry: same deferred-reclaim semantics; block list unused."""
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    # ---- Worker-side methods ----

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def prepare_cp_state(
        self,
        layer_name: str,
        conv_state: torch.Tensor,
        state_index: torch.Tensor,
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.prepare_cp_state(layer_name, conv_state, state_index)

    def mark_state_window(self, layer_name: str) -> None:
        if self.connector_worker is not None:
            self.connector_worker.mark_state_window(layer_name)

    def load_cp_state(
        self,
        layer_name: str,
        ssm_state: torch.Tensor,
        state_index: torch.Tensor,
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.load_cp_state(layer_name, ssm_state, state_index)

    def mark_state_ready(self, layer_name: str) -> None:
        if self.connector_worker is not None:
            self.connector_worker.mark_state_ready(layer_name)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        if self.connector_worker is not None and isinstance(
            connector_metadata, PipeSPConnectorMetadata
        ):
            self.connector_worker.bind_metadata(connector_metadata)
        # Also store on base class for has_connector_metadata()
        self._connector_metadata = connector_metadata

    def has_connector_metadata(self) -> bool:
        if self.connector_worker is not None:
            return self.connector_worker._metadata is not None
        return self._connector_metadata is not None

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, PipeSPConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata, forward_context)

    def wait_for_layer_load(self, layer_name: str) -> None:
        assert self.connector_worker is not None
        self.connector_worker.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        if self.connector_worker is not None:
            self.connector_worker.save_kv_layer(layer_name, kv_layer, attn_metadata)

    def wait_for_save(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.wait_for_save()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.connector_worker is not None:
            return self.connector_worker.get_finished(finished_req_ids)
        return None, None

    def clear_connector_metadata(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.clear_metadata()
        self._connector_metadata = None

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        return False
