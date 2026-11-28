"""Scheduler-side logic for the PipeSP connector."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.pipesp.metadata import (
    PipeSPConnectorMetadata,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


class PipeSPConnectorScheduler:
    """Scheduler-side methods for PipeSP connector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.block_size = vllm_config.cache_config.block_size

        self._active: dict[int, int] = {}
        self._src_block_ids: dict[int, list[int]] = {}
        # req_idx (int) → request_id (str) for filtering by scheduler_output
        self._req_idx_to_id: dict[int, str] = {}

        # Hybrid (HMA multi-group): block lists are per group; this rank's chunk
        # blocks are full-attention-only; mamba state bypasses the connector.
        from vllm.pipesp.dual_pool import attention_group
        from vllm.v1.kv_cache_interface import MambaSpec

        self._attn_group_id, _ = attention_group(kv_cache_config)
        # Mamba (non-full-attention) ordinals; state channel fetches state per group
        self._mamba_group_ids = [
            gid
            for gid, g in enumerate(kv_cache_config.kv_cache_groups)
            if isinstance(g.kv_cache_spec, MambaSpec)
        ]
        self._state_block_ids: dict[int, list[int]] = {}

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Return the number of upstream tokens whose KV will be
        loaded from the predecessor rank.

        Prefix tokens count toward computed (positions / seq_len semantics
        follow the stock path), but are allocated no blocks: allocate_slots
        external accounting is exempted by dual_pool.patch_slot_allocation,
        so the block manager allocates only this rank's chunk (full) blocks.
        """
        params = request.kv_transfer_params
        if params and params.get("is_pipesp"):
            prefix_tokens = params.get("prefix_tokens", 0)
            if prefix_tokens > 0:
                return prefix_tokens, False
        return 0, False

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        """Track SP request; allocated blocks are this rank's chunk (full) blocks."""
        params = request.kv_transfer_params or {}
        if not params.get("is_pipesp"):
            return

        req_idx = params.get("req_idx", 0)

        self._active[req_idx] = params.get("prefix_tokens", 0)
        self._req_idx_to_id[req_idx] = request.request_id

        # All allocated blocks are this rank's chunk (full) blocks; prefix region
        # bypasses the allocator. Under HMA, take the full-attention group.
        all_groups = blocks.get_unhashed_block_ids_all_groups()
        self._src_block_ids[req_idx] = all_groups[self._attn_group_id]
        # Running-state block per mamba group (one block per group in none mode)
        if self._mamba_group_ids:
            self._state_block_ids[req_idx] = [
                all_groups[g][-1] for g in self._mamba_group_ids
            ]

        # One-shot guard: prevent re-triggering on preempt + reschedule
        params["is_pipesp"] = False

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # Only include req_idx whose request_id is actually scheduled this step.
        # Prevents cross-step leakage when _active retains entries from earlier
        # allocation events (e.g., under batch_queue depth > 1).
        scheduled_ids = set(scheduler_output.num_scheduled_tokens.keys())
        active_this_step = {
            r_idx: prefix
            for r_idx, prefix in self._active.items()
            if self._req_idx_to_id.get(r_idx) in scheduled_ids
        }
        if len(active_this_step) > 1:
            # Multiple split requests in one step interleave daemon serial gates
            # and deadlock (B's pull waits on A's offload gate while the engine
            # thread blocks on B's layer_ready). Never batch per instance per step
            raise RuntimeError(
                "pipesp: multiple split requests scheduled in one step: "
                f"{sorted(active_this_step)}; the scheduler must not overlap split "
                "requests within an instance (e.g. max_num_seqs=1 or macro dispatch)"
            )
        meta = PipeSPConnectorMetadata(
            active_req_indices=list(active_this_step.keys()),
            prefix_tokens=active_this_step,
            src_block_ids={
                r: self._src_block_ids[r]
                for r in active_this_step
                if r in self._src_block_ids
            },
            state_block_ids={
                r: self._state_block_ids[r]
                for r in active_this_step
                if r in self._state_block_ids
            },
            req_ids={
                r: self._req_idx_to_id[r]
                for r in active_this_step
                if r in self._req_idx_to_id
            },
        )
        # Drop entries we just emitted; keep any not-yet-scheduled ones for
        # a later step (should be rare, but safer than clearing wholesale).
        for r_idx in active_this_step:
            self._active.pop(r_idx, None)
            self._src_block_ids.pop(r_idx, None)
            self._state_block_ids.pop(r_idx, None)
            self._req_idx_to_id.pop(r_idx, None)
        return meta

    def request_finished(
        self,
        request: Request,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Deferred reclamation for pipesp requests (marked by req_idx in params):
        released after the worker-side get_finished reports daemon drain.
        Block list unused; single-group and HMA multi-group entries both land here."""
        params = request.kv_transfer_params or {}
        if params.get("req_idx") is not None:
            return True, None
        return False, None
