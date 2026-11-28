"""Worker-side logic for the PipeSP connector."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.pipesp.metadata import (
    PipeSPConnectorMetadata,
    _export_cuda_event_ipc_handle,
    _get_cuda_ipc_meta,
    _get_raw_cuda_ipc_handle,
    _layer_name_to_id,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.config import VllmConfig
    from vllm.pipesp.client import DaemonClient
    from vllm.pipesp.daemon_launcher import KV_Transfer_Worker_Handle
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class PipeSPConnectorWorker:
    """Worker-side methods for PipeSP connector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config

        self._instance_id = int(os.environ.get("VLLM_INSTANCE_ID", "0"))
        self._worker_id = int(os.environ.get("RANK", "0"))
        self._transport = os.environ.get("PIPESP_TRANSPORT", "pcie")
        self._pp_size = int(
            getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1)
        )
        # pp_stage must come from vLLM's actual PP group rank, not env: within one
        # entrypoint process, K PP workers share env (fixed); same for tp_rank.
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        self._pp_stage = get_pp_group().rank_in_group
        self._tp_rank = get_tp_group().rank_in_group
        self._tp_size = int(
            getattr(vllm_config.parallel_config, "tensor_parallel_size", 1)
        )
        self._num_instances = int(os.environ.get("PIPESP_NUM_INSTANCES", "1"))
        # Total layers in the full model; equals local num_layers when PP=1
        self._total_num_layers = int(
            vllm_config.model_config.get_total_num_hidden_layers()
        )
        # Global start layer id of this stage; must use vLLM's get_pp_indices(),
        # which supports custom VLLM_PP_LAYER_PARTITION splits and, for uneven
        # counts, puts the remainder on the last 2..N stages (not pp_rank*L/pp_size).
        from vllm.distributed.utils import get_pp_indices

        start, end = get_pp_indices(
            self._total_num_layers, self._pp_stage, self._pp_size
        )
        self._first_global_layer = start

        # Dual-pool layout is derived from KVCacheConfig; enabling pipesp injects
        # exactly 2 KVCacheTensors, one shared pool for even and odd layers.
        # Hybrid models pool only full-attention groups; mamba state bypasses it.
        from vllm.pipesp.dual_pool import (
            attention_group,
            layer_ordinals,
            layout_from_config,
        )

        _, attn_group = attention_group(kv_cache_config)
        self._attn_layer_names = set(attn_group.layer_names)
        self._attn_spec = attn_group.kv_cache_spec
        # Registered-layer global id -> ordinal: basis for event array indices
        # and dual-pool slice numbering (registered ids are non-contiguous for hybrid)
        self._layer_ordinals = layer_ordinals(attn_group.layer_names)
        self._attn_layer_ids = sorted(self._layer_ordinals)
        layout = layout_from_config(
            kv_cache_config,
            len(attn_group.layer_names),
            attn_group.kv_cache_spec.page_size_bytes,
            self._attn_layer_names,
        )
        self._pool_prefix_blocks = layout.prefix_blocks
        self._pool_full_blocks = layout.full_blocks

        # State channel (hybrid linear-layer chained correction): linear-layer
        # ordinals (event/slot array indices), ordinal -> mamba group ordinal
        # (running-state per group), page layout; dense = empty, all hooks no-op
        from vllm.v1.kv_cache_interface import MambaSpec

        mamba_groups = [
            g
            for g in kv_cache_config.kv_cache_groups
            if isinstance(g.kv_cache_spec, MambaSpec)
        ]
        state_layer_names = sorted(
            (n for g in mamba_groups for n in g.layer_names),
            key=_layer_name_to_id,
        )
        self._state_layer_names = set(state_layer_names)
        self._state_layer_ids = [_layer_name_to_id(n) for n in state_layer_names]
        self._state_ordinals = {
            gid: pos for pos, gid in enumerate(self._state_layer_ids)
        }
        self._state_layer_group: list[int] = []
        for gid in self._state_layer_ids:
            for group_pos, g in enumerate(mamba_groups):
                if any(_layer_name_to_id(n) == gid for n in g.layer_names):
                    self._state_layer_group.append(group_pos)
                    break
        if mamba_groups:
            spec = mamba_groups[0].kv_cache_spec
            conv_shape, ssm_shape = spec.shapes
            self._conv_bytes = math.prod(conv_shape) * spec.dtypes[0].itemsize
            self._ssm_bytes = math.prod(ssm_shape) * spec.dtypes[1].itemsize
            self._state_page_bytes = spec.page_size_bytes
        # State-channel resources are allocated in register_kv_caches (needs CUDA)
        self._state_staging: list[torch.Tensor] = []
        self._window_ready_events: list[torch.cuda.Event] = []
        self._state_ready_events: list[torch.cuda.Event] = []
        self._window_arrived_events: list[torch.cuda.Event] = []
        self._state_arrived_events: list[torch.cuda.Event] = []

        self._compute_events: list[torch.cuda.Event] = []
        self._load_done_events: list[torch.cuda.Event] = []
        self._offload_done_events: list[torch.cuda.Event] = []
        self._block_size: int | None = None
        self._metadata: PipeSPConnectorMetadata | None = None
        # Device tensor cache of chunk block ids (constant across layers per request)
        self._chunk_ids_dev: dict[int, torch.Tensor] = {}
        # Deferred reclamation: engine request_id -> req_idx map, pending-drain
        # set, and req_idx drained daemon-side (piggybacked on layer_ready replies)
        self._sp_req_ids: dict[str, int] = {}
        self._pending_finished: set[str] = set()
        self._transfer_done_reqs: set[int] = set()
        # req_idx whose relay state was injected (once per request; removed on
        # drain). Persists across steps: later chunked-prefill steps must not re-inject
        self._sp_state_injected: set[int] = set()

        # Spawn daemon sidecar process
        from vllm.pipesp.daemon_launcher import launch_process

        daemon_base = int(os.environ.get("PIPESP_DAEMON_BASE_PORT", "0"))
        node_id = os.environ.get("PIPESP_NODE_ID", "0")
        if daemon_base > 0:
            peer_port = (
                daemon_base
                + (self._pp_stage * self._num_instances + self._instance_id) * 2
            )
        else:
            peer_port = int(os.environ.get("PIPESP_PEER_PORT", "0"))
        shm_name = f"pipesp_shm_pp{self._pp_stage}_node{node_id}"

        self._kv_transfer_worker_handle: KV_Transfer_Worker_Handle = launch_process(
            instance_id=self._instance_id,
            worker_id=self._worker_id,
            pp_rank=self._pp_stage,
            pp_size=self._pp_size,
            peer_listen_port=peer_port,
            shm_name=shm_name,
            transport=self._transport,
        )

        # Connect DaemonClient
        from vllm.pipesp.client import DaemonClient

        tcp_addr = self._kv_transfer_worker_handle.tcp_addr
        self.kv_transfer_worker: DaemonClient = DaemonClient(tcp_addr)
        logger.info(
            "PipeSPConnectorWorker connected to daemon at %s",
            tcp_addr,
        )

        # Macro registration is deferred to register_kv_caches: attention-pool
        # block size (HMA-page-aligned real value) is known only there; macro's
        # split and block counts must use it, else cross-instance copies misalign.
        self._macro_addr = os.environ.get("PIPESP_MACRO_ADDR", "")

    def _register_with_macro(
        self,
        macro_addr: str,
        pool_handles: dict[str, str],
        pool_handle_offsets: dict[str, int],
    ) -> None:
        """Register self with macro instance and collect peer info for daemon."""
        import zmq

        from vllm.pipesp.daemon_ipc import physical_gpu_id
        from vllm.pipesp.messages import (
            MsgMacroRegister,
            Op,
            PeerEntry,
            deserialize,
            serialize,
        )

        def forward_peer(peer: PeerEntry) -> None:
            self.kv_transfer_worker.push_peer_info(
                instance_id=peer.instance_id,
                gpu_id=peer.gpu_id,
                daemon_address=peer.daemon_address,
                pp_rank=peer.pp_rank,
            )
            if peer.pool_handles:
                self.kv_transfer_worker.push_peer_kv_handles(peer)

        peer_listen_port = self._kv_transfer_worker_handle.port
        # Multi-node: env injects daemon_host as the node's reachable IP; else localhost
        daemon_host = os.environ.get("PIPESP_DAEMON_HOST", "127.0.0.1")
        my_daemon_addr = f"tcp://{daemon_host}:{peer_listen_port}"
        gpu_id = physical_gpu_id(torch.cuda.current_device())

        instance_port = os.environ.get("PIPESP_INSTANCE_PORT", "")
        my_entrypoint_addr = f"tcp://127.0.0.1:{instance_port}" if instance_port else ""

        ctx = zmq.Context.instance()
        dealer = ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.setsockopt(zmq.SNDHWM, 10000)
        dealer.setsockopt(zmq.RCVHWM, 10000)
        dealer.connect(macro_addr)

        try:
            dealer.send(
                serialize(
                    MsgMacroRegister(
                        instance_id=self._instance_id,
                        gpu_id=gpu_id,
                        daemon_address=my_daemon_addr,
                        entrypoint_address=my_entrypoint_addr,
                        pp_rank=self._pp_stage,
                        pp_size=self._pp_size,
                        tp_rank=self._tp_rank,
                        tp_size=self._tp_size,
                        daemon_host=daemon_host,
                        attn_block_size=self._block_size or 0,
                        pool_handles=dict(pool_handles),
                        pool_handle_offsets=dict(pool_handle_offsets),
                    )
                )
            )

            forwarded = 0
            # Macro already filters by (pp, tp) group; send only N-1 same-group peers
            need = self._num_instances - 1

            # First message is always MsgMacroPeerList (current same-group peers)
            first = deserialize(dealer.recv())
            if first.op != Op.MACRO_PEER_LIST:
                raise RuntimeError(f"macro: expected MACRO_PEER_LIST, got {first.op}")
            for peer in first.peers:
                forward_peer(peer)
                forwarded += 1

            # Then one MsgMacroPeerJoined per message until all peers are collected
            while forwarded < need:
                msg = deserialize(dealer.recv())
                if msg.op != Op.MACRO_PEER_JOINED:
                    raise RuntimeError(
                        f"macro: expected MACRO_PEER_JOINED, got {msg.op}"
                    )
                forward_peer(msg.peer)
                forwarded += 1

            logger.info(
                "Macro registration complete: forwarded %d same-stage peer(s) "
                "to local daemon",
                forwarded,
            )
        finally:
            dealer.close(linger=0)

    # ---- KV cache registration ----

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Register KV cache IPC handles with the local daemon.

        Layout parameters come from KVCacheSpec (not inferred from tensor shapes),
        validated at runtime against actual strides. Hybrid models register only
        full-attention layers; mamba state tensors differ and bypass the connector.
        """
        state_caches = {
            name: t for name, t in kv_caches.items() if name in self._state_layer_names
        }
        skipped = len(kv_caches) - len(self._attn_layer_names & kv_caches.keys())
        kv_caches = {
            name: t for name, t in kv_caches.items() if name in self._attn_layer_names
        }
        if skipped > 0:
            logger.info(
                "pipesp: skip %d non-full-attention layers (state bypass connector)",
                skipped,
            )
        spec = self._attn_spec

        num_layers = len(kv_caches)
        # Dual-pool layout: registered layers share 2 pool tensors, deduplicated by
        # data_ptr; parity within a pool follows layer ordinal (0=even, 1=odd)
        unique: dict[int, tuple[int, torch.Tensor]] = {}
        for name, t in kv_caches.items():
            ptr = t.data_ptr()
            pos = self._layer_ordinals[_layer_name_to_id(name)]
            if ptr not in unique or pos < unique[ptr][0]:
                unique[ptr] = (pos, t)
        pools = {pos % 2: t for pos, t in unique.values()}
        handles = {}
        pool_handles: dict[str, str] = {}
        pool_handle_offsets: dict[str, int] = {}
        for parity, tensor in pools.items():
            layer_name = f"model.layers.{parity}.pipesp_arena"
            stride_bytes = tensor.stride(0) * tensor.element_size()
            if stride_bytes != spec.page_size_bytes:
                raise ValueError(
                    f"KV cache block stride mismatch for {layer_name}: "
                    f"stride(0)={stride_bytes}B != spec page={spec.page_size_bytes}B"
                )
            try:
                handle_info = {
                    "size_bytes": tensor.nelement() * tensor.element_size(),
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
                if self._transport == "nvlink":
                    raw_handle, offset = _get_raw_cuda_ipc_handle(tensor)
                    handle_info["raw_handle"] = raw_handle
                    handle_info["offset"] = offset
                    pool_handles[str(parity)] = raw_handle
                    pool_handle_offsets[str(parity)] = offset
                else:
                    handle_info["reduce_meta_b64"] = _get_cuda_ipc_meta(tensor)
                handles[layer_name] = handle_info
            except RuntimeError as e:
                logger.warning("Failed to get IPC handle for %s: %s", layer_name, e)

        first_tensor = next(iter(pools.values()))
        block_stride_bytes = first_tensor.stride(0) * first_tensor.element_size()
        self._block_size = spec.block_size

        gpu_id = torch.cuda.current_device()

        # Per-layer load/offload done events (PCIe worker → attention stream sync)
        # Create and record once first, only then can the IPC handle be exported.
        stream = torch.cuda.current_stream()
        self._load_done_events = [
            torch.cuda.Event(interprocess=True) for _ in range(num_layers)
        ]
        self._offload_done_events = [
            torch.cuda.Event(interprocess=True) for _ in range(num_layers)
        ]
        # Attention-done event: recorded at hook exit; daemon polling releases slots
        self._attn_done_events = [
            torch.cuda.Event(interprocess=True) for _ in range(num_layers)
        ]
        load_handles_hex: list[str] = []
        offload_handles_hex: list[str] = []
        attn_done_handles_hex: list[str] = []
        for ev in self._load_done_events:
            ev.record(stream)
            load_handles_hex.append(_export_cuda_event_ipc_handle(ev).hex())
        for ev in self._offload_done_events:
            ev.record(stream)
            offload_handles_hex.append(_export_cuda_event_ipc_handle(ev).hex())
        for ev in self._attn_done_events:
            ev.record(stream)
            attn_done_handles_hex.append(_export_cuda_event_ipc_handle(ev).hex())

        registration = {
            "gpu_id": gpu_id,
            "kv_cache_handles": handles,
            "block_stride_bytes": block_stride_bytes,
            "num_layers": num_layers,
            "load_done_event_handles": load_handles_hex,
            "offload_done_event_handles": offload_handles_hex,
            "first_global_layer": self._first_global_layer,
            "pool_prefix_blocks": self._pool_prefix_blocks,
            "pool_full_blocks": self._pool_full_blocks,
            "attn_layer_ids": self._attn_layer_ids,
        }

        self.kv_transfer_worker.register_kv_cache(registration)

        # Per-layer compute_done events (worker -> daemon direction)
        self._compute_events = [
            torch.cuda.Event(interprocess=True) for _ in range(num_layers)
        ]
        compute_handles = []
        for ev in self._compute_events:
            ev.record(stream)
            handle = _export_cuda_event_ipc_handle(ev)
            compute_handles.append(handle.hex())

        self.kv_transfer_worker.register_compute_events(
            compute_handles, attn_done_handles_hex
        )
        logger.info(
            "Registered %d KV cache layers with daemon (block_stride_bytes=%d)",
            len(pools),
            block_stride_bytes,
        )

        if self._state_layer_ids:
            self._register_state_channel(state_caches)

        # Register with macro (macro ready and entrypoint dispatch channels need it,
        # so SP=1 must register too) and forward N-1 same-(pp, tp) peers to local daemon
        if self._macro_addr:
            self._register_with_macro(
                self._macro_addr,
                pool_handles=pool_handles,
                pool_handle_offsets=pool_handle_offsets,
            )

    # ---- runtime ----

    def bind_metadata(self, metadata: PipeSPConnectorMetadata) -> None:
        self._metadata = metadata
        self._sp_req_ids.update(
            {request_id: req_idx for req_idx, request_id in metadata.req_ids.items()}
        )

    def clear_metadata(self) -> None:
        self._metadata = None
        self._chunk_ids_dev.clear()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report pipesp requests whose blocks can be released (finished_sending).

        Criterion = daemon has drained (all downstream releases collected + offload
        done, with transfer_done piggybacked on the layer_ready reply). Past-call
        ids may be reported again: those not drained this step are retried later.
        """
        for request_id in finished_req_ids:
            if request_id in self._sp_req_ids:
                self._pending_finished.add(request_id)
        done_sending = {
            request_id
            for request_id in self._pending_finished
            if self._sp_req_ids[request_id] in self._transfer_done_reqs
        }
        self._pending_finished -= done_sending
        for request_id in done_sending:
            self._sp_state_injected.discard(self._sp_req_ids[request_id])
        return done_sending, None

    def start_load_kv(
        self, metadata: PipeSPConnectorMetadata, forward_context: Any
    ) -> None:
        """Send request_start to daemon and translate block tables for all layers.

        This callback runs after the forward context is built and before the first
        layer forward; it must precede any unified_kv_cache_update (KV write), so
        translation is done once here, not in per-layer wait_for_layer_load.
        """
        for req_idx in metadata.active_req_indices:
            self.kv_transfer_worker.request_start(
                req_idx=req_idx,
                src_block_ids=metadata.src_block_ids.get(req_idx, []),
                prefix_tokens=metadata.prefix_tokens.get(req_idx, 0),
                state_block_ids=metadata.state_block_ids.get(req_idx, []),
            )
        if metadata.active_req_indices:
            for layer_name in forward_context.attn_metadata:
                if layer_name not in self._attn_layer_names:
                    # Hybrid GDN metadata has no block_table; skip dual-pool conversion
                    continue
                global_layer_id = _layer_name_to_id(layer_name)
                self._translate_dual_pool(
                    forward_context,
                    layer_name,
                    self._layer_ordinals[global_layer_id],
                )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Per-layer: layer_ready RPC -> make the attention stream wait for H2D.

        Called by @maybe_transfer_kv_layer BEFORE attention forward.
        """
        if not self._metadata or not self._metadata.active_req_indices:
            return
        # `_layer_name_to_id` returns the global layer index (the model uses
        # PPMissingLayer for non-owned layers but keeps indices). Event arrays
        # are indexed by the layer ordinal; the daemon receives the global id.
        global_layer_id = _layer_name_to_id(layer_name)
        local_layer_id = self._layer_ordinals[global_layer_id]

        # KV-ready event: this layer's KV is already in cache (unified_kv_cache_update
        # runs before this hook); daemon polling drives this layer's offload
        self._compute_events[local_layer_id].record(torch.cuda.current_stream())

        for req_idx in self._metadata.active_req_indices:
            # Deferred-reclaim chain: daemon replies piggyback newly drained req_idx
            drained = self.kv_transfer_worker.layer_ready(
                req_idx=req_idx,
                layer_id=global_layer_id,
            )
            self._transfer_done_reqs.update(drained)

        # GPU-side sync: make the attention stream read KV only after the H2D event
        # completes; the daemon reply guarantees H2D issued + event recorded, no race.
        torch.cuda.current_stream().wait_event(self._load_done_events[local_layer_id])

    def _translate_dual_pool(
        self, fwd: Any, layer_name: str, local_layer_id: int
    ) -> None:
        """Translate this layer's block table and slot_mapping to the dual-pool layout.

        Block-table rows hold only this rank's chunk (full) block ids; the block
        manager never sees the prefix region: prefix position i -> shared prefix
        block i (identity, pull's write target); chunk id b -> physical block
        prefix_blocks + (local_layer_id//2)*full_blocks + b, also the offload shm slot.
        """
        import dataclasses

        layer_meta = fwd.attn_metadata[layer_name]

        slice_base = (
            self._pool_prefix_blocks + (local_layer_id // 2) * self._pool_full_blocks
        )
        for req_idx in self._metadata.active_req_indices:
            prefix_tokens = self._metadata.prefix_tokens[req_idx]
            num_prefix_blocks = prefix_tokens // self._block_size
            chunk_block_ids = self._metadata.src_block_ids[req_idx]
            num_table_entries = num_prefix_blocks + len(chunk_block_ids)

            chunk_ids_gpu = self._chunk_ids_dev.get(req_idx)
            if chunk_ids_gpu is None:
                chunk_ids_gpu = torch.tensor(
                    chunk_block_ids,
                    device=layer_meta.block_table.device,
                    dtype=torch.int64,
                )
                self._chunk_ids_dev[req_idx] = chunk_ids_gpu

            # Prefix positions map identically; chunk block ids add the slice base
            translated_row = torch.cat(
                [
                    torch.arange(
                        num_prefix_blocks,
                        device=chunk_ids_gpu.device,
                        dtype=torch.int64,
                    ),
                    slice_base + chunk_ids_gpu,
                ]
            )
            block_table = layer_meta.block_table
            translated_block_table = block_table.clone()
            translated_block_table[0, :num_table_entries] = translated_row.to(
                block_table.dtype
            )
            fwd.attn_metadata[layer_name] = dataclasses.replace(
                layer_meta, block_table=translated_block_table
            )

            slot_mapping = fwd.slot_mapping[layer_name]
            token_positions = torch.arange(
                prefix_tokens,
                prefix_tokens + slot_mapping.shape[0],
                device=slot_mapping.device,
            )
            chunk_block_idx = (token_positions - prefix_tokens) // self._block_size
            phys_blocks = slice_base + chunk_ids_gpu[chunk_block_idx]
            fwd.slot_mapping[layer_name] = (
                phys_blocks * self._block_size + token_positions % self._block_size
            ).to(slot_mapping.dtype)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        """Record attn_done after attention (daemon polling frees downstream slots)."""
        if not self._metadata or not self._metadata.active_req_indices:
            return
        global_layer_id = _layer_name_to_id(layer_name)
        local_layer_id = self._layer_ordinals[global_layer_id]
        self._attn_done_events[local_layer_id].record(torch.cuda.current_stream())
        for req_idx in self._metadata.active_req_indices:
            self.kv_transfer_worker.attn_done(req_idx, global_layer_id)

    # ---- State channel (hybrid linear-layer chained correction) ----

    def _register_state_channel(self, state_caches: dict[str, torch.Tensor]) -> None:
        """Register state channel: staging buffers, events, mamba tensor handles."""
        n = len(self._state_layer_ids)
        stream = torch.cuda.current_stream()
        # staging: raw conv+ssm bytes at the receive entry (PCIe-side H2D target)
        self._state_staging = [
            torch.empty(
                self._conv_bytes + self._ssm_bytes,
                dtype=torch.int8,
                device="cuda",
            )
            for _ in range(n)
        ]
        self._window_ready_events = [
            torch.cuda.Event(interprocess=True) for _ in range(n)
        ]
        self._state_ready_events = [
            torch.cuda.Event(interprocess=True) for _ in range(n)
        ]
        self._window_arrived_events = [
            torch.cuda.Event(interprocess=True) for _ in range(n)
        ]
        self._state_arrived_events = [
            torch.cuda.Event(interprocess=True) for _ in range(n)
        ]
        # Record once before exporting IPC handles; arrived events are recorded on
        # the PCIe side, always preceding the first hook's wait_event (no early fire).
        window_ready_hex = []
        state_ready_hex = []
        window_arrived_hex = []
        state_arrived_hex = []
        for events, out in (
            (self._window_ready_events, window_ready_hex),
            (self._state_ready_events, state_ready_hex),
            (self._window_arrived_events, window_arrived_hex),
            (self._state_arrived_events, state_arrived_hex),
        ):
            for ev in events:
                ev.record(stream)
                out.append(_export_cuda_event_ipc_handle(ev).hex())

        # Sort state tensor handles by state ordinal (daemon/PCIe index layers by it)
        by_ordinal = sorted(
            state_caches.items(),
            key=lambda kv: self._state_ordinals[_layer_name_to_id(kv[0])],
        )
        state_handles = [_get_cuda_ipc_meta(t) for _, t in by_ordinal]

        self.kv_transfer_worker.register_state_channel(
            {
                "state_layer_ids": self._state_layer_ids,
                "state_layer_groups": self._state_layer_group,
                "state_tensor_handles": state_handles,
                "staging_handles": [_get_cuda_ipc_meta(t) for t in self._state_staging],
                "window_ready_handles": window_ready_hex,
                "state_ready_handles": state_ready_hex,
                "window_arrived_handles": window_arrived_hex,
                "state_arrived_handles": state_arrived_hex,
                "conv_bytes": self._conv_bytes,
                "ssm_bytes": self._ssm_bytes,
                "state_page_bytes": self._state_page_bytes,
            }
        )

    def _state_hook_args(self, layer_name: str) -> tuple[int, int] | None:
        """Return (req_idx, state ordinal) while an SP request is active; else None."""
        meta = self._metadata
        if not self._state_layer_ids or meta is None or not meta.active_req_indices:
            return None
        return meta.active_req_indices[0], self._state_ordinals[
            _layer_name_to_id(layer_name)
        ]

    def prepare_cp_state(
        self,
        layer_name: str,
        conv_state: torch.Tensor,
        state_index: torch.Tensor,
    ) -> None:
        """Before conv: rank>0 injects the relayed upstream conv window.

        Injected once per request (the first chunked-prefill step); in later steps,
        has_initial_state reads the window written back last step, so it chains.
        """
        args = self._state_hook_args(layer_name)
        if args is None:
            return
        req_idx, ordinal = args
        if self._metadata.prefix_tokens[req_idx] == 0:
            return  # rank0 has no prefix; metadata's zero-init semantics already hold
        if req_idx in self._sp_state_injected:
            return
        # Host-side gate: wait for daemon to confirm the window reached staging
        # (event waits only order the stream; they cannot express per-request arrival)
        self.kv_transfer_worker.wait_state_arrived(
            req_idx, _layer_name_to_id(layer_name), "window"
        )
        stream = torch.cuda.current_stream()
        stream.wait_event(self._window_arrived_events[ordinal])
        staging = self._state_staging[ordinal]
        conv_dst = conv_state[state_index]
        conv_dst.copy_(
            staging[: self._conv_bytes].view(conv_dst.dtype).view_as(conv_dst)
        )

    def load_cp_state(
        self,
        layer_name: str,
        ssm_state: torch.Tensor,
        state_index: torch.Tensor,
    ) -> None:
        """Before the kernel reads initial_state in linear-attention layers: rank>0
        writes the relayed prefix final state into ssm via native initial_state."""
        args = self._state_hook_args(layer_name)
        if args is None:
            return
        req_idx, ordinal = args
        if self._metadata.prefix_tokens[req_idx] == 0:
            return
        if req_idx in self._sp_state_injected:
            return
        self.kv_transfer_worker.wait_state_arrived(
            req_idx, _layer_name_to_id(layer_name), "state"
        )
        stream = torch.cuda.current_stream()
        stream.wait_event(self._state_arrived_events[ordinal])
        staging = self._state_staging[ordinal]
        ssm_dst = ssm_state[state_index]
        ssm_dst.copy_(
            staging[self._conv_bytes : self._conv_bytes + self._ssm_bytes]
            .view(ssm_state.dtype)
            .view_as(ssm_dst)
        )
        self._sp_state_injected.add(req_idx)

    def mark_state_window(self, layer_name: str) -> None:
        """After conv: record the window-ready event and tell daemon to relay onward."""
        args = self._state_hook_args(layer_name)
        if args is None:
            return
        if self._instance_id >= self._num_instances - 1:
            return  # tail has no downstream
        req_idx, ordinal = args
        # Record before sending: daemon polling is guaranteed to see this generation
        self._window_ready_events[ordinal].record(torch.cuda.current_stream())
        self.kv_transfer_worker.state_window_ready(
            req_idx=req_idx, layer_id=_layer_name_to_id(layer_name)
        )

    def mark_state_ready(self, layer_name: str) -> None:
        """After kernel write-back: record state-ready, relay to next hop (no tail)."""
        args = self._state_hook_args(layer_name)
        if args is None:
            return
        if self._instance_id >= self._num_instances - 1:
            return
        req_idx, ordinal = args
        stream = torch.cuda.current_stream()
        self._state_ready_events[ordinal].record(stream)
        self.kv_transfer_worker.state_ready(
            req_idx=req_idx, layer_id=_layer_name_to_id(layer_name)
        )

    def wait_for_save(self) -> None:
        self._metadata = None
        self._chunk_ids_dev.clear()

    def shutdown(self) -> None:
        """Terminate daemon sidecar process."""
        if (
            hasattr(self, "_kv_transfer_worker_handle")
            and self._kv_transfer_worker_handle is not None
        ):
            self._kv_transfer_worker_handle.terminate()
            self._kv_transfer_worker_handle = None
