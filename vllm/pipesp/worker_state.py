"""WorkerState — all mutable state of the daemon process.

Pure data class; imports no torch/zmq/ctypes. All other daemon_* modules
depend on this file.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from typing import Any


class WorkerState:
    """Mutable state for the daemon process."""

    def __init__(self, args: argparse.Namespace):
        self.instance_id: int = int(args.instance_id)
        self.worker_id: int = args.worker_id
        self.num_instances: int = int(args.num_instances)
        self.peer_listen_port: int = args.peer_listen_port

        # Parallel topology coordinates (defaults when PP/TP=1)
        self.pp_rank: int = int(getattr(args, "pp_rank", 0))
        self.pp_size: int = int(getattr(args, "pp_size", 1))
        self.tp_rank: int = int(getattr(args, "tp_rank", 0))
        self.tp_size: int = int(getattr(args, "tp_size", 1))
        # Transport backend: pcie (two-hop shm) or nvlink (direct target-side)
        self.transport: str = getattr(args, "transport", "pcie")

        # Peer-ready flag (reported in the PING reply)
        self.peers_ready: bool = False

        # Local KV cache registration info
        self.local_registered: bool = False
        self.kv_cache_handles: dict[str, dict] = {}  # layer_name -> handle info
        self.model_meta: dict[str, Any] = {}  # gpu_id, block_stride_bytes
        self.num_layers: int = 0
        self.block_stride_bytes: int = 0

        # Per-layer H2D / D2H completion event IPC handles (hex), registered by worker
        self.load_done_event_handles: list[str] = []
        self.offload_done_event_handles: list[str] = []

        # Worker's per-layer compute_done events (opened locally by daemon for queries)
        self.local_compute_events: list[Any] = []
        # Worker's per-layer attention completion events (polled by slot-release gate)
        self.attn_done_events: list[Any] = []
        self.active_pull_req: int | None = None
        self.prefix_pool_owners: list[tuple[int, int] | None] = [None, None]
        self.attn_released: set[tuple[int, int]] = set()

        # Deferred reclaim: req_idx → downstream instance_id that sent release
        self.downstream_releases: dict[int, set[int]] = {}
        # req_idx whose last layer passed this rank's offload serial gate
        self.offload_done_reqs: set[int] = set()
        # Drained req_idx pending delivery to worker via the layer_ready reply
        self.transfer_done_queue: deque[int] = deque()

        # Protocol layer_id is always global; local arrays are indexed by ordinal.
        # Under hybrid ids are non-contiguous; the ordinal mapping is built from
        # attn_layer_ids (empty = dense: ordinal == global − first_global_layer)
        self.first_global_layer: int = 0
        self.attn_layer_ids: list[int] = []
        self.layer_ordinals: dict[int, int] = {}

        # Dual-pool layout params (>0 whenever pipesp is enabled; 0 only on the
        # test path without injection)
        self.pool_prefix_blocks: int = 0
        self.pool_full_blocks: int = 0

        # Peer registry and persistent PUSH connections to peer daemons
        self.peer_infos: dict[int, dict] = {}  # instance_id -> peer info
        self.peer_push_sockets: dict[int, Any] = {}

        # PCIe worker subprocess (data plane)
        self.pcie_proc: Any = None  # subprocess.Popen handle
        self.pcie_ipc_addr: str = ""  # PCIe worker PULL (daemon sends commands)
        self.pcie_reply_ipc_addr: str = ""  # PULL on which daemon receives replies
        self.pcie_push: Any = None  # zmq PUSH socket → PCIe worker
        self.pcie_reply_pull: Any = None  # zmq PULL socket ← PCIe worker
        self.pcie_pending: dict[int, asyncio.Future] = {}  # seq_id → Future
        self.pcie_seq_counter: int = 0

        # Shared KV buffer params
        self.shm_group_id: str = getattr(args, "shm_group_id", "0")
        self.shm_num_instances: int = self.num_instances
        self.shm_max_blocks: int = 0  # Filled during KV registration
        self.shm_name: str = getattr(args, "shm_name", "") or ""

        # Chunk queue dispatched by macro (in arrival order)
        self.chunk_queue: deque[dict] = deque()

        # SUBMIT_CHUNK / REQUEST_START / NOTIFY that arrive before KV registration
        # or before pull_tasks slots exist (order-preserving); replayed once ready
        self.pending_msgs: list[Any] = []

        # Pull tasks: req_idx -> {sources, notify_ready, pull_done,
        #                         recv_block_segments, src_block_ids, ...}
        self.pull_tasks: dict[int, dict] = {}

        # State channel (hybrid linear-layer chain correction)
        self.state_channel_registered: bool = False
        self.state_layer_ids: list[int] = []  # global layer ids (ascending)
        self.state_ordinals: dict[int, int] = {}  # global layer id → state ordinal
        self.state_layer_groups: list[int] = []  # state ordinal → mamba group ordinal
        # Ready events recorded by the engine (daemon polls to drive the relay)
        self.state_window_ready_events: list[Any] = []
        self.state_ready_events: list[Any] = []
        # Arrived (req_idx, state ordinal, phase); STATE_ARRIVED_WAIT
        # seq_id awaiting reply (answered upon arrival)
        self.state_arrivals: set[tuple[int, int, str]] = set()
        self.state_arrival_waiters: dict[tuple[int, int, str], int] = {}

        # Offload serial gate: layers of a req offload in 0..N-1 order; whole
        # requests hand off between reqs
        self.offload_cond: asyncio.Condition | None = None  # lazy init in event loop
        self.offload_owner_req: int | None = None
        self.offload_next_layer: int = 0

        # Pull serial gate: sharded by src_cp_rank (different srcs run concurrently);
        # layers of one req on the same src enter the PCIe worker in 0..N-1 order;
        # whole requests hand off between reqs
        self.pull_conds: dict[int, asyncio.Condition] = {}
        self.pull_owner_req: dict[int, int | None] = {}
        self.pull_next_layer: dict[int, int] = {}

        # Worker reply channel (daemon → worker), bound in run_daemon
        self.worker_reply_push: Any = None  # zmq PUSH socket → worker

    def to_local_layer(self, global_layer_id: int) -> int:
        """Protocol layer_id (global) → local array ordinal."""
        if self.layer_ordinals:
            return self.layer_ordinals[global_layer_id]
        return global_layer_id - self.first_global_layer

    def to_global_layer(self, local_layer_id: int) -> int:
        """Local array ordinal → protocol layer_id (global)."""
        if self.attn_layer_ids:
            return self.attn_layer_ids[local_layer_id]
        return self.first_global_layer + local_layer_id
