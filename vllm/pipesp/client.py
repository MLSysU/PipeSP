"""DaemonClient — synchronous ZMQ PUSH/PULL client for vLLM worker ↔ daemon
communication."""

from __future__ import annotations

from typing import Any

import zmq

from vllm.pipesp.messages import (
    MsgAttnDone,
    MsgLayerReady,
    MsgPeerInfo,
    MsgPeerKvHandles,
    MsgPing,
    MsgRegisterComputeEvents,
    MsgRegisterKvCache,
    MsgRegisterStateChannel,
    MsgReply,
    MsgRequestStart,
    MsgStateArrivedWait,
    MsgStateReady,
    MsgStateWindowReady,
    MsgSubmitChunk,
    PeerEntry,
    deserialize,
    serialize,
)
from vllm.pipesp.spec import SPChunkSpec


class DaemonClient:
    """Synchronous ZMQ PUSH/PULL client to the per-worker daemon sidecar."""

    def __init__(self, addr: str, bind_reply: bool = True):
        """Connect to daemon via TCP."""
        self._addr = addr
        self._ctx = zmq.Context.instance()
        self._seq_counter = 0

        parts = addr.rsplit(":", 1)
        daemon_port = int(parts[1])
        reply_port = daemon_port + 1
        reply_host = parts[0].replace("tcp://", "")
        self._reply_addr = f"tcp://{reply_host}:{reply_port}"

        # PUSH socket → daemon PULL
        self._push = self._ctx.socket(zmq.PUSH)
        self._push.setsockopt(zmq.LINGER, 0)
        self._push.setsockopt(zmq.SNDHWM, 10000)
        self._push.connect(addr)

        # PULL socket ← daemon reply PUSH
        self._pull = None
        if bind_reply:
            self._pull = self._ctx.socket(zmq.PULL)
            self._pull.setsockopt(zmq.RCVHWM, 10000)
            self._pull.bind(self._reply_addr)

    def close(self) -> None:
        self._push.close(linger=0)
        if self._pull is not None:
            self._pull.close(linger=0)

    def _next_seq(self) -> int:
        self._seq_counter += 1
        return self._seq_counter

    def _request(self, msg: Any) -> MsgReply:
        """Send message and wait for reply with matching seq_id."""
        self._push.send(serialize(msg))
        while True:
            data = self._pull.recv()
            reply = deserialize(data)
            if reply.seq_id == msg.seq_id:
                return reply

    def ping(self) -> bool:
        msg = MsgPing(seq_id=self._next_seq())
        reply = self._request(msg)
        return reply.ok

    def register_kv_cache(self, registration: dict[str, Any]) -> None:
        """Register KV cache IPC handles with daemon.

        Returns only after the daemon finishes transport-backend initialization
        (PCIe worker, shm pinned registration, IPC tensor/events); initialization
        failure raises, and engine startup fails accordingly.
        """
        msg = MsgRegisterKvCache(
            seq_id=self._next_seq(),
            kv_cache_handles=registration.get("kv_cache_handles", {}),
            block_stride_bytes=registration.get("block_stride_bytes", 0),
            num_layers=registration.get("num_layers", 0),
            gpu_id=registration.get("gpu_id", 0),
            load_done_event_handles=registration.get("load_done_event_handles", []),
            offload_done_event_handles=registration.get(
                "offload_done_event_handles", []
            ),
            first_global_layer=registration.get("first_global_layer", 0),
            pool_prefix_blocks=registration.get("pool_prefix_blocks", 0),
            pool_full_blocks=registration.get("pool_full_blocks", 0),
            attn_layer_ids=registration.get("attn_layer_ids", []),
        )
        reply = self._request(msg)
        if not reply.ok:
            raise RuntimeError(f"daemon register_kv_cache failed: {reply.data}")

    def register_compute_events(
        self, handles: list[str], attn_done_handles: list[str]
    ) -> None:
        """Register worker's compute_done / attn_done IPC event handles."""
        msg = MsgRegisterComputeEvents(
            seq_id=self._next_seq(),
            handles=handles,
            attn_done_handles=attn_done_handles,
        )
        self._push.send(serialize(msg))

    def submit_chunk(self, spec: SPChunkSpec, req_idx: int = 0) -> None:
        """Submit a SPChunkSpec to daemon queue."""
        msg = MsgSubmitChunk(
            seq_id=self._next_seq(),
            req_idx=req_idx,
            spec=spec,
        )
        self._push.send(serialize(msg))

    def push_peer_info(
        self, instance_id: int, gpu_id: int, daemon_address: str, pp_rank: int = 0
    ) -> None:
        """Forward a peer info entry (received from macro instance) to daemon."""
        msg = MsgPeerInfo(
            instance_id=instance_id,
            gpu_id=gpu_id,
            daemon_address=daemon_address,
            pp_rank=pp_rank,
        )
        self._push.send(serialize(msg))

    def push_peer_kv_handles(self, peer: PeerEntry) -> None:
        """Forward a peer's KV-pool handles (received from macro) to daemon."""
        msg = MsgPeerKvHandles(
            instance_id=peer.instance_id,
            gpu_id=peer.gpu_id,
            pool_handles=dict(peer.pool_handles),
            pool_handle_offsets=dict(peer.pool_handle_offsets),
        )
        self._push.send(serialize(msg))

    def request_start(
        self,
        req_idx: int,
        src_block_ids: list[int],
        prefix_tokens: int = 0,
        state_block_ids: list[int] | None = None,
    ) -> None:
        """Notify daemon that a request is enqueued with chunk block ids."""
        msg = MsgRequestStart(
            seq_id=self._next_seq(),
            req_idx=req_idx,
            src_block_ids=src_block_ids,
            prefix_tokens=prefix_tokens,
            state_block_ids=state_block_ids or [],
        )
        self._push.send(serialize(msg))

    def register_state_channel(self, registration: dict[str, Any]) -> None:
        """Register the state channel (hybrid linear-layer chain correction);
        returns after the daemon is ready."""
        msg = MsgRegisterStateChannel(seq_id=self._next_seq(), **registration)
        reply = self._request(msg)
        if not reply.ok:
            raise RuntimeError(f"daemon register_state_channel failed: {reply.data}")

    def state_window_ready(self, req_idx: int, layer_id: int) -> None:
        """This layer's conv window has been written to the state block (the
        daemon relays it to the next hop)."""
        msg = MsgStateWindowReady(
            seq_id=self._next_seq(), req_idx=req_idx, layer_id=layer_id
        )
        reply = self._request(msg)
        if not reply.ok:
            raise RuntimeError(f"daemon state_window_ready failed: {reply.data}")

    def state_ready(self, req_idx: int, layer_id: int) -> None:
        """This layer's corrected state has been written back to the state block
        (the daemon relays it to the next hop)."""
        msg = MsgStateReady(seq_id=self._next_seq(), req_idx=req_idx, layer_id=layer_id)
        reply = self._request(msg)
        if not reply.ok:
            raise RuntimeError(f"daemon state_ready failed: {reply.data}")

    def wait_state_arrived(self, req_idx: int, layer_id: int, phase: str) -> None:
        """Block until the daemon confirms a layer's state segment reached local
        staging."""
        msg = MsgStateArrivedWait(
            seq_id=self._next_seq(), req_idx=req_idx, layer_id=layer_id, phase=phase
        )
        reply = self._request(msg)
        if not reply.ok:
            raise RuntimeError(f"daemon wait_state_arrived failed: {reply.data}")

    def attn_done(self, req_idx: int, layer_id: int) -> None:
        """Publish the request/layer whose attention event was just recorded."""
        self._push.send(serialize(MsgAttnDone(req_idx=req_idx, layer_id=layer_id)))

    def layer_ready(
        self,
        req_idx: int,
        layer_id: int,
    ) -> list[int]:
        """Notify daemon that layer KV is computed. Blocks until pull done.

        Returns the req_idx list newly drained on the daemon side since the last
        reply, piggybacked on the response (transfer_done, the deferred-reclaim
        reporting chain).
        """
        msg = MsgLayerReady(
            seq_id=self._next_seq(),
            req_idx=req_idx,
            layer_id=layer_id,
        )
        reply = self._request(msg)
        return reply.data.get("transfer_done", [])
