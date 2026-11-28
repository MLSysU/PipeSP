"""daemon_handlers — message dispatch and handling in the daemon process."""

from __future__ import annotations

import asyncio
import os
import sys
import time

import zmq

from vllm.pipesp.daemon_ipc import (
    init_pcie_backend,
    init_single_peer,
    pcie_request,
)
from vllm.pipesp.daemon_pull import (
    check_drained,
    execute_pull,
    wait_compute_then_notify,
    wait_compute_then_notify_nvlink,
)
from vllm.pipesp.messages import (
    MsgAttnDone,
    MsgLayerReady,
    MsgNotify,
    MsgPcieRegisterState,
    MsgPcieStatePull,
    MsgPcieStatePush,
    MsgPeerAnnounce,
    MsgPeerKvHandles,
    MsgPing,
    MsgRegisterComputeEvents,
    MsgRegisterKvCache,
    MsgRegisterPeerPool,
    MsgRegisterStateChannel,
    MsgReleaseSpec,
    MsgReply,
    MsgRequestStart,
    MsgStateArrivedWait,
    MsgStateChain,
    MsgSubmitChunk,
    Op,
    serialize,
)
from vllm.pipesp.worker_state import WorkerState


async def handle_msg(state: WorkerState, ctx: zmq.asyncio.Context, msg) -> None:
    """Dispatch message by op and send reply if needed."""
    op = msg.op

    if op == Op.PING:
        reply = await _handle_ping(state, ctx, msg)
        _send_reply(state, reply)
    elif op == Op.REGISTER_KV_CACHE:
        try:
            await _handle_register_kv_cache(state, ctx, msg)
        except Exception as e:
            _send_reply(
                state, MsgReply(seq_id=msg.seq_id, ok=False, data={"err": str(e)})
            )
            raise
        _send_reply(state, MsgReply(seq_id=msg.seq_id, ok=True))
    elif op == Op.REGISTER_COMPUTE_EVENTS:
        _handle_register_compute_events(state, msg)
    elif op == Op.SUBMIT_CHUNK:
        _handle_submit_chunk(state, ctx, msg)
    elif op == Op.REQUEST_START:
        _handle_request_start(state, ctx, msg)
    elif op == Op.LAYER_READY:
        reply = await _handle_layer_ready(state, ctx, msg)
        _send_reply(state, reply)
    elif op == Op.ATTN_DONE:
        await _handle_attn_done(state, msg)
    elif op == Op.PEER_KV_HANDLES:
        await _register_peer_pool(state, msg)
    elif op == Op.REGISTER_STATE_CHANNEL:
        try:
            await _handle_register_state_channel(state, ctx, msg)
        except Exception as e:
            _send_reply(
                state, MsgReply(seq_id=msg.seq_id, ok=False, data={"err": str(e)})
            )
            raise
        _send_reply(state, MsgReply(seq_id=msg.seq_id, ok=True))
    elif op == Op.STATE_WINDOW_READY:
        _send_reply(state, _handle_state_ready_common(state, ctx, msg, "window"))
    elif op == Op.STATE_READY:
        _send_reply(state, _handle_state_ready_common(state, ctx, msg, "state"))
    elif op == Op.STATE_ARRIVED_WAIT:
        _handle_state_arrived_wait(state, msg)
    elif op == Op.STATE_CHAIN:
        await _handle_state_chain(state, ctx, msg)
    elif op == Op.PEER_INFO:
        # Forwarded from the worker process (already filtered to the same
        # pp_stage); reuse the peer_announce handler.
        announce = MsgPeerAnnounce(
            instance_id=msg.instance_id,
            gpu_id=msg.gpu_id,
            daemon_address=msg.daemon_address,
            pp_rank=msg.pp_rank,
        )
        await _handle_peer_announce(state, ctx, announce)
    elif op == Op.PEER_ANNOUNCE:
        await _handle_peer_announce(state, ctx, msg)
    elif op == Op.NOTIFY:
        _handle_notify(state, ctx, msg)
    elif op == Op.RELEASE_SPEC:
        _handle_release_spec(state, msg)
    else:
        sys.stderr.write(f"[daemon] Unknown op: {op}\n")


def _send_reply(state: WorkerState, reply: MsgReply) -> None:
    """Send reply to worker via PUSH socket."""
    if state.worker_reply_push is not None:
        state.worker_reply_push.send(serialize(reply), zmq.NOBLOCK)


async def _handle_ping(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgPing
) -> MsgReply:
    return MsgReply(
        seq_id=msg.seq_id,
        ok=True,
        data={
            "pid": os.getpid(),
            "instance_id": state.instance_id,
            "worker_id": state.worker_id,
            "pp_rank": state.pp_rank,
            "pp_size": state.pp_size,
            "tp_rank": state.tp_rank,
            "tp_size": state.tp_size,
            "peers_ready": state.peers_ready,
        },
    )


async def _handle_register_kv_cache(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgRegisterKvCache
) -> None:
    """Store worker's KV cache IPC handles and transfer metadata."""
    state.kv_cache_handles = msg.kv_cache_handles
    state.model_meta = {
        "gpu_id": msg.gpu_id,
        "block_stride_bytes": msg.block_stride_bytes,
    }
    state.num_layers = msg.num_layers
    state.local_registered = True
    state.load_done_event_handles = msg.load_done_event_handles
    state.offload_done_event_handles = msg.offload_done_event_handles
    # The protocol always uses global layer_id; local arrays are ordinal-indexed
    # (hybrid layer numbers are not contiguous).
    state.first_global_layer = msg.first_global_layer
    state.attn_layer_ids = list(msg.attn_layer_ids)
    state.layer_ordinals = {
        global_id: pos for pos, global_id in enumerate(state.attn_layer_ids)
    }
    state.pool_prefix_blocks = msg.pool_prefix_blocks
    state.pool_full_blocks = msg.pool_full_blocks

    # shm_max_blocks = chunk slice size × num instances × num layers (each layer
    # has its own slot band).
    # shm carries only chunks (offload writes this rank's chunk, downstream
    # reads the source chunk); slot number = full-block allocator id; the prefix
    # region lives in the GPU pool and is not stored in shm.
    # nvlink direct connection bypasses shm, so no KV segment is allocated.
    if state.transport == "nvlink":
        state.shm_max_blocks = 0
    else:
        state.shm_max_blocks = (
            state.shm_num_instances * msg.pool_full_blocks * state.num_layers
        )

    sys.stderr.write(
        f"[daemon] KV cache registered: {state.num_layers} layers, "
        f"shm_max_blocks={state.shm_max_blocks} transport={state.transport}\n"
    )

    # Spawn the PCIe worker subprocess and register the local KV cache
    await init_pcie_backend(state, ctx)

    # Handle peer announcements that arrived before local registration
    for peer_id, peer_info in list(state.peer_infos.items()):
        await init_single_peer(state, ctx, peer_id, peer_info)

    # Apply messages buffered before registration (preserving arrival order)
    _drain_pending(state, ctx)


def _handle_register_compute_events(
    state: WorkerState, msg: MsgRegisterComputeEvents
) -> None:
    """Open worker's compute_done / attn_done IPC events locally."""
    from vllm.pipesp.cuda_ipc_utils import open_event_from_ipc_handle

    gpu_id = state.model_meta.get("gpu_id", 0)
    events = []
    for hex_handle in msg.handles:
        event = open_event_from_ipc_handle(gpu_id, bytes.fromhex(hex_handle))
        events.append(event)
    state.local_compute_events = events
    attn_events = []
    for hex_handle in msg.attn_done_handles:
        event = open_event_from_ipc_handle(gpu_id, bytes.fromhex(hex_handle))
        attn_events.append(event)
    state.attn_done_events = attn_events
    sys.stderr.write(
        f"[daemon] Opened {len(events)} compute_done + "
        f"{len(attn_events)} attn_done events\n"
    )


def _handle_submit_chunk(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgSubmitChunk
) -> None:
    """Build a pull_tasks slot from a SPChunkSpec: upstream/downstream
    instances, recv block segments, and per-layer flag arrays.

    If it arrives before KV registration, buffer it in pending (the slot shape
    depends on the layer count, known only at registration).
    """
    if not state.local_registered:
        state.pending_msgs.append(msg)
        return
    _build_pull_task(state, msg)
    if state.pending_msgs:
        _drain_pending(state, ctx)


def _drain_pending(state: WorkerState, ctx: zmq.asyncio.Context) -> None:
    """Apply buffered messages in arrival order; keep slots not yet ready for
    the next drain.

    Loop until no progress: creating a slot via SUBMIT_CHUNK may make a
    preceding REQUEST_START/NOTIFY applicable after this round.
    """
    if not state.pending_msgs:
        return
    pending = state.pending_msgs
    while pending:
        remaining = []
        for m in pending:
            if m.op == Op.SUBMIT_CHUNK:
                _build_pull_task(state, m)
            elif m.op == Op.REQUEST_START and m.req_idx in state.pull_tasks:
                _handle_request_start(state, ctx, m)
            elif m.op == Op.NOTIFY and m.req_idx in state.pull_tasks:
                _handle_notify(state, ctx, m)
            else:
                remaining.append(m)
        if len(remaining) == len(pending):
            break
        pending = remaining
    state.pending_msgs = remaining


def _build_pull_task(state: WorkerState, msg: MsgSubmitChunk) -> None:
    spec = msg.spec
    req_idx = msg.req_idx
    state.chunk_queue.append({"req_idx": req_idx, "spec": spec})

    my_cp_rank = spec.self_peer.sp_rank
    downstream_instance_ids = [p.instance_id for p in spec.downstream_peers]
    upstream_instance_ids = [p.instance_id for p in spec.upstream_peers]

    # Recv blocks are concatenated in upstream sp_rank order: rank r's segment
    # immediately follows rank r-1's segment.
    recv_block_segments: dict[int, tuple[int, int]] = {}
    offset = 0
    for p in sorted(spec.upstream_peers, key=lambda x: x.sp_rank):
        recv_block_segments[p.sp_rank] = (offset, offset + p.n_blocks)
        offset += p.n_blocks

    state.pull_tasks[req_idx] = {
        "my_cp_rank": my_cp_rank,
        "downstream_instance_ids": downstream_instance_ids,
        "upstream_instance_ids": upstream_instance_ids,
        "sources": {},
        "notify_ready": [[False] * state.num_layers for _ in range(my_cp_rank)],
        "pull_done": [[False] * state.num_layers for _ in range(my_cp_rank)],
        "pull_done_count": 0,
        "pull_done_total": my_cp_rank * state.num_layers,
        "recv_block_segments": recv_block_segments,
        "recv_ready": False,
        # Full-block allocator IDs of this rank's chunk (= shm slot numbers),
        # filled in by the worker's REQUEST_START
        "src_block_ids": [],
    }

    sys.stderr.write(
        f"[daemon] submit_chunk: req={req_idx} my_rank={my_cp_rank} "
        f"downstream={downstream_instance_ids} "
        f"recv_segments={recv_block_segments}\n"
    )


def _handle_request_start(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgRequestStart
) -> None:
    """Fill in chunk block IDs, set recv_ready, and drain notifies that arrived
    before this message.

    Buffer in pending when the slot does not exist yet (registration not done
    or SUBMIT_CHUNK not applied); handle it on a later drain once the slot is
    ready.
    """
    if not state.local_registered or msg.req_idx not in state.pull_tasks:
        state.pending_msgs.append(msg)
        return
    pull_task = state.pull_tasks[msg.req_idx]
    req_idx = msg.req_idx
    # REQUEST_START has two channels: macro (no block info) and the real
    # allocation after worker scheduling (the chunk's full block IDs). There is
    # no ordering guarantee between them; an empty list must not overwrite
    # already-filled IDs.
    if msg.src_block_ids:
        pull_task["src_block_ids"] = msg.src_block_ids
        state.active_pull_req = req_idx
    if msg.state_block_ids:
        pull_task["state_block_ids"] = list(msg.state_block_ids)
    pull_task["recv_ready"] = True

    sys.stderr.write(
        f"[daemon] request_start: req={req_idx} src_blocks={len(msg.src_block_ids)}\n"
    )

    # notify_ready / pull_done arrays are indexed by local layer; execute_pull
    # takes a global layer id (converted back to local internally for the PCIe
    # worker). A buffered notify can be drained only after its source has been
    # registered by the layer-0 notify.
    my_cp_rank = pull_task["my_cp_rank"]
    for r in range(my_cp_rank):
        for local_lid in range(state.num_layers):
            if (
                pull_task["notify_ready"][r][local_lid]
                and not pull_task["pull_done"][r][local_lid]
                and r in pull_task["sources"]
            ):
                asyncio.create_task(
                    execute_pull(
                        state, ctx, req_idx, state.to_global_layer(local_lid), r
                    )
                )


async def _handle_register_state_channel(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgRegisterStateChannel
) -> None:
    """Register the state channel: build ordinal maps, open ready events, and
    forward to the PCIe worker."""
    from vllm.pipesp.cuda_ipc_utils import open_event_from_ipc_handle
    from vllm.pipesp.daemon_ipc import pcie_request

    state.state_layer_ids = list(msg.state_layer_ids)
    state.state_ordinals = {gid: pos for pos, gid in enumerate(msg.state_layer_ids)}
    state.state_layer_groups = list(msg.state_layer_groups)
    gpu_id = state.model_meta.get("gpu_id", 0)
    state.state_window_ready_events = [
        open_event_from_ipc_handle(gpu_id, bytes.fromhex(h))
        for h in msg.window_ready_handles
    ]
    state.state_ready_events = [
        open_event_from_ipc_handle(gpu_id, bytes.fromhex(h))
        for h in msg.state_ready_handles
    ]
    reply = await pcie_request(
        state,
        MsgPcieRegisterState(
            state_tensor_handles=msg.state_tensor_handles,
            staging_handles=msg.staging_handles,
            window_arrived_handles=msg.window_arrived_handles,
            state_arrived_handles=msg.state_arrived_handles,
            conv_bytes=msg.conv_bytes,
            ssm_bytes=msg.ssm_bytes,
            state_page_bytes=msg.state_page_bytes,
            state_shm_name=f"{state.shm_name}_state",
            state_num_instances=state.num_instances,
            state_instance_id=state.instance_id,
        ),
    )
    if not reply.ok:
        raise RuntimeError(f"pcie register_state failed: {reply.data}")
    state.state_channel_registered = True
    sys.stderr.write(
        f"[daemon] state channel registered: {len(state.state_layer_ids)} layers\n"
    )


def _handle_state_ready_common(
    state: WorkerState, ctx: zmq.asyncio.Context, msg, phase: str
) -> MsgReply:
    """Engine readiness signal: spawn the relay task and reply immediately
    (data readiness is guaranteed by events)."""
    asyncio.create_task(_relay_state(state, ctx, msg.req_idx, msg.layer_id, phase))
    return MsgReply(seq_id=msg.seq_id, ok=True)


async def _relay_state(
    state: WorkerState,
    ctx: zmq.asyncio.Context,
    req_idx: int,
    global_layer_id: int,
    phase: str,
) -> None:
    """Wait for this layer's ready event → PCIe D2H state slice into the shm
    slot → single-hop relay to the next hop."""
    from vllm.pipesp.daemon_ipc import pcie_request

    ordinal = state.state_ordinals[global_layer_id]
    events = (
        state.state_window_ready_events
        if phase == "window"
        else state.state_ready_events
    )
    while not events[ordinal].query():
        await asyncio.sleep(0)
    pull_task = state.pull_tasks.get(req_idx)
    if pull_task is None:
        return
    downstream = pull_task.get("downstream_instance_ids", [])
    if not downstream:
        return
    block_id = pull_task["state_block_ids"][state.state_layer_groups[ordinal]]
    reply = await pcie_request(
        state,
        MsgPcieStatePush(state_ordinal=ordinal, src_block_id=block_id, phase=phase),
    )
    if not reply.ok:
        raise RuntimeError(f"pcie state push failed: {reply.data}")
    # Single hop: the daemon of the next cp rank (downstream is sorted by
    # sp_rank ascending, so the first entry is the next hop)
    sock = state.peer_push_sockets.get(downstream[0])
    if sock is not None:
        await sock.send(
            serialize(
                MsgStateChain(
                    req_idx=req_idx,
                    layer_id=global_layer_id,
                    src_instance_id=state.instance_id,
                    phase=phase,
                )
            ),
            zmq.NOBLOCK,
        )


async def _handle_state_chain(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgStateChain
) -> None:
    """Upstream relay arrived: PCIe H2D into staging (the PCIe side records the
    arrival event)."""
    from vllm.pipesp.daemon_ipc import pcie_request

    ordinal = state.state_ordinals[msg.layer_id]
    reply = await pcie_request(
        state,
        MsgPcieStatePull(
            state_ordinal=ordinal,
            peer_id=msg.src_instance_id,
            phase=msg.phase,
        ),
    )
    if not reply.ok:
        raise RuntimeError(f"pcie state pull failed: {reply.data}")
    # Record arrival + reply to the waiting engine (host-side gate; see
    # MsgStateArrivedWait)
    key = (msg.req_idx, ordinal, msg.phase)
    state.state_arrivals.add(key)
    waiter = state.state_arrival_waiters.pop(key, None)
    if waiter is not None:
        _send_reply(state, MsgReply(seq_id=waiter, ok=True))


def _handle_state_arrived_wait(state: WorkerState, msg: MsgStateArrivedWait) -> None:
    """Engine arrival wait: reply if already arrived, else park until
    _handle_state_chain."""
    key = (msg.req_idx, state.state_ordinals[msg.layer_id], msg.phase)
    if key in state.state_arrivals:
        _send_reply(state, MsgReply(seq_id=msg.seq_id, ok=True))
    else:
        state.state_arrival_waiters[key] = msg.seq_id


async def _handle_attn_done(state: WorkerState, msg: MsgAttnDone) -> None:
    local_layer = state.to_local_layer(msg.layer_id)
    event = state.attn_done_events[local_layer]
    while not event.query():
        await asyncio.sleep(0)
    owner = (msg.req_idx, local_layer)
    if state.prefix_pool_owners[local_layer % 2] == owner:
        state.attn_released.add(owner)


async def _handle_layer_ready(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgLayerReady
) -> MsgReply:
    """Worker reports this layer's KV computation is done; before replying,
    wait for all upstream pulls of this layer to be issued.

    The reply piggybacks req_idx values newly drained since the last reply
    (deferred reclaim report chain).
    """
    req_idx = msg.req_idx
    # The protocol layer_id is global; local arrays are ordinal-indexed
    global_layer_id = msg.layer_id
    local_layer_id = state.to_local_layer(global_layer_id)

    pull_task = state.pull_tasks[req_idx]
    my_cp_rank = pull_task["my_cp_rank"]

    asyncio.create_task(
        (
            wait_compute_then_notify_nvlink
            if state.transport == "nvlink"
            else wait_compute_then_notify
        )(state, ctx, req_idx, global_layer_id, local_layer_id, my_cp_rank)
    )

    if my_cp_rank > 0:
        t_last = time.monotonic()
        while not all(
            pull_task["pull_done"][r][local_layer_id] for r in range(my_cp_rank)
        ):
            await asyncio.sleep(0)
            now = time.monotonic()
            if now - t_last > 5.0:
                t_last = now
                pending_pulls = [
                    f"r{r}"
                    for r in range(my_cp_rank)
                    if not pull_task["pull_done"][r][local_layer_id]
                ]
                sys.stderr.write(
                    f"[daemon] layer_ready waiting: req={req_idx} "
                    f"layer={global_layer_id} pending={pending_pulls}\n"
                )

    transfer_done = list(state.transfer_done_queue)
    state.transfer_done_queue.clear()
    return MsgReply(
        seq_id=msg.seq_id,
        ok=True,
        data={"status": 0, "transfer_done": transfer_done},
    )


def _handle_notify(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgNotify
) -> None:
    """Layer-ready notification from an upstream daemon; pull once the
    conditions hold (recv_ready + source registered).

    The layer 0 (local) notify carries src_instance_id + the source chunk's
    full block IDs; this is where the source is first registered in
    pull_task["sources"].
    """
    req_idx = msg.req_idx
    # Protocol layer is global; local in this process
    global_layer_id = msg.layer_id
    local_layer_id = state.to_local_layer(global_layer_id)
    src_cp_rank = msg.src_cp_rank

    pull_task = state.pull_tasks.get(req_idx)
    if pull_task is None:
        # Slot not built yet (registration incomplete or SUBMIT_CHUNK in
        # flight): buffer it and wait for drain
        state.pending_msgs.append(msg)
        return

    if msg.src_block_ids and src_cp_rank not in pull_task["sources"]:
        pull_task["sources"][src_cp_rank] = {
            "src_instance_id": msg.src_instance_id,
            "src_block_ids": msg.src_block_ids,
        }

    sys.stderr.write(
        f"[daemon] Chain notify: req={req_idx} layer={global_layer_id} "
        f"(local={local_layer_id}) src_rank={src_cp_rank}\n"
    )

    pull_task["notify_ready"][src_cp_rank][local_layer_id] = True

    if pull_task.get("recv_ready") and src_cp_rank in pull_task["sources"]:
        asyncio.create_task(
            execute_pull(state, ctx, req_idx, global_layer_id, src_cp_rank)
        )


def _handle_release_spec(state: WorkerState, msg: MsgReleaseSpec) -> None:
    """Downstream release: accumulate per sender; once all downstream peers
    have reported, trigger the drain check."""
    pull_task = state.pull_tasks.get(msg.req_idx)
    if pull_task is None:
        return
    state.downstream_releases.setdefault(msg.req_idx, set()).add(msg.src_instance_id)
    sys.stderr.write(
        f"[daemon] release_spec received: req={msg.req_idx} "
        f"from={msg.src_instance_id}\n"
    )
    check_drained(state, msg.req_idx, pull_task)


# ---- Peer message handlers ----


async def _handle_peer_announce(
    state: WorkerState, ctx: zmq.asyncio.Context, msg: MsgPeerAnnounce
) -> None:
    peer_id = msg.instance_id
    peer_info = {
        "instance_id": msg.instance_id,
        "gpu_id": msg.gpu_id,
        "daemon_address": msg.daemon_address,
        "pp_rank": msg.pp_rank,
    }
    state.peer_infos[peer_id] = peer_info

    # Create persistent PUSH socket to this peer
    if peer_id not in state.peer_push_sockets and msg.daemon_address:
        sock = ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, 10000)
        sock.connect(msg.daemon_address)
        state.peer_push_sockets[peer_id] = sock

    if state.local_registered:
        await init_single_peer(state, ctx, peer_id, peer_info)

    sys.stderr.write(f"[daemon] Peer announce received from {peer_id}\n")


async def _register_peer_pool(state: WorkerState, msg: MsgPeerKvHandles) -> None:
    """Open the peer parity pools in the copy worker."""
    if state.transport != "nvlink":
        return
    reply = await pcie_request(
        state,
        MsgRegisterPeerPool(
            peer_id=msg.instance_id,
            gpu_id=msg.gpu_id,
            pool_handles=dict(msg.pool_handles),
            pool_handle_offsets=dict(msg.pool_handle_offsets),
        ),
    )
    if not reply.ok:
        raise RuntimeError(
            f"register_peer_pool failed for {msg.instance_id}: {reply.data}"
        )
    sys.stderr.write(
        f"[daemon] peer pool registered: instance={msg.instance_id} gpu={msg.gpu_id}\n"
    )
