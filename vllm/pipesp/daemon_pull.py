"""daemon_pull — pull execution, offload completion detection, fan-out
notification, and spec release."""

from __future__ import annotations

import asyncio
import sys
from collections import deque

import zmq

from vllm.pipesp.messages import (
    MsgNotify,
    MsgPcieOffload,
    MsgPciePull,
    MsgReleaseSpec,
    serialize,
)
from vllm.pipesp.worker_state import WorkerState


async def wait_compute_then_notify(
    state: WorkerState,
    ctx: zmq.asyncio.Context,
    req_idx: int,
    global_layer_id: int,
    local_layer_id: int,
    src_cp_rank: int,
) -> None:
    """Wait for this layer's compute_done → D2H offload → fan-out notify to
    downstream.

    The protocol layer_id is global (downstream restores local via the ordinal
    map); this process's events / KV ptrs / PCIe worker are all indexed by
    local.

    Offload serial gate: within one req, layers enter offload in 0..N-1 order;
    across reqs, the turn passes after the previous req's last layer completes.
    This protects the PCIe worker's per-req block-table cache (cached at
    layer 0, reused by later layers) from concurrent overwrites.
    """
    event = state.local_compute_events[local_layer_id]
    while not event.query():
        await asyncio.sleep(0)

    cond = state.offload_cond
    async with cond:
        while not (
            (state.offload_owner_req is None and local_layer_id == 0)
            or (
                state.offload_owner_req == req_idx
                and state.offload_next_layer == local_layer_id
            )
        ):
            await cond.wait()
        if state.offload_owner_req is None:
            state.offload_owner_req = req_idx
            state.offload_next_layer = 0

    from vllm.pipesp.daemon_ipc import pcie_request

    pull_task = state.pull_tasks.get(req_idx)
    # The tail releases this req's pull_tasks after the last layer completes;
    # the event.query() busy-wait loop may wake only after that. At that point
    # the req no longer needs offload/notify, so short-circuit safely, but the
    # serial gate must be released or later reqs can never enter.
    if pull_task is None:
        async with cond:
            state.offload_owner_req = None
            state.offload_next_layer = 0
            cond.notify_all()
        return
    # At layer 0, pass block_ids so the PCIe worker caches them; later layers
    # pass none. block_ids = full-block allocator IDs of this rank's chunk
    # (= shm slot numbers); the GPU slice address is derived per layer by the
    # PCIe worker (slice base + id).
    if local_layer_id == 0:
        msg = MsgPcieOffload(
            layer_id=local_layer_id, block_ids=pull_task.get("src_block_ids", [])
        )
    else:
        msg = MsgPcieOffload(layer_id=local_layer_id)
    await pcie_request(state, msg)

    # The layer-0 notify carries chunk block IDs; downstream pulls from the
    # corresponding shm slots accordingly
    src_block_ids = pull_task.get("src_block_ids", []) if local_layer_id == 0 else None
    sys.stderr.write(
        f"[daemon] wait_compute_then_notify send: req={req_idx} "
        f"layer={global_layer_id} (local={local_layer_id}) "
        f"src_cp_rank={src_cp_rank}\n"
    )
    await send_fan_out_notify(
        state, ctx, req_idx, global_layer_id, src_cp_rank, src_block_ids
    )

    async with cond:
        if local_layer_id + 1 >= state.num_layers:
            state.offload_owner_req = None
            state.offload_next_layer = 0
            state.offload_done_reqs.add(req_idx)
            check_drained(state, req_idx, pull_task)
        else:
            state.offload_next_layer = local_layer_id + 1
        cond.notify_all()


async def wait_compute_then_notify_nvlink(
    state: WorkerState,
    ctx: zmq.asyncio.Context,
    req_idx: int,
    global_layer_id: int,
    local_layer_id: int,
    src_cp_rank: int,
) -> None:
    """Wait for this layer's compute_done → fan-out notify to downstream (no
    offload).

    Source KV stays on the GPU; downstream pulls directly from this instance's
    pool on notification.
    """
    event = state.local_compute_events[local_layer_id]
    while not event.query():
        await asyncio.sleep(0)

    pull_task = state.pull_tasks.get(req_idx)
    if pull_task is None:
        return
    src_block_ids = pull_task.get("src_block_ids", []) if local_layer_id == 0 else None
    await send_fan_out_notify(
        state, ctx, req_idx, global_layer_id, src_cp_rank, src_block_ids
    )
    if local_layer_id + 1 >= state.num_layers:
        state.offload_done_reqs.add(req_idx)
        check_drained(state, req_idx, pull_task)


async def send_fan_out_notify(
    state: WorkerState,
    ctx: zmq.asyncio.Context,
    req_idx: int,
    global_layer_id: int,
    src_cp_rank: int,
    src_block_ids: list[int] | None = None,
) -> None:
    """Broadcast NOTIFY (global layer_id) to all downstream daemons.

    When src_block_ids is not None (layer 0), it is attached so downstream can
    register the source for the first time (src_instance_id + the source
    chunk's full block IDs).
    """
    pull_task = state.pull_tasks.get(req_idx)
    if pull_task is None:
        return
    downstream_ids = pull_task.get("downstream_instance_ids", [])
    if not downstream_ids:
        return

    msg = MsgNotify(
        req_idx=req_idx,
        layer_id=global_layer_id,
        src_cp_rank=src_cp_rank,
        src_instance_id=state.instance_id,
        src_block_ids=src_block_ids or [],
    )
    data = serialize(msg)

    for peer_id in downstream_ids:
        sock = state.peer_push_sockets.get(peer_id)
        await sock.send(data, zmq.NOBLOCK)


async def execute_pull(
    state: WorkerState,
    ctx: zmq.asyncio.Context,
    req_idx: int,
    global_layer_id: int,
    src_cp_rank: int,
) -> None:
    """Execute one layer's H2D pull from the source instance's shm partition
    via the PCIe worker.

    global_layer_id comes from the NOTIFY / drain paths; after conversion to
    local it indexes this process's arrays and is sent to the PCIe worker
    (whose internal arrays are indexed by local layer).

    Pull serial gate: one slot per src_cp_rank — different srcs run
    concurrently, while on the same src, reqs hand over as a whole and layers
    within a req increase in order. This protects the PCIe worker's per-src
    block-table cache from concurrent overwrites.
    """
    from vllm.pipesp.daemon_ipc import pcie_request

    local_layer_id = state.to_local_layer(global_layer_id)
    pull_task = state.pull_tasks.get(req_idx)
    started = pull_task.setdefault("pull_started", set())
    key = (src_cp_rank, local_layer_id)
    if key in started:
        return
    started.add(key)

    if state.attn_done_events:
        while state.active_pull_req != req_idx:
            await asyncio.sleep(0)

    cond = state.pull_conds.get(src_cp_rank)
    if cond is None:
        cond = asyncio.Condition()
        state.pull_conds[src_cp_rank] = cond
        state.pull_owner_req[src_cp_rank] = None
        state.pull_next_layer[src_cp_rank] = 0
    async with cond:
        while not (
            (state.pull_owner_req.get(src_cp_rank) is None and local_layer_id == 0)
            or (
                state.pull_owner_req.get(src_cp_rank) == req_idx
                and state.pull_next_layer[src_cp_rank] == local_layer_id
            )
        ):
            await cond.wait()
        if state.pull_owner_req.get(src_cp_rank) is None:
            state.pull_owner_req[src_cp_rank] = req_idx
            state.pull_next_layer[src_cp_rank] = 0

    if state.attn_done_events:
        target = (req_idx, local_layer_id)
        parity = local_layer_id % 2
        while True:
            owner = state.prefix_pool_owners[parity]
            if state.active_pull_req == req_idx and (
                owner is None or owner == target or owner in state.attn_released
            ):
                # No await between checking and claiming: other sources for
                # this layer may join, but another layer must await its reader.
                if owner != target:
                    state.attn_released.discard(owner)
                state.prefix_pool_owners[parity] = target
                break
            await asyncio.sleep(0)

    src_info = pull_task["sources"].get(src_cp_rank)
    src_instance_id = src_info["src_instance_id"]

    start, end = pull_task["recv_block_segments"][src_cp_rank]
    # Shm source-side slot = the source chunk's full-block allocator ID
    # (written by ID during offload); GPU destination = the shared prefix
    # segment [start, end)
    src_block_ids = src_info["src_block_ids"]
    dst_block_ids = list(range(start, end))

    # At layer 0, pass the block table so the PCIe worker caches it; later
    # layers pass none
    if local_layer_id == 0:
        msg = MsgPciePull(
            peer_id=src_instance_id,
            layer_id=local_layer_id,
            src_block_ids=src_block_ids,
            dst_block_ids=dst_block_ids,
        )
    else:
        msg = MsgPciePull(
            peer_id=src_instance_id,
            layer_id=local_layer_id,
        )
    await pcie_request(state, msg)

    pull_task["pull_done"][src_cp_rank][local_layer_id] = True
    pull_task["pull_done_count"] += 1

    async with cond:
        if local_layer_id + 1 >= state.num_layers:
            state.pull_owner_req[src_cp_rank] = None
            state.pull_next_layer[src_cp_rank] = 0
        else:
            state.pull_next_layer[src_cp_rank] = local_layer_id + 1
        cond.notify_all()

    if pull_task["pull_done_count"] == pull_task["pull_done_total"]:
        await broadcast_release_spec(state, ctx, req_idx)
        check_drained(state, req_idx, pull_task)


def release_local_spec(state: WorkerState, req_idx: int) -> None:
    """Drop this req's per-request state (pull_tasks + chunk_queue entry)."""
    state.pull_tasks.pop(req_idx, None)
    state.chunk_queue = deque(c for c in state.chunk_queue if c["req_idx"] != req_idx)


async def broadcast_release_spec(
    state: WorkerState, ctx: zmq.asyncio.Context, req_idx: int
) -> None:
    """This rank finished all pulls (shm slots are no longer read) → notify
    all upstream daemons.

    Carries src_instance_id so upstream can accumulate release coverage per
    sender.
    """
    pull_task = state.pull_tasks.get(req_idx)
    if pull_task is None:
        return
    upstream_ids = pull_task.get("upstream_instance_ids", [])
    if upstream_ids:
        msg = MsgReleaseSpec(req_idx=req_idx, src_instance_id=state.instance_id)
        data = serialize(msg)
        for peer_id in upstream_ids:
            sock = state.peer_push_sockets.get(peer_id)
            if sock is not None:
                await sock.send(data, zmq.NOBLOCK)
        sys.stderr.write(
            f"[daemon] release_spec broadcast: req={req_idx} upstream={upstream_ids}\n"
        )


def check_drained(state: WorkerState, req_idx: int, pull_task: dict) -> None:
    """Drain check and handling: this rank finished pulling + all downstream
    releases received + this rank's offload serial gate passed the last layer.

    If satisfied, put req_idx in the piggyback queue (reported to the worker
    via the layer_ready reply) and clean up this req's per-req state.
    """
    if not all(all(row) for row in pull_task["pull_done"]):
        return
    downstream = set(pull_task["downstream_instance_ids"])
    if downstream - state.downstream_releases.get(req_idx, set()):
        return
    if req_idx not in state.offload_done_reqs:
        return
    state.transfer_done_queue.append(req_idx)
    state.downstream_releases.pop(req_idx, None)
    state.offload_done_reqs.discard(req_idx)
    state.state_arrivals = {a for a in state.state_arrivals if a[0] != req_idx}
    release_local_spec(state, req_idx)
    sys.stderr.write(f"[daemon] req drained: req={req_idx}\n")
