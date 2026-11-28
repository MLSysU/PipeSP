"""PCIe worker subprocess management and peer registration."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time

import zmq

from vllm.pipesp.messages import (
    MsgPcieRegisterLocal,
    MsgPcieRegisterPeer,
    MsgPcieShutdown,
    MsgReply,
    serialize,
)
from vllm.pipesp.worker_state import WorkerState

# ---- PCIe worker subprocess management ----

_PCIE_WORKER_MODULE = "vllm.pipesp.pcie_pull"
_NVLINK_WORKER_MODULE = "vllm.pipesp.nvlink_pull"


def physical_gpu_id(logical_id: int) -> int:
    """Logical index in this process's visible list → physical GPU ID."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [part for part in visible.split(",") if part]
    if visible and len(ids) > logical_id and all(part.isdigit() for part in ids):
        return int(ids[logical_id])
    return logical_id


def _spawn_copy_worker(state: WorkerState) -> None:
    """Spawn the data-plane worker selected by the transport."""
    ipc_path = (
        f"/tmp/pipesp_pcie_{state.instance_id}_{state.worker_id}_pp{state.pp_rank}.sock"
    )
    ipc_addr = f"ipc://{ipc_path}"

    reply_ipc_path = (
        f"/tmp/pipesp_pcie_reply_{state.instance_id}_{state.worker_id}"
        f"_pp{state.pp_rank}.sock"
    )
    reply_ipc_addr = f"ipc://{reply_ipc_path}"

    for p in (ipc_path, reply_ipc_path):
        if os.path.exists(p):
            os.unlink(p)

    gpu_id = state.model_meta.get("gpu_id", 0)
    python = sys.executable
    module = (
        _NVLINK_WORKER_MODULE if state.transport == "nvlink" else _PCIE_WORKER_MODULE
    )
    env = None
    if state.transport == "nvlink":
        # Peer-pool IPC mappings and peer access need visibility of all GPUs
        gpu_id = physical_gpu_id(gpu_id)
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)

    cmd = [
        python,
        "-m",
        module,
        "--ipc-addr",
        ipc_addr,
        "--reply-ipc-addr",
        reply_ipc_addr,
        "--gpu-id",
        str(gpu_id),
    ]

    sys.stderr.write(f"[daemon] Spawning copy worker: {' '.join(cmd)}\n")
    proc = subprocess.Popen(
        cmd,
        stdout=sys.stderr,
        stderr=sys.stderr,
        close_fds=True,
        env=env,
    )

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"PCIe worker exited with code {proc.returncode} before binding"
            )
        if os.path.exists(ipc_path):
            break
        time.sleep(0.05)
    else:
        proc.kill()
        raise TimeoutError(f"PCIe worker did not bind {ipc_addr} within 60s")

    state.pcie_proc = proc
    state.pcie_ipc_addr = ipc_addr
    state.pcie_reply_ipc_addr = reply_ipc_addr
    sys.stderr.write(f"[daemon] PCIe worker ready: pid={proc.pid} addr={ipc_addr}\n")


async def pcie_request(state: WorkerState, msg) -> MsgReply:
    """Send request to PCIe worker and wait for reply via Future."""
    state.pcie_seq_counter += 1
    seq_id = state.pcie_seq_counter
    msg.seq_id = seq_id

    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    state.pcie_pending[seq_id] = fut

    await state.pcie_push.send(serialize(msg), zmq.NOBLOCK)
    return await fut


async def init_pcie_backend(state: WorkerState, ctx: zmq.asyncio.Context) -> None:
    """Spawn the PCIe worker subprocess and register the local KV cache."""
    state.block_stride_bytes = state.model_meta["block_stride_bytes"]

    _spawn_copy_worker(state)

    # PUSH socket → PCIe worker (send commands)
    push_sock = ctx.socket(zmq.PUSH)
    push_sock.setsockopt(zmq.LINGER, 0)
    push_sock.setsockopt(zmq.SNDHWM, 10000)
    push_sock.connect(state.pcie_ipc_addr)
    state.pcie_push = push_sock

    # PULL socket ← PCIe worker (receive replies)
    pull_sock = ctx.socket(zmq.PULL)
    pull_sock.setsockopt(zmq.LINGER, 0)
    pull_sock.setsockopt(zmq.RCVHWM, 10000)
    pull_sock.bind(state.pcie_reply_ipc_addr)
    state.pcie_reply_pull = pull_sock

    # Start background task to poll PCIe replies
    from vllm.pipesp.daemon_stub import _poll_pcie_replies

    asyncio.create_task(_poll_pcie_replies(state))

    # Register local KV cache + shm params + per-layer IPC events with PCIe worker
    msg = MsgPcieRegisterLocal(
        kv_cache_handles=state.kv_cache_handles,
        model_meta=state.model_meta,
        shm_group_id=state.shm_group_id,
        shm_num_instances=state.shm_num_instances,
        shm_max_blocks=state.shm_max_blocks,
        shm_instance_id=state.instance_id,
        shm_num_layers=state.num_layers,
        shm_name=state.shm_name,
        pool_prefix_blocks=state.pool_prefix_blocks,
        pool_full_blocks=state.pool_full_blocks,
        load_done_event_handles=state.load_done_event_handles,
        offload_done_event_handles=state.offload_done_event_handles,
    )
    reply = await pcie_request(state, msg)
    if not reply.ok:
        raise RuntimeError(f"PCIe worker register_local failed: {reply.data}")

    sys.stderr.write(
        f"[daemon] PCIe backend initialized via worker process: "
        f"block_stride={state.block_stride_bytes}\n"
    )


async def init_single_peer(
    state: WorkerState, ctx: zmq.asyncio.Context, peer_id: int, peer_info: dict
) -> None:
    """Register a peer with the PCIe worker (peer_id only, no IPC tensors)."""
    msg = MsgPcieRegisterPeer(peer_id=peer_id)
    reply = await pcie_request(state, msg)
    if not reply.ok:
        sys.stderr.write(
            f"[daemon] PCIe worker register_peer failed for {peer_id}: {reply.data}\n"
        )
        return

    state.peer_infos[peer_id] = peer_info
    registered_peers = sum(1 for pid in state.peer_infos if pid != state.instance_id)
    if registered_peers >= state.num_instances - 1:
        state.peers_ready = True

    sys.stderr.write(f"[daemon] Peer registered in PCIe worker: {peer_id}\n")


def shutdown_pcie_worker(state: WorkerState) -> None:
    """Shut down the PCIe worker subprocess."""
    if state.pcie_push is not None:
        try:
            msg = MsgPcieShutdown()
            state.pcie_push.send(serialize(msg), zmq.NOBLOCK)
        except Exception:
            pass
        state.pcie_push.close(linger=0)
        state.pcie_push = None

    if state.pcie_reply_pull is not None:
        state.pcie_reply_pull.close(linger=0)
        state.pcie_reply_pull = None

    if state.pcie_proc is not None:
        try:
            state.pcie_proc.terminate()
            state.pcie_proc.wait(timeout=3.0)
        except Exception:
            try:
                state.pcie_proc.kill()
                state.pcie_proc.wait(timeout=2.0)
            except Exception:
                pass
