"""KV Transfer Daemon — main loop entry point.

Started via `python -m vllm.pipesp.daemon_stub`.
daemon_launcher.launch_process also uses this module path.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys

import zmq
import zmq.asyncio

from vllm.pipesp.daemon_handlers import handle_msg
from vllm.pipesp.messages import deserialize
from vllm.pipesp.worker_state import WorkerState


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--instance-id", required=True)
    p.add_argument("--worker-id", type=int, required=True)
    p.add_argument(
        "--num-instances",
        type=int,
        required=True,
        help="Total number of vLLM instances in this macro deployment",
    )
    p.add_argument(
        "--peer-listen-port",
        type=int,
        required=True,
        help="TCP port for all communication (worker + peers)",
    )
    p.add_argument(
        "--shm-group-id",
        default="0",
        help="Shared memory group ID for multi-group isolation",
    )
    # PP fields: use default values when PP=1
    p.add_argument(
        "--pp-rank",
        type=int,
        default=0,
        help="Pipeline-parallel rank of this daemon's owning worker",
    )
    p.add_argument(
        "--pp-size", type=int, default=1, help="Pipeline-parallel world size"
    )
    # TP fields: use default values when TP=1
    p.add_argument(
        "--tp-rank",
        type=int,
        default=0,
        help="Tensor-parallel rank of this daemon's owning worker",
    )
    p.add_argument("--tp-size", type=int, default=1, help="Tensor-parallel world size")
    # Pre-created shm segment name; empty string = auto-create
    p.add_argument(
        "--shm-name",
        default="",
        help="Pre-created shared memory segment name. "
        "Empty string = auto-create per shm-group-id.",
    )
    p.add_argument(
        "--transport",
        choices=("pcie", "nvlink"),
        default="pcie",
        help="KV transport backend",
    )
    return p.parse_args()


async def _poll_pcie_replies(state: WorkerState) -> None:
    """Background task: recv PCIe worker replies and resolve futures."""
    while True:
        try:
            data = await state.pcie_reply_pull.recv()
        except zmq.ZMQError:
            break
        reply = deserialize(data)
        fut = state.pcie_pending.pop(reply.seq_id, None)
        if fut is not None and not fut.done():
            fut.set_result(reply)


async def run_daemon(state: WorkerState) -> None:
    ctx = zmq.asyncio.Context()

    # Main PULL socket: receives all inbound messages (worker + peers)
    pull_sock = ctx.socket(zmq.PULL)
    pull_sock.setsockopt(zmq.LINGER, 0)
    pull_sock.setsockopt(zmq.RCVHWM, 10000)
    pull_sock.bind(f"tcp://0.0.0.0:{state.peer_listen_port}")

    # Worker reply PUSH socket: predetermined port = peer_listen_port + 1
    reply_port = state.peer_listen_port + 1
    reply_push = ctx.socket(zmq.PUSH)
    reply_push.setsockopt(zmq.LINGER, 0)
    reply_push.setsockopt(zmq.SNDHWM, 10000)
    reply_push.connect(f"tcp://127.0.0.1:{reply_port}")
    state.worker_reply_push = reply_push

    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shutdown.set)

    # Bind the offload serial gate to this event loop
    state.offload_cond = asyncio.Condition()

    sys.stderr.write(
        f"[daemon] instance={state.instance_id} worker={state.worker_id} "
        f"pid={os.getpid()} transport={state.transport} "
        f"listening on tcp://0.0.0.0:{state.peer_listen_port} "
        f"reply→tcp://127.0.0.1:{reply_port}\n"
    )
    sys.stderr.flush()

    poller = zmq.asyncio.Poller()
    poller.register(pull_sock, zmq.POLLIN)

    try:
        while not shutdown.is_set():
            events = dict(await poller.poll(timeout=100))
            if pull_sock in events:
                data = await pull_sock.recv()
                msg = deserialize(data)
                asyncio.create_task(handle_msg(state, ctx, msg))
    finally:
        from vllm.pipesp.daemon_ipc import shutdown_pcie_worker

        shutdown_pcie_worker(state)

        # Close peer push sockets
        for sock in state.peer_push_sockets.values():
            sock.close(linger=0)

        if state.worker_reply_push is not None:
            state.worker_reply_push.close(linger=0)
        if state.pcie_push is not None:
            state.pcie_push.close(linger=0)
        if state.pcie_reply_pull is not None:
            state.pcie_reply_pull.close(linger=0)

        pull_sock.close(linger=0)
        ctx.term()


def main() -> int:
    args = parse_args()
    state = WorkerState(args)
    asyncio.run(run_daemon(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
