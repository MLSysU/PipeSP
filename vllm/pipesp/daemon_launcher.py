"""Daemon launcher — spawns / shuts down each worker's KV Transfer Daemon from
the vLLM worker side.

Call relationships:
    GpuWorker.init_device  ──►  launch_process(...)  →  Popen(daemon_stub)
    GpuWorker teardown / atexit ──►  KV_Transfer_Worker_Handle.terminate()
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import time
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_MODULE = "vllm.pipesp.daemon_stub"


@dataclass
class KV_Transfer_Worker_Handle:
    """Handle to a single-worker daemon sidecar process."""

    instance_id: int
    worker_id: int
    port: int
    proc: subprocess.Popen

    @property
    def tcp_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.port}"

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def terminate(self, timeout: float = 5.0) -> None:
        """SIGTERM → wait → SIGKILL fallback. Idempotent."""
        if not self.is_alive():
            return
        try:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "pipesp daemon (worker=%d, pid=%d) did not exit in %.1fs, "
                    "sending SIGKILL",
                    self.worker_id,
                    self.proc.pid,
                    timeout,
                )
                self.proc.kill()
                self.proc.wait(timeout=timeout)
        except Exception:
            pass


def _tcp_ping(addr: str, timeout_ms: int = 3000) -> bool:
    """Try a ZMQ PUSH/PULL ping to the daemon. Returns True if responsive."""
    import zmq

    from vllm.pipesp.messages import MsgPing, deserialize, serialize

    ctx = zmq.Context.instance()

    # Derive reply port from daemon port
    parts = addr.rsplit(":", 1)
    daemon_port = int(parts[1])
    reply_port = daemon_port + 1
    reply_host = parts[0].replace("tcp://", "")
    reply_addr = f"tcp://{reply_host}:{reply_port}"

    pull_sock = ctx.socket(zmq.PULL)
    pull_sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    pull_sock.setsockopt(zmq.LINGER, 0)
    pull_sock.bind(reply_addr)

    push_sock = ctx.socket(zmq.PUSH)
    push_sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    push_sock.setsockopt(zmq.LINGER, 0)
    push_sock.connect(addr)

    try:
        msg = MsgPing(seq_id=1)
        push_sock.send(serialize(msg))
        data = pull_sock.recv()
        reply = deserialize(data)
        return reply.ok
    except Exception:
        return False
    finally:
        push_sock.close(linger=0)
        pull_sock.close(linger=0)


def launch_process(
    instance_id: int,
    worker_id: int,
    python_exe: str | None = None,
    module: str = _DEFAULT_MODULE,
    wait_ready_timeout: float = 60.0,
    num_instances: int | None = None,
    peer_listen_port: int | None = None,
    pp_rank: int = 0,
    pp_size: int = 1,
    tp_rank: int = 0,
    tp_size: int = 1,
    shm_name: str | None = None,
    transport: str = "pcie",
) -> KV_Transfer_Worker_Handle:
    """Fork a daemon sidecar for this worker and wait until TCP port is ready.

    Args:
        num_instances: Total number of vLLM instances in this macro deployment.
        peer_listen_port: TCP port this daemon listens on (required).
        pp_rank / pp_size: Pipeline-parallel rank / world size of the owning
            worker. No CLI flags are attached when PP=1 (the default).
        tp_rank / tp_size: Tensor-parallel rank / world size. No CLI flags are
            attached when TP=1 (the default).
        shm_name: Externally pre-created shared memory segment name (shared
            per pp-stage). When None / empty, the daemon creates it itself.
        transport: Transport backend, pcie (default) or nvlink.
    """
    python = python_exe or sys.executable

    # Read from env vars if not passed explicitly
    if num_instances is None:
        num_instances = int(os.environ.get("PIPESP_NUM_INSTANCES", "1"))
    if peer_listen_port is None:
        peer_listen_port = int(os.environ.get("PIPESP_PEER_PORT", "0"))
    if shm_name is None:
        shm_name = os.environ.get("PIPESP_PP_SHM_NAME", "")

    if not peer_listen_port:
        raise ValueError(
            "peer_listen_port is required (set via arg or PIPESP_PEER_PORT)"
        )

    cmd = [
        python,
        "-m",
        module,
        "--instance-id",
        str(instance_id),
        "--worker-id",
        str(worker_id),
        "--num-instances",
        str(num_instances),
        "--peer-listen-port",
        str(peer_listen_port),
        "--transport",
        transport,
    ]
    # Attach parallelism-dimension flags only when PP>1 / TP>1
    if pp_size > 1:
        cmd += ["--pp-rank", str(pp_rank), "--pp-size", str(pp_size)]
    if tp_size > 1:
        cmd += ["--tp-rank", str(tp_rank), "--tp-size", str(tp_size)]
    if shm_name:
        cmd += ["--shm-name", shm_name]

    logger.info("Spawning pipesp daemon: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=sys.stderr,
        stderr=sys.stderr,
        close_fds=True,
    )
    handle = KV_Transfer_Worker_Handle(
        instance_id=instance_id,
        worker_id=worker_id,
        port=peer_listen_port,
        proc=proc,
    )

    atexit.register(handle.terminate)

    tcp_addr = handle.tcp_addr
    deadline = time.monotonic() + wait_ready_timeout
    while time.monotonic() < deadline:
        if not handle.is_alive():
            raise RuntimeError(
                f"pipesp daemon (worker={worker_id}) exited with code "
                f"{proc.returncode} before binding {tcp_addr}"
            )
        if _tcp_ping(tcp_addr, timeout_ms=1000):
            logger.info(
                "pipesp daemon ready (worker=%d, pid=%d, addr=%s)",
                worker_id,
                proc.pid,
                tcp_addr,
            )
            return handle
        time.sleep(0.1)

    # Timeout: kill the child and raise.
    handle.terminate(timeout=1.0)
    raise TimeoutError(
        f"pipesp daemon (worker={worker_id}) did not bind {tcp_addr} "
        f"within {wait_ready_timeout}s"
    )
