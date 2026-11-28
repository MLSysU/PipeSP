"""NVLink copy worker: opens local and peer KV pools through CUDA IPC and
pulls layers directly with coalesced cudaMemcpyPeerAsync copies."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import signal
import sys
import threading
from typing import Any

import torch
import zmq

from vllm.pipesp.cuda_ipc_utils import open_event_from_ipc_handle
from vllm.pipesp.messages import (
    MsgPciePull,
    MsgPcieRegisterLocal,
    MsgPcieRegisterPeer,
    MsgRegisterPeerPool,
    MsgReply,
    Op,
    deserialize,
    serialize,
)
from vllm.pipesp.pcie_pull import _load_cudart


class CudaIpcMemHandle(ctypes.Structure):
    """cudaIpcMemHandle_t (64 opaque bytes)."""

    _fields_ = [("reserved", ctypes.c_char * 64)]


def _declare_cudart(cudart: ctypes.CDLL) -> None:
    cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    cudart.cudaSetDevice.restype = ctypes.c_int
    cudart.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    cudart.cudaDeviceEnablePeerAccess.restype = ctypes.c_int
    cudart.cudaIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        CudaIpcMemHandle,
        ctypes.c_uint,
    ]
    cudart.cudaIpcOpenMemHandle.restype = ctypes.c_int
    cudart.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    cudart.cudaIpcCloseMemHandle.restype = ctypes.c_int
    cudart.cudaMemcpyPeerAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    cudart.cudaMemcpyPeerAsync.restype = ctypes.c_int
    cudart.cudaGetErrorString.argtypes = [ctypes.c_int]
    cudart.cudaGetErrorString.restype = ctypes.c_char_p


def _check(cudart: ctypes.CDLL, code: int, what: str) -> None:
    if code == 0:
        return
    message = cudart.cudaGetErrorString(code).decode(errors="replace")
    raise RuntimeError(f"{what} failed: {code} ({message})")


def _pool_parity(layer_name: str) -> int:
    """Parity ordinal in an async SP pool tensor name."""
    return int(layer_name.split(".")[2]) % 2


def _copy_runs(
    src_block_ids: list[int], dst_block_ids: list[int]
) -> list[tuple[int, int]]:
    """Runs where both source and destination block ids are contiguous ->
    [(start index, block count)]."""
    runs: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(src_block_ids) + 1):
        if index == len(src_block_ids) or (
            src_block_ids[index] != src_block_ids[index - 1] + 1
            or dst_block_ids[index] != dst_block_ids[index - 1] + 1
        ):
            runs.append((start, index - start))
            start = index
    return runs


class NvlinkWorkerProcess:
    """Per-instance worker that owns the local KV pool pointers."""

    def __init__(self, ipc_addr: str, reply_ipc_addr: str, gpu_id: int):
        self._ipc_addr = ipc_addr
        self._reply_ipc_addr = reply_ipc_addr
        self._gpu_id = gpu_id

        torch.cuda.set_device(gpu_id)
        self._device = torch.device(f"cuda:{gpu_id}")
        self._cudart = _load_cudart()
        _declare_cudart(self._cudart)
        # cudart may be a separate copy from torch's; open under this device.
        _check(self._cudart, self._cudart.cudaSetDevice(gpu_id), "cudaSetDevice")
        self._load_stream = torch.cuda.Stream(device=self._device)

        self._ctx = zmq.Context()
        self._pull = self._ctx.socket(zmq.PULL)
        self._pull.setsockopt(zmq.LINGER, 0)
        self._pull.setsockopt(zmq.RCVHWM, 10000)
        self._pull.bind(ipc_addr)

        self._push = self._ctx.socket(zmq.PUSH)
        self._push.setsockopt(zmq.LINGER, 0)
        self._push.setsockopt(zmq.SNDHWM, 10000)
        self._push.connect(reply_ipc_addr)
        self._push_lock = threading.Lock()

        self._block_stride_bytes: int = 0
        self._pool_prefix_blocks: int = 0
        self._pool_full_blocks: int = 0
        self._local_pools: dict[int, int] = {}
        self._peer_pools: dict[int, dict[str, Any]] = {}
        self._peer_block_ids: dict[int, tuple[list[int], list[int]]] = {}
        self._opened_handles: list[ctypes.c_void_p] = []
        self._load_done_events: list[torch.cuda.Event] = []
        self._offload_done_events: list[torch.cuda.Event] = []

        self._running = True
        sys.stderr.write(
            f"[nvlink_worker] pid={os.getpid()} gpu={gpu_id} "
            f"pull={ipc_addr} push→{reply_ipc_addr}\n"
        )
        sys.stderr.flush()

    def _send_reply(self, reply: MsgReply) -> None:
        data = serialize(reply)
        with self._push_lock:
            self._push.send(data)

    def _open_events(self, hex_handles: list[str]) -> list[torch.cuda.Event]:
        return [
            open_event_from_ipc_handle(self._gpu_id, bytes.fromhex(h))
            for h in hex_handles
        ]

    def _open_raw_pool(self, raw_handle: str, offset: int) -> int:
        handle = CudaIpcMemHandle.from_buffer_copy(bytes.fromhex(raw_handle))
        opened = ctypes.c_void_p()
        _check(
            self._cudart,
            self._cudart.cudaIpcOpenMemHandle(
                ctypes.byref(opened),
                handle,
                1,  # cudaIpcMemLazyEnablePeerAccess
            ),
            "cudaIpcOpenMemHandle",
        )
        self._opened_handles.append(opened)
        return opened.value + offset

    def _handle_register_local(self, msg: MsgPcieRegisterLocal) -> MsgReply:
        self._block_stride_bytes = msg.model_meta["block_stride_bytes"]
        self._pool_prefix_blocks = msg.pool_prefix_blocks
        self._pool_full_blocks = msg.pool_full_blocks

        for layer_name, info in msg.kv_cache_handles.items():
            raw_handle = info.get("raw_handle")
            if not raw_handle:
                continue
            self._local_pools[_pool_parity(layer_name)] = self._open_raw_pool(
                raw_handle, int(info.get("offset", 0))
            )

        self._load_done_events = self._open_events(msg.load_done_event_handles)
        self._offload_done_events = self._open_events(msg.offload_done_event_handles)
        sys.stderr.write(
            f"[nvlink_worker] local pools={sorted(self._local_pools)} "
            f"load_events={len(self._load_done_events)}\n"
        )
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _handle_register_peer(self, msg: MsgPcieRegisterPeer) -> MsgReply:
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _handle_register_peer_pool(self, msg: MsgRegisterPeerPool) -> MsgReply:
        if msg.peer_id in self._peer_pools:
            return MsgReply(seq_id=msg.seq_id, ok=True)

        code = self._cudart.cudaDeviceEnablePeerAccess(msg.gpu_id, 0)
        if code not in (0, 704):  # 704 = peer access already enabled
            _check(self._cudart, code, "cudaDeviceEnablePeerAccess")

        ptrs: dict[int, int] = {}
        for parity_text, handle_hex in msg.pool_handles.items():
            ptrs[int(parity_text)] = self._open_raw_pool(
                handle_hex, int(msg.pool_handle_offsets.get(parity_text, 0))
            )
        self._peer_pools[msg.peer_id] = {
            "ptrs": ptrs,
            "gpu_id": msg.gpu_id,
        }
        sys.stderr.write(
            f"[nvlink_worker] peer pool: peer={msg.peer_id} "
            f"gpu={msg.gpu_id} parity={sorted(ptrs)}\n"
        )
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _handle_pull(self, msg: MsgPciePull) -> MsgReply:
        if msg.layer_id == 0:
            self._peer_block_ids[msg.peer_id] = (
                msg.src_block_ids,
                msg.dst_block_ids,
            )
            src_block_ids = msg.src_block_ids
            dst_block_ids = msg.dst_block_ids
        else:
            src_block_ids, dst_block_ids = self._peer_block_ids[msg.peer_id]

        peer = self._peer_pools[msg.peer_id]
        stride = self._block_stride_bytes
        parity = msg.layer_id % 2
        src_pool = peer["ptrs"][parity]
        dst_pool = self._local_pools[parity]
        slice_base = (
            self._pool_prefix_blocks + (msg.layer_id // 2) * self._pool_full_blocks
        )

        for start, count in _copy_runs(src_block_ids, dst_block_ids):
            src_ptr = src_pool + (slice_base + src_block_ids[start]) * stride
            dst_ptr = dst_pool + dst_block_ids[start] * stride
            _check(
                self._cudart,
                self._cudart.cudaMemcpyPeerAsync(
                    ctypes.c_void_p(dst_ptr),
                    self._gpu_id,
                    ctypes.c_void_p(src_ptr),
                    peer["gpu_id"],
                    count * stride,
                    ctypes.c_void_p(self._load_stream.cuda_stream),
                ),
                "cudaMemcpyPeerAsync",
            )

        self._load_done_events[msg.layer_id].record(self._load_stream)
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def run(self) -> None:
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_running", False))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "_running", False))

        while self._running:
            try:
                data = self._pull.recv()
            except Exception:
                break

            msg = deserialize(data)
            op = msg.op

            if op == Op.PCIE_REGISTER_LOCAL:
                try:
                    self._send_reply(self._handle_register_local(msg))
                except Exception as e:
                    self._send_reply(
                        MsgReply(seq_id=msg.seq_id, ok=False, data={"err": str(e)})
                    )
            elif op == Op.PCIE_REGISTER_PEER:
                self._send_reply(self._handle_register_peer(msg))
            elif op == Op.REGISTER_PEER_POOL:
                try:
                    self._send_reply(self._handle_register_peer_pool(msg))
                except Exception as e:
                    self._send_reply(
                        MsgReply(seq_id=msg.seq_id, ok=False, data={"err": str(e)})
                    )
            elif op == Op.PCIE_PULL:
                self._send_reply(self._handle_pull(msg))
            elif op == Op.PCIE_SHUTDOWN:
                self._send_reply(MsgReply(seq_id=msg.seq_id, ok=True))
                break
            else:
                self._send_reply(
                    MsgReply(
                        seq_id=msg.seq_id,
                        ok=False,
                        data={"err": f"unknown op: {op}"},
                    )
                )

        self._running = False
        for handle in self._opened_handles:
            with contextlib.suppress(Exception):
                self._cudart.cudaIpcCloseMemHandle(handle)
        self._pull.close(linger=0)
        self._push.close(linger=0)
        self._ctx.term()
        sys.stderr.write("[nvlink_worker] shutdown complete\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NVLink copy worker")
    parser.add_argument("--ipc-addr", required=True)
    parser.add_argument("--reply-ipc-addr", required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    args = parser.parse_args()

    worker = NvlinkWorkerProcess(
        ipc_addr=args.ipc_addr,
        reply_ipc_addr=args.reply_ipc_addr,
        gpu_id=args.gpu_id,
    )
    worker.run()
    # CUDA IPC/P2P teardown can block interpreter exit; resources are closed.
    sys.stderr.flush()
    os._exit(0)
