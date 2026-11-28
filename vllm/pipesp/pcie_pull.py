"""PCIePullBackend -- shared pinned memory scheme: 1 offload + 1 load stream."""

from __future__ import annotations

import base64
import ctypes
import mmap
import os
import pickle
import queue
import re
import signal
import sys
import threading
from typing import Any

import torch
import torch.utils.cpp_extension as _cpp_ext

from vllm.pipesp.messages import (
    MsgPcieOffload,
    MsgPciePull,
    MsgPcieRegisterLocal,
    MsgPcieRegisterPeer,
    MsgPcieRegisterState,
    MsgPcieStatePull,
    MsgPcieStatePush,
    MsgReply,
    Op,
    deserialize,
    serialize,
)


def _load_cudart() -> ctypes.CDLL:
    """Load libcudart from the CUDA path bound by PyTorch."""
    cuda_home = _cpp_ext.CUDA_HOME or _cpp_ext._find_cuda_home()
    if cuda_home is None:
        raise RuntimeError("Cannot locate CUDA: set CUDA_HOME or install CUDA toolkit")
    lib_path = os.path.join(cuda_home, "lib64", "libcudart.so")
    if not os.path.isfile(lib_path):
        lib_path = os.path.join(cuda_home, "lib", "libcudart.so")
    return ctypes.CDLL(lib_path)


# ---- Shared KV Buffer ----


class SharedKVBuffer:
    """Manage instance-partitioned shared pinned memory on /dev/shm.

    Layout:
        total = max_blocks * block_stride_bytes
        block j of instance i and layer l is at
        offset = ((i * num_layers + l) * blocks_per_layer + j) * block_stride
        where blocks_per_layer = max_blocks // (num_instances * num_layers)
        Each layer has its own slot band: offload(L+1) never overwrites a slot
        the downstream pull(L) is reading.
    """

    def __init__(
        self,
        group_id: str,
        num_instances: int,
        max_blocks: int,
        block_stride_bytes: int,
        my_instance_id: int,
        shm_name: str = "",
        num_layers: int = 1,
    ):
        self._num_instances = num_instances
        self._num_layers = num_layers
        self._max_blocks = max_blocks
        self._blocks_per_layer = max_blocks // (num_instances * num_layers)
        self._block_stride = block_stride_bytes
        self._my_instance_id = my_instance_id
        self._closed = False

        self._total_size = max_blocks * block_stride_bytes
        # shm segment name: an externally passed shm_name means a per-pp-stage
        # shared segment; otherwise create one from group_id. All instances
        # compute the same total_size (identical KV shape), so concurrent
        # O_CREAT + ftruncate to the same size is idempotent.
        if shm_name:
            self._shm_path = f"/dev/shm/{shm_name}"
        else:
            self._shm_path = f"/dev/shm/pipesp_kv_{group_id}"
        fd = os.open(self._shm_path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(fd, self._total_size)

        self._mm = mmap.mmap(fd, self._total_size)
        os.close(fd)

        # Get the raw pointer of the mmap
        self._ctypes_buf = (ctypes.c_char * self._total_size).from_buffer(self._mm)
        self._base_ptr = ctypes.addressof(self._ctypes_buf)

        # cudaHostRegister (Portable)
        cudart = _load_cudart()
        ret = cudart.cudaHostRegister(
            ctypes.c_void_p(self._base_ptr),
            ctypes.c_size_t(self._total_size),
            ctypes.c_uint(1),  # cudaHostRegisterPortable
        )
        if ret != 0:
            raise RuntimeError(
                f"cudaHostRegister failed (ret={ret}) for {self._shm_path} "
                f"size={self._total_size / 1024 / 1024 / 1024:.1f}GiB: "
                "shm too large or not in registrable memory"
            )
        self._cudart = cudart
        self._registered = True

        sys.stderr.write(
            f"[SharedKVBuffer] path={self._shm_path} "
            f"total={self._total_size / 1024 / 1024:.0f}MB "
            f"instances={num_instances} layers={num_layers} "
            f"total_blocks={max_blocks} "
            f"blocks_per_layer={self._blocks_per_layer} "
            f"stride={block_stride_bytes} my_id={my_instance_id}\n"
        )

    def get_block_ptr(self, instance_id: int, layer_id: int, block_id: int) -> int:
        """Return the host pointer of the given block for an instance and layer
        in shared memory."""
        offset = (
            (instance_id * self._num_layers + layer_id) * self._blocks_per_layer
            + block_id
        ) * self._block_stride
        return self._base_ptr + offset

    def my_block_ptr(self, layer_id: int, block_id: int) -> int:
        """Return the host pointer of the given block in this instance."""
        return self.get_block_ptr(self._my_instance_id, layer_id, block_id)

    def close(self) -> None:
        """Release resources. Idempotent."""
        if self._closed:
            return
        if self._registered:
            self._cudart.cudaHostUnregister(ctypes.c_void_p(self._base_ptr))
            self._registered = False
        del self._ctypes_buf
        self._mm.close()
        self._closed = True

    def __del__(self):
        # Module globals (e.g. contextlib) may already be reclaimed during
        # interpreter teardown; avoid module lookups
        try:  # noqa: SIM105
            self.close()
        except Exception:
            pass


# ---- PCIe Pull Backend ----


class PCIePullBackend:
    """D2H offload + H2D load backend over shared pinned memory (no host sync)."""

    def __init__(
        self,
        local_device: torch.device,
        shm_buffer: SharedKVBuffer,
    ):
        self._shm = shm_buffer
        self._cudart = _load_cudart()
        self._local_device = local_device

        self._offload_stream = torch.cuda.Stream(device=local_device)
        self._load_stream = torch.cuda.Stream(device=local_device)

    @property
    def offload_stream(self) -> torch.cuda.Stream:
        return self._offload_stream

    @property
    def load_stream(self) -> torch.cuda.Stream:
        return self._load_stream

    def _d2h(self, host_ptr: int, dev_ptr: int, size: int, stream: Any) -> None:
        self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(host_ptr),
            ctypes.c_void_p(dev_ptr),
            ctypes.c_size_t(size),
            ctypes.c_int(2),  # cudaMemcpyDeviceToHost
            ctypes.c_void_p(stream.cuda_stream),
        )

    def _h2d(self, dev_ptr: int, host_ptr: int, size: int, stream: Any) -> None:
        self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(dev_ptr),
            ctypes.c_void_p(host_ptr),
            ctypes.c_size_t(size),
            ctypes.c_int(1),  # cudaMemcpyHostToDevice
            ctypes.c_void_p(stream.cuda_stream),
        )

    def issue_offload(
        self,
        src_kv_cache: torch.Tensor,
        block_ids: list[int],
        block_stride_bytes: int,
        done_event: torch.cuda.Event,
        layer_id: int,
        shm_block_ids: list[int],
    ) -> None:
        """D2H: local GPU KV -> shared memory; issue + record event, no sync.

        block_ids are GPU pool block numbers; shm_block_ids are shm slot numbers.
        """
        if not block_ids:
            done_event.record(self._offload_stream)
            return
        src_base = src_kv_cache.data_ptr()
        for gpu_blk, shm_blk in zip(block_ids, shm_block_ids):
            src_ptr = src_base + gpu_blk * block_stride_bytes
            dst_ptr = self._shm.my_block_ptr(layer_id, shm_blk)
            self._d2h(dst_ptr, src_ptr, block_stride_bytes, self._offload_stream)
        done_event.record(self._offload_stream)

    def issue_load(
        self,
        peer_id: int,
        src_block_ids: list[int],
        dst_kv_cache: torch.Tensor,
        dst_block_ids: list[int],
        block_stride_bytes: int,
        done_event: torch.cuda.Event,
        layer_id: int,
    ) -> None:
        """H2D: shared memory peer -> local GPU; issue + record event, no sync."""
        n = len(src_block_ids)
        assert n == len(dst_block_ids)
        if n == 0:
            done_event.record(self._load_stream)
            return
        dst_base = dst_kv_cache.data_ptr()
        for k in range(n):
            src_ptr = self._shm.get_block_ptr(peer_id, layer_id, src_block_ids[k])
            dst_ptr = dst_base + dst_block_ids[k] * block_stride_bytes
            self._h2d(dst_ptr, src_ptr, block_stride_bytes, self._load_stream)
        done_event.record(self._load_stream)


# ---- PCIe Worker Process ----

_LAYER_ID_RE = re.compile(r"\.layers\.(\d+)\.")


def _layer_sort_key(layer_name: str) -> int:
    """Sort by numeric layer index (string order puts layers.10 before layers.2)."""
    m = _LAYER_ID_RE.search(layer_name)
    if m is None:
        raise ValueError(f"cannot parse layer id from {layer_name}")
    return int(m.group(1))


class PCIeWorkerProcess:
    """Dedicated process performing PCIe DMA transfers (via shared pinned memory)."""

    def __init__(self, ipc_addr: str, reply_ipc_addr: str, gpu_id: int):
        import zmq

        self._ipc_addr = ipc_addr
        self._reply_ipc_addr = reply_ipc_addr
        self._gpu_id = gpu_id

        torch.cuda.set_device(gpu_id)
        self._device = torch.device(f"cuda:{gpu_id}")

        self._ctx = zmq.Context()

        # PULL socket: receive commands from daemon
        self._pull = self._ctx.socket(zmq.PULL)
        self._pull.setsockopt(zmq.LINGER, 0)
        self._pull.setsockopt(zmq.RCVHWM, 10000)
        self._pull.bind(ipc_addr)

        # PUSH socket: send replies to daemon
        self._push = self._ctx.socket(zmq.PUSH)
        self._push.setsockopt(zmq.LINGER, 0)
        self._push.setsockopt(zmq.SNDHWM, 10000)
        self._push.connect(reply_ipc_addr)
        # ZMQ sockets are not thread-safe; cross-thread sends need a lock
        self._push_lock = threading.Lock()

        self._backend: PCIePullBackend | None = None
        self._shm: SharedKVBuffer | None = None
        self._block_stride_bytes: int = 0
        self._pool_prefix_blocks: int = 0
        self._pool_full_blocks: int = 0

        self._local_kv_ptrs: list[torch.Tensor] = []

        self._offload_block_ids: list[int] = []
        self._peer_block_ids: dict[int, tuple[list[int], list[int]]] = {}

        # State channel (hybrid linear-layer chain correction): separate small
        # shm segment and per-layer resources
        self._state_kv_tensors: list[torch.Tensor] = []
        self._state_staging: list[torch.Tensor] = []
        self._state_arrived_events: dict[str, list[torch.cuda.Event]] = {}
        self._state_shm: SharedKVBuffer | None = None
        self._state_conv_bytes: int = 0
        self._state_ssm_bytes: int = 0
        self._state_page_bytes: int = 0

        # Per-layer IPC event (created in the worker process and imported
        # across processes)
        self._load_done_events: list[torch.cuda.Event] = []
        self._offload_done_events: list[torch.cuda.Event] = []

        # Queue of offload replies pending sync: (seq_id, layer_id)
        self._offload_pending: queue.Queue[tuple[int, int] | None] = queue.Queue()
        self._offload_reply_thread: threading.Thread | None = None

        self._running = True

        sys.stderr.write(
            f"[pcie_worker] pid={os.getpid()} "
            f"gpu={gpu_id} pull={ipc_addr} push→{reply_ipc_addr}\n"
        )
        sys.stderr.flush()

    @staticmethod
    def _rebuild_ipc_tensors_list(
        handles: dict[str, dict],
    ) -> list[torch.Tensor]:
        """Rebuild IPC tensors from PyTorch reduce_tensor; return a list sorted
        by layer_name."""
        tensors: list[tuple[str, torch.Tensor]] = []
        for layer_name, handle_info in handles.items():
            meta_b64 = handle_info.get("reduce_meta_b64", "")
            if not meta_b64:
                continue
            func, args = pickle.loads(base64.b64decode(meta_b64))
            tensors.append((layer_name, func(*args)))
        tensors.sort(key=lambda x: _layer_sort_key(x[0]))
        return [t for _, t in tensors]

    def _open_events(self, hex_handles: list[str]) -> list[torch.cuda.Event]:
        from vllm.pipesp.cuda_ipc_utils import open_event_from_ipc_handle

        return [
            open_event_from_ipc_handle(self._gpu_id, bytes.fromhex(h))
            for h in hex_handles
        ]

    def _send_reply(self, reply: MsgReply) -> None:
        """Send a reply safely across threads."""
        data = serialize(reply)
        with self._push_lock:
            self._push.send(data)

    def _offload_reply_loop(self) -> None:
        """Dedicated thread: wait for the offload event to complete, then reply.

        D2H must host-sync so the daemon can safely notify the downstream pull;
        moving the sync to a dedicated thread lets the main loop keep issuing
        later operations.
        """
        while self._running:
            item = self._offload_pending.get()
            if item is None:
                break
            seq_id, layer_id = item
            try:
                self._offload_done_events[layer_id].synchronize()
            except Exception as e:
                sys.stderr.write(
                    f"[pcie_worker] offload event sync error layer={layer_id}: {e}\n"
                )
                self._send_reply(
                    MsgReply(seq_id=seq_id, ok=False, data={"err": str(e)})
                )
                continue
            self._send_reply(MsgReply(seq_id=seq_id, ok=True))

    def _handle_register_local(self, msg: MsgPcieRegisterLocal) -> MsgReply:
        """Initialize local KV cache + SharedKVBuffer + PCIePullBackend + IPC
        events."""
        self._block_stride_bytes = msg.model_meta.get("block_stride_bytes", 0)
        self._pool_prefix_blocks = msg.pool_prefix_blocks
        self._pool_full_blocks = msg.pool_full_blocks

        self._local_kv_ptrs = self._rebuild_ipc_tensors_list(msg.kv_cache_handles)

        self._shm = SharedKVBuffer(
            group_id=msg.shm_group_id,
            num_instances=msg.shm_num_instances,
            max_blocks=msg.shm_max_blocks,
            block_stride_bytes=self._block_stride_bytes,
            my_instance_id=msg.shm_instance_id,
            shm_name=msg.shm_name,
            num_layers=msg.shm_num_layers or len(msg.kv_cache_handles),
        )

        self._backend = PCIePullBackend(local_device=self._device, shm_buffer=self._shm)

        self._load_done_events = self._open_events(msg.load_done_event_handles)
        self._offload_done_events = self._open_events(msg.offload_done_event_handles)

        # Start the offload reply thread
        self._offload_reply_thread = threading.Thread(
            target=self._offload_reply_loop, daemon=True
        )
        self._offload_reply_thread.start()

        sys.stderr.write(
            f"[pcie_worker] register_local: {len(self._local_kv_ptrs)} layers, "
            f"block_stride={self._block_stride_bytes}, "
            f"load_events={len(self._load_done_events)} "
            f"offload_events={len(self._offload_done_events)}\n"
        )
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _handle_register_peer(self, msg: MsgPcieRegisterPeer) -> MsgReply:
        sys.stderr.write(f"[pcie_worker] register_peer: {msg.peer_id}\n")
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _handle_offload(self, msg: MsgPcieOffload) -> None:
        """D2H: issue + record event; enqueue and reply after the dedicated
        thread syncs."""
        if msg.layer_id == 0:
            self._offload_block_ids = msg.block_ids
        shm_block_ids = self._offload_block_ids

        # The message carries full-block allocator ids: shm slot = id; GPU pool
        # block number = this layer's slice base + id
        slice_idx = msg.layer_id // 2
        gpu_block_ids = [
            self._pool_prefix_blocks + slice_idx * self._pool_full_blocks + b
            for b in shm_block_ids
        ]

        src_kv = self._local_kv_ptrs[msg.layer_id % len(self._local_kv_ptrs)]
        ev = self._offload_done_events[msg.layer_id]
        self._backend.issue_offload(
            src_kv,
            gpu_block_ids,
            self._block_stride_bytes,
            ev,
            msg.layer_id,
            shm_block_ids=shm_block_ids,
        )
        self._offload_pending.put((msg.seq_id, msg.layer_id))

    def _handle_pull(self, msg: MsgPciePull) -> MsgReply:
        """H2D: issue + record event and reply immediately.
        After the worker receives the reply, it makes the attention stream wait
        on that event."""
        if msg.layer_id == 0:
            self._peer_block_ids[msg.peer_id] = (
                msg.src_block_ids,
                msg.dst_block_ids,
            )
            src_block_ids = msg.src_block_ids
            dst_block_ids = msg.dst_block_ids
        else:
            src_block_ids, dst_block_ids = self._peer_block_ids[msg.peer_id]

        dst_kv = self._local_kv_ptrs[msg.layer_id % len(self._local_kv_ptrs)]
        ev = self._load_done_events[msg.layer_id]
        self._backend.issue_load(
            msg.peer_id,
            src_block_ids,
            dst_kv,
            dst_block_ids,
            self._block_stride_bytes,
            ev,
            msg.layer_id,
        )
        return MsgReply(seq_id=msg.seq_id, ok=True)

    @staticmethod
    def _rebuild_ipc_tensor(handle_b64: str) -> torch.Tensor:
        func, args = pickle.loads(base64.b64decode(handle_b64))
        return func(*args)

    def _handle_register_state(self, msg: MsgPcieRegisterState) -> MsgReply:
        """State channel registration: state tensors + staging + arrival events
        + separate shm segment."""
        self._state_conv_bytes = msg.conv_bytes
        self._state_ssm_bytes = msg.ssm_bytes
        self._state_page_bytes = msg.state_page_bytes
        self._state_kv_tensors = [
            self._rebuild_ipc_tensor(h) for h in msg.state_tensor_handles
        ]
        self._state_staging = [self._rebuild_ipc_tensor(h) for h in msg.staging_handles]
        self._state_arrived_events = {
            "window": self._open_events(msg.window_arrived_handles),
            "state": self._open_events(msg.state_arrived_handles),
        }
        num_state_layers = len(self._state_staging)
        self._state_shm = SharedKVBuffer(
            group_id="",
            num_instances=msg.state_num_instances,
            max_blocks=msg.state_num_instances * num_state_layers,
            block_stride_bytes=msg.state_page_bytes,
            my_instance_id=msg.state_instance_id,
            shm_name=msg.state_shm_name,
            num_layers=num_state_layers,
        )
        sys.stderr.write(
            f"[pcie_worker] register_state: {num_state_layers} layers, "
            f"page={msg.state_page_bytes}B\n"
        )
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _state_phase_range(self, phase: str) -> tuple[int, int]:
        """Byte ranges within a mamba page: the conv range first, the ssm range
        after."""
        if phase == "window":
            return 0, self._state_conv_bytes
        return self._state_conv_bytes, self._state_ssm_bytes

    def _handle_state_push(self, msg: MsgPcieStatePush) -> MsgReply:
        """D2H: the given range of this layer's state block -> this instance's
        shm state slot."""
        offset, size = self._state_phase_range(msg.phase)
        src = self._state_kv_tensors[msg.state_ordinal]
        src_ptr = src.data_ptr() + msg.src_block_id * self._state_page_bytes + offset
        dst_ptr = self._state_shm.my_block_ptr(msg.state_ordinal, 0) + offset
        stream = self._backend.offload_stream
        self._backend._d2h(dst_ptr, src_ptr, size, stream)
        stream.synchronize()
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def _handle_state_pull(self, msg: MsgPcieStatePull) -> MsgReply:
        """H2D: upstream shm state slot -> this layer's staging; record the
        arrival event."""
        offset, size = self._state_phase_range(msg.phase)
        src_ptr = (
            self._state_shm.get_block_ptr(msg.peer_id, msg.state_ordinal, 0) + offset
        )
        dst_ptr = self._state_staging[msg.state_ordinal].data_ptr() + offset
        stream = self._backend.load_stream
        self._backend._h2d(dst_ptr, src_ptr, size, stream)
        stream.synchronize()
        self._state_arrived_events[msg.phase][msg.state_ordinal].record(stream)
        return MsgReply(seq_id=msg.seq_id, ok=True)

    def run(self) -> None:
        """Main loop: PULL recv -> issue + immediate/deferred reply."""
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
            elif op == Op.PCIE_OFFLOAD:
                self._handle_offload(msg)
            elif op == Op.PCIE_PULL:
                self._send_reply(self._handle_pull(msg))
            elif op == Op.PCIE_REGISTER_STATE:
                try:
                    self._send_reply(self._handle_register_state(msg))
                except Exception as e:
                    self._send_reply(
                        MsgReply(seq_id=msg.seq_id, ok=False, data={"err": str(e)})
                    )
            elif op == Op.PCIE_STATE_PUSH:
                self._send_reply(self._handle_state_push(msg))
            elif op == Op.PCIE_STATE_PULL:
                self._send_reply(self._handle_state_pull(msg))
            elif op == Op.PCIE_SHUTDOWN:
                self._send_reply(MsgReply(seq_id=msg.seq_id, ok=True))
                break
            else:
                self._send_reply(
                    MsgReply(
                        seq_id=msg.seq_id, ok=False, data={"err": f"unknown op: {op}"}
                    )
                )

        self._running = False
        # Wake the offload reply thread to exit
        self._offload_pending.put(None)
        if self._offload_reply_thread is not None:
            self._offload_reply_thread.join(timeout=2.0)

        self._pull.close(linger=0)
        self._push.close(linger=0)
        self._ctx.term()
        sys.stderr.write("[pcie_worker] shutdown complete\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="PCIe Worker Process")
    p.add_argument("--ipc-addr", required=True)
    p.add_argument("--reply-ipc-addr", required=True)
    p.add_argument("--gpu-id", type=int, required=True)
    args = p.parse_args()

    worker = PCIeWorkerProcess(
        ipc_addr=args.ipc_addr,
        reply_ipc_addr=args.reply_ipc_addr,
        gpu_id=args.gpu_id,
    )
    worker.run()
