"""Metadata dataclasses and helpers for the PipeSP connector."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)

_LAYER_ID_RE = re.compile(r"\.layers\.(\d+)\.")


def _layer_name_to_id(layer_name: str) -> int:
    m = _LAYER_ID_RE.search(layer_name)
    if m:
        return int(m.group(1))
    return -1


def _get_cuda_ipc_meta(tensor: torch.Tensor) -> str:
    """Serialize tensor IPC metadata via PyTorch reduce_tensor (base64)."""
    import base64
    import pickle

    from torch.multiprocessing.reductions import reduce_tensor

    meta = reduce_tensor(tensor)
    return base64.b64encode(pickle.dumps(meta)).decode("ascii")


_CUDA_IPC_HANDLE_BYTES = 64


def _unwrap_cuda_ipc_handle(raw: bytes) -> bytes:
    """Return the plain 64-byte CUDA handle from a torch shareable handle.

    PyTorch >= 2.5 prefixes ``_share_cuda_()``'s handle with a 2-byte
    ``version, type`` header. Type ``"c"`` marks a plain ``cudaMalloc``
    block whose payload is the 64-byte ``cudaIpcMemHandle_t``; type ``"e"``
    is an expandable segment, which has no such payload.
    """
    if len(raw) == _CUDA_IPC_HANDLE_BYTES:
        return raw
    if len(raw) == _CUDA_IPC_HANDLE_BYTES + 2 and raw[1] == ord("c"):
        return raw[2:]
    kind = chr(raw[1]) if len(raw) > 1 else "?"
    raise ValueError(f"unsupported CUDA IPC handle: len={len(raw)} type={kind!r}")


def _get_raw_cuda_ipc_handle(tensor: torch.Tensor) -> tuple[str, int]:
    """Return the raw cudaIpcMemHandle_t hex and storage offset of a tensor.

    The handle is opened by the receiving process under its own device context;
    the storage offset converts the opened allocation base to the tensor base.
    """
    shared = tensor.untyped_storage()._share_cuda_()
    handle = shared[1]
    offset = int(shared[3])
    raw = handle if isinstance(handle, bytes) else bytes(handle)
    return _unwrap_cuda_ipc_handle(raw).hex(), offset


def _export_cuda_event_ipc_handle(event: torch.cuda.Event) -> bytes:
    """Export a torch.cuda.Event's IPC handle (64 bytes)."""
    from vllm.pipesp.cuda_ipc_utils import export_event_ipc_handle

    return export_event_ipc_handle(event)


def _open_ipc_event_handles(
    handles: list[str], device: int
) -> list[torch.cuda.Event | None]:
    """Open a list of hex-encoded IPC event handles using PyTorch native API."""
    from vllm.pipesp.cuda_ipc_utils import open_event_from_ipc_handle

    events: list[torch.cuda.Event | None] = []
    for hex_handle in handles:
        event = open_event_from_ipc_handle(device, bytes.fromhex(hex_handle))
        events.append(event)
    return events


@dataclass
class PipeSPConnectorMetadata(KVConnectorMetadata):
    """Per-step metadata. Scheduler builds it, worker consumes it."""

    active_req_indices: list[int] = field(default_factory=list)
    prefix_tokens: dict[int, int] = field(default_factory=dict)
    # Full-block allocator ids of this rank's chunk: intra-slice offsets for
    # block-table translation and post-offload shm slot ids (1:1 mapping)
    src_block_ids: dict[int, list[int]] = field(default_factory=dict)
    # Running-state block ids of this request in each mamba group (state channel
    # relay read source; list order = mamba group order in kv_cache_config)
    state_block_ids: dict[int, list[int]] = field(default_factory=dict)
    # req_idx -> engine request_id (for deferred-reclaim get_finished reporting)
    req_ids: dict[int, str] = field(default_factory=dict)
