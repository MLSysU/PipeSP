"""cuda_ipc_utils — CUDA IPC event helpers using PyTorch native API.

Uses torch.cuda.Event's ipc_handle() / from_ipc_handle() for cross-process
event synchronization. No ctypes needed for events.
"""

from __future__ import annotations

import torch


def export_event_ipc_handle(event: torch.cuda.Event) -> bytes:
    """Export a torch.cuda.Event's IPC handle (64 bytes).

    The event must be created with interprocess=True and must have been
    recorded at least once before calling this.
    """
    return event.ipc_handle()


def open_event_from_ipc_handle(device: int, handle_bytes: bytes) -> torch.cuda.Event:
    """Open an IPC event handle, returning a torch.cuda.Event.

    Args:
        device: CUDA device id for the event.
        handle_bytes: 64-byte IPC event handle.

    Returns:
        A torch.cuda.Event that can be waited on or recorded.
    """
    return torch.cuda.Event.from_ipc_handle(device, handle_bytes)
