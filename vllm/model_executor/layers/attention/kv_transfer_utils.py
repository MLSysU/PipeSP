# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from collections.abc import Callable
from functools import wraps

import torch

from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.utils.torch_utils import _resolve_layer_name


def maybe_transfer_kv_layer(func: Callable) -> Callable:
    """Decorator that handles KV layer transfer prior and after execution of
    an attention layer, if enabled. Otherwise, the wrapper is a no-op.

    On entry: waits for the KV layer from the connector.
    On exit: saves the KV layer to the connector.
    """
    # Import at runtime to avoid circular dependency
    from vllm.model_executor.layers.attention.attention import get_attention_context

    # Inspect the signature ONCE when the decorator is applied.
    sig = inspect.signature(func)
    param_names = list(sig.parameters.keys())

    # Find the index of 'layer_name' parameter.
    try:
        layer_name_index = param_names.index("layer_name")
    except ValueError as e:
        raise TypeError(
            f"Function {func.__name__} must have a 'layer_name' parameter"
        ) from e

    @wraps(func)
    def wrapper(*args, **kwargs):
        if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
            return func(*args, **kwargs)

        layer_name = _resolve_layer_name(args[layer_name_index])

        # Extract attention context (metadata, layer, kv_cache, layer_slot_mapping)
        attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
        connector = get_kv_transfer_group()
        if attn_metadata is None or not connector.has_connector_metadata():
            return func(*args, **kwargs)

        # Wait for KV layer on entry
        connector.wait_for_layer_load(layer_name)

        # Execute the function
        result = func(*args, **kwargs)

        # Save KV cache layer on exit
        connector.save_kv_layer(layer_name, kv_cache, attn_metadata)

        return result

    return wrapper


def _active_connector():
    """Return the connector when SP traffic is active (built and metadata-bound)."""
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return None
    connector = get_kv_transfer_group()
    if not connector.has_connector_metadata():
        return None
    return connector


def maybe_prepare_cp_state(
    layer_name: str,
    conv_state: torch.Tensor,
    state_index: torch.Tensor,
) -> None:
    """Before conv in linear-attention layers: rank>0 injects relayed conv window."""
    connector = _active_connector()
    if connector is not None:
        connector.prepare_cp_state(layer_name, conv_state, state_index)


def maybe_mark_state_window(layer_name: str) -> None:
    """After conv in linear-attention layers: triggers window relay."""
    connector = _active_connector()
    if connector is not None:
        connector.mark_state_window(layer_name)


def maybe_load_cp_state(
    layer_name: str,
    ssm_state: torch.Tensor,
    state_index: torch.Tensor,
) -> None:
    """Before the kernel reads initial_state in linear-attention layers: rank>0
    writes the relayed prefix final state into ssm via native initial_state."""
    connector = _active_connector()
    if connector is not None:
        connector.load_cp_state(layer_name, ssm_state, state_index)


def maybe_mark_state_ready(layer_name: str) -> None:
    """After the kernel writes back in linear-attention layers: triggers state relay."""
    connector = _active_connector()
    if connector is not None:
        connector.mark_state_ready(layer_name)
