"""Dual-pool KV layout: two shared pool tensors (even/odd); each pool holds a
shared prefix region plus per-layer full slices.

Layout (pool_p, p = layer % 2):
    [ shared prefix region S blocks | layer j0 full slice F blocks |
      layer j1 full slice F blocks | ... ]
    the num_layers/2 layers of the same parity each occupy one slice

Addressing goes through a per-layer block-table translation (the connector
worker does it for all layers at once in start_load_kv -- this must happen
before any layer's KV write):
    block-table position i < P              -> physical block i (shared prefix
                                               region, written by pull)
    chunk's full block id b, layer L        -> S + (L//2)*F + b (that layer's
                                               full slice)

The block manager allocates only full blocks (num_blocks = F); the prefix
region is not part of the allocator id space. Full block id b is also the shm
slot number of that block after offload (1:1 correspondence).

Sizing is memory-driven: first subtract both pools' prefix regions (each
max_model_len/block_size blocks) from available memory, then split the
remaining capacity evenly across all layer slices (the same idea as upstream
sizing blocks by available memory).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
)

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def layer_index(layer_name: str) -> int:
    """Numeric layer index in a layer name (model.layers.N.self_attn.attn -> N)."""
    m = _LAYER_RE.search(layer_name)
    if m is None:
        raise ValueError(f"cannot parse layer id from {layer_name}")
    return int(m.group(1))


def layer_ordinals(layer_names: Iterable[str]) -> dict[int, int]:
    """Map registered layers' global layer id -> ordinal (sorted by layer id;
    under hybrid, registered layer ids are non-contiguous, and the ordinal is the
    basis for event-array indices and dual-pool slice indices)."""
    ids = sorted(layer_index(name) for name in layer_names)
    return {global_id: pos for pos, global_id in enumerate(ids)}


def attention_group(kv_cache_config: KVCacheConfig) -> tuple[int, KVCacheGroupSpec]:
    """Full-attention group (pipesp builds pools and transfers only for it).

    For hybrid models, the mamba group state flows along the chain-correction
    path and does not go through the connector.
    """
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if isinstance(group.kv_cache_spec, AttentionSpec):
            return group_id, group
    raise ValueError("pipesp: no full-attention KV group found")


class DualPoolLayout:
    """Sizing and addressing parameters of the dual pool."""

    def __init__(
        self,
        num_layers: int,
        prefix_blocks: int,
        full_blocks: int,
    ):
        if num_layers % 2 != 0:
            raise ValueError(f"num_layers must be even, got {num_layers}")
        self.num_layers = num_layers
        # Shared prefix region size (per even/odd pool)
        self.prefix_blocks = prefix_blocks
        # Full slice size per layer (num_layers/2 slices per even/odd pool)
        self.full_blocks = full_blocks

    @property
    def layers_per_pool(self) -> int:
        return self.num_layers // 2

    @property
    def arena_blocks(self) -> int:
        """Number of physical blocks in a single pool tensor."""
        return self.prefix_blocks + self.layers_per_pool * self.full_blocks

    @property
    def scheduler_blocks(self) -> int:
        """Pool block count from the scheduler's perspective = full_blocks: the
        block manager allocates only chunk (full) blocks; the prefix region is
        not part of the allocator id space."""
        return self.full_blocks

    def full_slot(self, layer_id: int, block_id: int) -> int:
        """Physical block number in the pool of full block block_id (allocator id)
        for layer layer_id."""
        return self.prefix_blocks + (layer_id // 2) * self.full_blocks + block_id


def compute_layout(
    max_model_len: int,
    block_size: int,
    num_layers: int,
    page_size_bytes: int,
    available_memory_bytes: int,
) -> DualPoolLayout:
    """Derive the layout from available memory.

    First subtract both pools' prefix regions (each max_model_len/block_size
    blocks), then split the remaining capacity evenly across num_layers slices
    to obtain full_blocks.
    """
    prefix_blocks = math.ceil(max_model_len / block_size)
    remaining = available_memory_bytes - 2 * prefix_blocks * page_size_bytes
    if remaining <= 0:
        raise ValueError(
            f"available memory {available_memory_bytes}B cannot cover prefix "
            f"regions ({2 * prefix_blocks * page_size_bytes}B)"
        )
    full_blocks = remaining // (page_size_bytes * num_layers)
    if full_blocks < 1:
        raise ValueError(
            f"available memory {available_memory_bytes}B leaves no room for "
            f"full slices after prefix regions"
        )
    return DualPoolLayout(num_layers, prefix_blocks, full_blocks)


def layout_from_config(
    kv_cache_config: KVCacheConfig,
    num_layers: int,
    page_size_bytes: int,
    attn_layer_names: set[str] | None = None,
) -> DualPoolLayout:
    """Recover the layout from KVCacheConfig (single worker-side entry point,
    does not depend on environment variables).

    num_blocks = full_blocks (the allocator sees only full blocks); the prefix
    region is the difference between the arena and the total slice width. Under
    hybrid, select the dual-pool arena tensors by attn_layer_names (the mamba
    group tensors do not participate).
    """
    tensors = kv_cache_config.kv_cache_tensors
    if attn_layer_names is not None:
        tensors = [
            t for t in tensors if any(n in attn_layer_names for n in t.shared_by)
        ]
    arena_blocks = tensors[0].size // page_size_bytes
    full_blocks = kv_cache_config.num_blocks
    prefix_blocks = arena_blocks - (num_layers // 2) * full_blocks
    return DualPoolLayout(num_layers, prefix_blocks, full_blocks)


def _build_hybrid_kv_cache_configs(
    max_model_len: int,
    vllm_config,
    kv_cache_specs: list[dict[str, KVCacheSpec]],
    available_memory: list[int],
) -> list[KVCacheConfig]:
    """KVCacheConfig for hybrid models: dual pool for the full-attention group,
    one tensor per layer for the mamba group.

    Both groups share a uniform page size and the same num_blocks block id space
    (single HMA BlockPool); the dual-pool prefix regions are subtracted from
    available memory first, and the remainder is split evenly by (mamba layers
    + full-attention layers). Grouping/page alignment reuses upstream
    get_kv_cache_groups; the prefix is counted in aligned attention block size.
    """
    from vllm.v1.core.kv_cache_utils import (
        _project_kv_cache_groups_to_worker,
        get_kv_cache_groups,
        get_uniform_page_size,
    )

    merged: dict[str, KVCacheSpec] = {}
    for one_worker_specs in kv_cache_specs:
        for name, spec in one_worker_specs.items():
            merged.setdefault(name, spec)
    global_groups = get_kv_cache_groups(vllm_config, merged)
    page_size = get_uniform_page_size(g.kv_cache_spec for g in global_groups)
    attn_spec = next(
        g.kv_cache_spec
        for g in global_groups
        if isinstance(g.kv_cache_spec, AttentionSpec)
    )
    prefix_blocks = math.ceil(max_model_len / attn_spec.block_size)

    per_worker = []
    for specs, avail in zip(kv_cache_specs, available_memory):
        groups = _project_kv_cache_groups_to_worker(global_groups, specs)
        attn_layers = sorted(
            (
                name
                for g in groups
                if isinstance(g.kv_cache_spec, AttentionSpec)
                for name in g.layer_names
            ),
            key=layer_index,
        )
        mamba_layers = [
            name
            for g in groups
            if isinstance(g.kv_cache_spec, MambaSpec)
            for name in g.layer_names
        ]
        num_blocks = (avail - 2 * prefix_blocks * page_size) // (
            page_size * (len(mamba_layers) + len(attn_layers))
        )
        per_worker.append((groups, attn_layers, mamba_layers, num_blocks))

    num_blocks = min(worker[3] for worker in per_worker)
    configs = []
    for groups, attn_layers, mamba_layers, _ in per_worker:
        # Alternating parity by layer ordinal position
        layout = DualPoolLayout(len(attn_layers), prefix_blocks, num_blocks)
        tensors = [
            KVCacheTensor(size=page_size * num_blocks, shared_by=[name])
            for name in mamba_layers
        ]
        arena_bytes = page_size * layout.arena_blocks
        tensors += [
            KVCacheTensor(size=arena_bytes, shared_by=attn_layers[0::2]),
            KVCacheTensor(size=arena_bytes, shared_by=attn_layers[1::2]),
        ]
        configs.append(
            KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=tensors,
                kv_cache_groups=groups,
            )
        )
    return configs


def make_dual_pool_kv_cache_configs(
    max_model_len: int,
    block_size: int,
):
    """Build a replacement implementation of get_kv_cache_configs (for injection)."""

    def _build(vllm_config, kv_cache_specs, available_memory):
        for specs in kv_cache_specs:
            if any(isinstance(spec, MambaSpec) for spec in specs.values()):
                return _build_hybrid_kv_cache_configs(
                    max_model_len,
                    vllm_config,
                    kv_cache_specs,
                    available_memory,
                )
        configs = []
        model_len = max_model_len
        if vllm_config is not None:
            model_len = vllm_config.model_config.max_model_len
        layouts = [
            compute_layout(
                model_len,
                block_size,
                # Under PP each worker has only its own stage's layers: derive
                # from the actual number of layers in specs
                len(specs),
                next(iter(specs.values())).page_size_bytes,
                avail,
            )
            for specs, avail in zip(kv_cache_specs, available_memory)
        ]
        full_blocks = min(layout.full_blocks for layout in layouts)
        for specs, layout in zip(kv_cache_specs, layouts):
            layer_names = sorted(specs.keys(), key=layer_index)
            spec = next(iter(specs.values()))
            page = spec.page_size_bytes
            layout.full_blocks = full_blocks
            first_layer = layer_index(layer_names[0])
            even = [
                ln for ln in layer_names if (layer_index(ln) - first_layer) % 2 == 0
            ]
            odd = [ln for ln in layer_names if (layer_index(ln) - first_layer) % 2 == 1]
            configs.append(
                KVCacheConfig(
                    num_blocks=layout.scheduler_blocks,
                    kv_cache_tensors=[
                        KVCacheTensor(size=page * layout.arena_blocks, shared_by=even),
                        KVCacheTensor(size=page * layout.arena_blocks, shared_by=odd),
                    ],
                    kv_cache_groups=[KVCacheGroupSpec(layer_names, spec)],
                )
            )
        return configs

    return _build


def patch_slot_allocation() -> None:
    """Exempt prefix blocks from block allocation for pipesp requests: for
    is_pipesp requests, zero num_external_computed_tokens in allocate_slots so
    the block manager allocates only chunk (full) blocks. The semantics of
    num_computed / positions / seq_len are unchanged; prefix block-table entries
    are filled in by the worker-side block-table translation as an identity
    mapping into the shared prefix region.
    """
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(KVCacheManager.allocate_slots, "_pipesp_patched", False):
        return
    original = KVCacheManager.allocate_slots

    def allocate_slots(self, request, num_new_tokens, **kwargs):
        params = request.kv_transfer_params or {}
        if params.get("is_pipesp"):
            kwargs["num_external_computed_tokens"] = 0
            # A complete local chunk is scheduled in one prefill step. The
            # stock full-sequence admission check would count the prefix again.
            kwargs["full_sequence_must_fit"] = False
        return original(self, request, num_new_tokens, **kwargs)

    allocate_slots._pipesp_patched = True
    KVCacheManager.allocate_slots = allocate_slots
