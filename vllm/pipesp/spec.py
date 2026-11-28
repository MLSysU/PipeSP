"""SPChunkSpec — SP split description sent by the macro scheduler to the daemon.

Carried as a nested payload of MsgSubmitChunk over the msgpack wire protocol
(see messages.py).
"""

from __future__ import annotations

import msgspec


class SPPeer(msgspec.Struct, omit_defaults=True):
    """A GPU in an SP group."""

    node_id: str = ""
    instance_id: int = 0
    gpu_id: int = 0
    sp_rank: int = 0
    token_range: tuple[int, int] = (0, 0)
    # In attention-pool blocks (hybrid page-aligned; equals engine block_size for dense)
    n_blocks: int = 0
    # PP dimension (default suffices when PP=1)
    pp_rank: int = 0
    pp_size: int = 1


class SPChunkSpec(msgspec.Struct, omit_defaults=True):
    """The part of the macro scheduler's SP split assigned to this GPU.

    Sent by the macro scheduler directly to the daemon of the corresponding
    worker (bypassing vLLM Requests).
    """

    request_id: str = ""
    chunk_id: int = 0
    total_chunks: int = 0  # SP world size
    token_range: tuple[int, int] = (0, 0)
    prefix_tokens: int = 0  # Total tokens in all chunks preceding this rank
    self_peer: SPPeer = msgspec.field(default_factory=SPPeer)
    upstream_peers: list[SPPeer] = msgspec.field(default_factory=list)
    downstream_peers: list[SPPeer] = msgspec.field(default_factory=list)
