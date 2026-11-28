"""Message protocol layer — Op enum + msgspec.Struct messages + msgpack
binary codec.

Wire format: 1-byte Op prefix + msgpack payload (fields equal to their default
are omitted from the wire). Op code values and existing message fields must not
be changed, only appended; all message fields must have defaults.
"""

from enum import IntEnum
from typing import Any

import msgspec

from vllm.pipesp.spec import SPChunkSpec


class Op(IntEnum):
    """All message opcodes. Values are the wire protocol: never change, only append."""

    # Worker → Daemon
    PING = 1
    REGISTER_KV_CACHE = 2
    REGISTER_COMPUTE_EVENTS = 3
    SUBMIT_CHUNK = 4
    REQUEST_START = 5
    LAYER_READY = 6
    PEER_INFO = 7
    ATTN_DONE = 8

    # Peer → Daemon
    PEER_ANNOUNCE = 10
    NOTIFY = 12
    RELEASE_SPEC = 13
    PEER_KV_HANDLES = 14

    # Daemon → copy worker
    PCIE_REGISTER_LOCAL = 20
    PCIE_REGISTER_PEER = 21
    PCIE_PULL = 22
    PCIE_SHUTDOWN = 23
    PCIE_OFFLOAD = 25
    PCIE_STATE_PUSH = 26
    PCIE_STATE_PULL = 27
    PCIE_REGISTER_STATE = 28
    REGISTER_PEER_POOL = 29

    # Macro instance ↔ worker main process
    MACRO_REGISTER = 30
    MACRO_PEER_LIST = 31
    MACRO_PEER_JOINED = 32

    # Macro ↔ instance entrypoint
    INSTANCE_GENERATE = 40
    INSTANCE_TOKEN = 41
    INSTANCE_FINISH = 42
    INSTANCE_ERROR = 43

    # Reply (Daemon → Worker / PCIe Worker → Daemon)
    REPLY = 50

    # api_server ↔ scheduler bridge
    MODELS_QUERY = 60
    MODELS_REPLY = 61
    CLIENT_REQ = 62

    # Instance engine → Macro (step telemetry)
    STEP_SCHEDULED = 70
    STEP_DONE = 71

    # State channel (hybrid linear-layer chain correction):
    # engine → daemon readiness signal
    STATE_WINDOW_READY = 80
    STATE_READY = 81
    # daemon → daemon single-hop relay
    STATE_CHAIN = 82
    # State channel registration (worker → daemon → PCIe worker)
    REGISTER_STATE_CHANNEL = 83
    # State arrival wait (engine → daemon, host-side gate: reply after arrival)
    STATE_ARRIVED_WAIT = 84


# ---- Worker → Daemon ----


class MsgPing(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PING
    seq_id: int = 0


class MsgRegisterKvCache(msgspec.Struct, omit_defaults=True):
    op: Op = Op.REGISTER_KV_CACHE
    seq_id: int = 0
    kv_cache_handles: dict[str, Any] = {}
    block_stride_bytes: int = 0
    num_layers: int = 0
    gpu_id: int = 0
    # Per-layer H2D / D2H completion event IPC handle (hex)
    load_done_event_handles: list[str] = []
    offload_done_event_handles: list[str] = []
    first_global_layer: int = 0
    # Dual-pool layout params (>0 whenever pipesp is enabled)
    pool_prefix_blocks: int = 0
    pool_full_blocks: int = 0
    # global layer ids of registered layers (ascending); non-contiguous under
    # hybrid, so daemon builds the ordinal mapping from them
    attn_layer_ids: list[int] = []


class MsgRegisterComputeEvents(msgspec.Struct, omit_defaults=True):
    op: Op = Op.REGISTER_COMPUTE_EVENTS
    seq_id: int = 0
    handles: list[str] = []
    # Attention completion events (recorded at hook exit; used by slot-release gate)
    attn_done_handles: list[str] = []


class MsgSubmitChunk(msgspec.Struct, omit_defaults=True):
    op: Op = Op.SUBMIT_CHUNK
    seq_id: int = 0
    req_idx: int = 0
    spec: SPChunkSpec = msgspec.field(default_factory=SPChunkSpec)


class MsgRequestStart(msgspec.Struct, omit_defaults=True):
    op: Op = Op.REQUEST_START
    seq_id: int = 0
    req_idx: int = 0
    # full block allocator ids of this rank's chunk (= shm slot number);
    # empty list on the macro channel (only carried on the worker channel)
    src_block_ids: list[int] = []
    prefix_tokens: int = 0
    # Running-state block id per mamba group for this request (state-channel
    # relay read source)
    state_block_ids: list[int] = []


class MsgLayerReady(msgspec.Struct, omit_defaults=True):
    op: Op = Op.LAYER_READY
    seq_id: int = 0
    req_idx: int = 0
    # global layer id (global == local when PP=1)
    layer_id: int = 0


class MsgPeerInfo(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PEER_INFO
    instance_id: int = 0
    gpu_id: int = 0
    daemon_address: str = ""
    pp_rank: int = 0


# ---- Peer → Daemon ----


class MsgPeerAnnounce(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PEER_ANNOUNCE
    instance_id: int = 0
    gpu_id: int = 0
    daemon_address: str = ""
    pp_rank: int = 0


class MsgPeerKvHandles(msgspec.Struct, omit_defaults=True):
    """worker → daemon: peer even/odd pool handles forwarded by the macro instance.

    Delivered together with the peer topology in the macro registration reply;
    after the worker forwards them to the local daemon, the daemon opens these
    handles in the destination-device context.
    """

    op: Op = Op.PEER_KV_HANDLES
    instance_id: int = 0
    gpu_id: int = 0
    # even/odd pool "0"/"1" → 64-byte cudaIpcMemHandle_t hex
    pool_handles: dict[str, str] = {}
    # even/odd pool "0"/"1" → byte offset of the tensor from the exported storage base
    pool_handle_offsets: dict[str, int] = {}


class MsgNotify(msgspec.Struct, omit_defaults=True):
    """Upstream daemon's fan-out notification: a layer's KV is D2H'd into the
    source partition and can be pulled."""

    op: Op = Op.NOTIFY
    req_idx: int = 0
    # global layer id (global == local when PP=1)
    layer_id: int = 0
    src_cp_rank: int = 0
    # Carried on layer 0 (local) so downstream registers the source the first time:
    # src_instance_id + the source chunk's full block ids (= shm slot numbers)
    src_instance_id: int = 0
    src_block_ids: list[int] = []


class MsgReleaseSpec(msgspec.Struct, omit_defaults=True):
    """Downstream notifies upstream that this rank has pulled the whole request
    (shm slots are no longer read). Upstream counts by sender; receiving all
    downstreams satisfies one of the drain conditions.
    """

    op: Op = Op.RELEASE_SPEC
    req_idx: int = 0
    src_instance_id: int = 0


# ---- Macro instance ↔ worker main process ----


class MsgMacroRegister(msgspec.Struct, omit_defaults=True):
    op: Op = Op.MACRO_REGISTER
    instance_id: int = 0
    gpu_id: int = 0
    daemon_address: str = ""
    entrypoint_address: str = ""
    # PP dimension: defaults suffice when PP=1
    pp_rank: int = 0
    pp_size: int = 1
    # TP dimension: defaults suffice when TP=1
    tp_rank: int = 0
    tp_size: int = 1
    # daemon hostname (for cross-node PP); falls back to 127.0.0.1 on one node
    daemon_host: str = "127.0.0.1"
    # Attention-pool block size after hybrid HMA alignment (unit for splitting/
    # block counts); 0 = use the CLI block_size
    attn_block_size: int = 0
    # This instance's even/odd KV pool handles (nvlink; macro forwards to peers)
    pool_handles: dict[str, str] = {}
    pool_handle_offsets: dict[str, int] = {}


class PeerEntry(msgspec.Struct, omit_defaults=True):
    """An instance record in the macro registry (keyed by
    (instance_id, pp_rank, tp_rank))."""

    instance_id: int = 0
    pp_rank: int = 0
    tp_rank: int = 0
    gpu_id: int = 0
    daemon_address: str = ""
    daemon_host: str = ""
    # entrypoint is 1/instance, carried only on the peer with pp_rank=0 and
    # tp_rank=0
    entrypoint_address: str = ""
    # peer even/odd KV pool handles (nvlink)
    pool_handles: dict[str, str] = {}
    pool_handle_offsets: dict[str, int] = {}


class MsgMacroPeerList(msgspec.Struct, omit_defaults=True):
    """Registration reply: peers currently registered in the same (pp, tp) group."""

    op: Op = Op.MACRO_PEER_LIST
    peers: list[PeerEntry] = []


class MsgMacroPeerJoined(msgspec.Struct, omit_defaults=True):
    """Broadcast that a new peer registered in the same (pp, tp) group."""

    op: Op = Op.MACRO_PEER_JOINED
    peer: PeerEntry = msgspec.field(default_factory=PeerEntry)


# ---- Macro ↔ instance entrypoint ----


class MsgInstanceGenerate(msgspec.Struct, omit_defaults=True):
    op: Op = Op.INSTANCE_GENERATE
    request_id: str = ""
    prompt_token_ids: list[int] = []
    max_tokens: int = 1
    temperature: float = 0.0
    # Only the tail rank returns token/finish/error
    is_tail: bool = False
    kv_transfer_params: dict[str, Any] = {}


class MsgInstanceToken(msgspec.Struct, omit_defaults=True):
    op: Op = Op.INSTANCE_TOKEN
    request_id: str = ""
    token_ids: list[int] = []
    # top-k logprobs at the first token position (token_id -> logprob), for
    # correctness comparison
    logprobs: dict[int, float] = {}


class MsgInstanceFinish(msgspec.Struct, omit_defaults=True):
    op: Op = Op.INSTANCE_FINISH
    request_id: str = ""
    finish_reason: str = "stop"


class MsgInstanceError(msgspec.Struct, omit_defaults=True):
    op: Op = Op.INSTANCE_ERROR
    request_id: str = ""
    message: str = ""


# ---- api_server ↔ scheduler bridge ----


class MsgModelsQuery(msgspec.Struct, omit_defaults=True):
    op: Op = Op.MODELS_QUERY


class MsgModelsReply(msgspec.Struct, omit_defaults=True):
    op: Op = Op.MODELS_REPLY
    ready: bool = False
    model: str = ""


class MsgClientReq(msgspec.Struct, omit_defaults=True):
    op: Op = Op.CLIENT_REQ
    req_idx: int = 0
    prompt_token_ids: list[int] = []
    max_tokens: int = 1
    temperature: float = 0.0
    # For debugging/search: explicit split points (monotonic, pool-block aligned,
    # last point = total length); empty = profile-based equal-time splitting
    split_ends: list[int] = []


# ---- Instance engine → Macro (step telemetry) ----


class MsgStepScheduled(msgspec.Struct, omit_defaults=True):
    op: Op = Op.STEP_SCHEDULED
    instance_id: int = 0
    step_id: int = 0
    req_ids: list[str] = []
    total_num_scheduled_tokens: int = 0
    timestamp_ns: int = 0


class MsgStepDone(msgspec.Struct, omit_defaults=True):
    op: Op = Op.STEP_DONE
    instance_id: int = 0
    step_id: int = 0
    req_ids: list[str] = []
    total_num_scheduled_tokens: int = 0
    elapsed_ms: float = 0.0
    timestamp_ns: int = 0


# ---- State channel (hybrid linear-layer chain correction) ----


class MsgStateWindowReady(msgspec.Struct, omit_defaults=True):
    """engine → daemon: this layer's conv has finished writing the window
    (conv_state block is readable)."""

    op: Op = Op.STATE_WINDOW_READY
    seq_id: int = 0
    req_idx: int = 0
    # global layer id
    layer_id: int = 0


class MsgStateReady(msgspec.Struct, omit_defaults=True):
    """engine → daemon: this layer's corrected state has been written back to the
    ssm block (readable and relayed to the next hop)."""

    op: Op = Op.STATE_READY
    seq_id: int = 0
    req_idx: int = 0
    # global layer id
    layer_id: int = 0


class MsgStateArrivedWait(msgspec.Struct, omit_defaults=True):
    """engine → daemon: wait until a layer's state segment reaches local staging
    (host-side gate).

    A CUDA event's wait_event only captures the most recent record at call time
    and cannot express "wait for the next arrival"; the daemon registers the
    arrival after the PCIe pull reply and replies to this message, and the engine
    then calls wait_event to order it at stream level.
    """

    op: Op = Op.STATE_ARRIVED_WAIT
    seq_id: int = 0
    req_idx: int = 0
    # global layer id
    layer_id: int = 0
    # "window" or "state"
    phase: str = ""


class MsgStateChain(msgspec.Struct, omit_defaults=True):
    """daemon → daemon single-hop relay: a layer's state segment has entered the
    shm state slot."""

    op: Op = Op.STATE_CHAIN
    req_idx: int = 0
    # global layer id
    layer_id: int = 0
    src_instance_id: int = 0
    # "window" (conv window slice) or "state" (ssm corrected-state slice)
    phase: str = ""


class MsgRegisterStateChannel(msgspec.Struct, omit_defaults=True):
    """worker → daemon: state-channel registration (staging buffers, events,
    layer ordinals)."""

    op: Op = Op.REGISTER_STATE_CHANNEL
    seq_id: int = 0
    # global layer ids of linear layers (ascending); ordinal = state slot/event
    # array index
    state_layer_ids: list[int] = []
    # state ordinal → group ordinal within state_block_ids (per mamba group)
    state_layer_groups: list[int] = []
    # IPC handle of each linear layer's state tensor
    # (relay read source: conv window + ssm corrected state)
    state_tensor_handles: list[str] = []
    # IPC handle (hex) of each layer's staging buffer, holding inbound conv+ssm
    staging_handles: list[str] = []
    # Per-layer event IPC handles (hex): window_ready / state_ready (recorded by
    # engine) and window_arrived / state_arrived (recorded by PCIe)
    window_ready_handles: list[str] = []
    state_ready_handles: list[str] = []
    window_arrived_handles: list[str] = []
    state_arrived_handles: list[str] = []
    # mamba in-page layout: conv bytes, ssm bytes (conv first, then ssm)
    conv_bytes: int = 0
    ssm_bytes: int = 0
    state_page_bytes: int = 0


# ---- Daemon → PCIe Worker ----


class MsgPcieRegisterLocal(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PCIE_REGISTER_LOCAL
    seq_id: int = 0
    kv_cache_handles: dict[str, Any] = {}
    model_meta: dict[str, Any] = {}
    # SharedKVBuffer params
    shm_group_id: str = ""
    shm_num_instances: int = 0
    shm_max_blocks: int = 0
    shm_instance_id: int = 0
    # Layer dimension of the slot band (separate slots per layer)
    shm_num_layers: int = 0
    # Externally pre-created shm segment name; when empty the PCIe worker creates
    # one from group_id
    shm_name: str = ""
    # Dual-pool layout params (>0 whenever pipesp is enabled)
    pool_prefix_blocks: int = 0
    pool_full_blocks: int = 0
    # Per-layer H2D / D2H completion event IPC handle (hex)
    load_done_event_handles: list[str] = []
    offload_done_event_handles: list[str] = []


class MsgPcieRegisterPeer(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PCIE_REGISTER_PEER
    seq_id: int = 0
    peer_id: int = 0


class MsgRegisterPeerPool(msgspec.Struct, omit_defaults=True):
    """daemon → copy worker: open the peer's even/odd KV pools' raw IPC handles
    on the local device.

    Sent after receiving the peer's MsgPeerKvHandles; the worker calls
    cudaIpcOpenMemHandle in the local-device context, and on success the daemon
    marks the peer pool ready.
    """

    op: Op = Op.REGISTER_PEER_POOL
    seq_id: int = 0
    peer_id: int = 0
    gpu_id: int = 0
    pool_handles: dict[str, str] = {}
    pool_handle_offsets: dict[str, int] = {}


class MsgAttnDone(msgspec.Struct, omit_defaults=True):
    op: Op = Op.ATTN_DONE
    seq_id: int = 0
    req_idx: int = 0
    layer_id: int = 0


class MsgPciePull(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PCIE_PULL
    seq_id: int = 0
    peer_id: int = 0
    # global layer id (global == local when PP=1)
    layer_id: int = 0
    src_block_ids: list[int] = []
    dst_block_ids: list[int] = []


class MsgPcieShutdown(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PCIE_SHUTDOWN
    seq_id: int = 0


class MsgPcieOffload(msgspec.Struct, omit_defaults=True):
    op: Op = Op.PCIE_OFFLOAD
    seq_id: int = 0
    layer_id: int = 0
    # full block allocator ids (= shm slot numbers; GPU block = layer slice base
    # + id)
    block_ids: list[int] = []


class MsgPcieStatePush(msgspec.Struct, omit_defaults=True):
    """daemon → PCIe: D2H this layer's state slice (state block → shm state slot)."""

    op: Op = Op.PCIE_STATE_PUSH
    seq_id: int = 0
    state_ordinal: int = 0
    # Running-state block id for this request in the layer's mamba group
    src_block_id: int = 0
    # "window" (conv section) or "state" (ssm section)
    phase: str = ""


class MsgPcieStatePull(msgspec.Struct, omit_defaults=True):
    """daemon → PCIe: H2D upstream shm state slot → this layer's staging buffer."""

    op: Op = Op.PCIE_STATE_PULL
    seq_id: int = 0
    state_ordinal: int = 0
    # Upstream instance id (shm partition)
    peer_id: int = 0
    phase: str = ""


class MsgPcieRegisterState(msgspec.Struct, omit_defaults=True):
    """daemon → PCIe worker: state-channel registration (relay read source /
    write destination / events)."""

    op: Op = Op.PCIE_REGISTER_STATE
    seq_id: int = 0
    # IPC handle of each linear layer's state tensor
    # (read source: conv window + ssm corrected state)
    state_tensor_handles: list[str] = []
    # IPC handle of each layer's staging buffer (H2D destination, read by engine)
    staging_handles: list[str] = []
    # Per-layer arrival event IPC handles (recorded by PCIe, awaited by engine)
    window_arrived_handles: list[str] = []
    state_arrived_handles: list[str] = []
    # mamba in-page layout: conv bytes, ssm bytes (conv first, then ssm)
    conv_bytes: int = 0
    ssm_bytes: int = 0
    state_page_bytes: int = 0
    # State shm segment: a small segment separate from the KV slot band
    state_shm_name: str = ""
    state_num_instances: int = 0
    state_instance_id: int = 0


# ---- Reply ----


class MsgReply(msgspec.Struct, omit_defaults=True):
    op: Op = Op.REPLY
    seq_id: int = 0
    ok: bool = True
    data: dict[str, Any] = {}


# ---- Serialization ----

_MSG_TYPES = (
    MsgPing,
    MsgReply,
    MsgRegisterKvCache,
    MsgRegisterComputeEvents,
    MsgSubmitChunk,
    MsgRequestStart,
    MsgLayerReady,
    MsgAttnDone,
    MsgPeerInfo,
    MsgPeerAnnounce,
    MsgPeerKvHandles,
    MsgNotify,
    MsgReleaseSpec,
    MsgPcieRegisterLocal,
    MsgPcieRegisterPeer,
    MsgRegisterPeerPool,
    MsgPciePull,
    MsgPcieShutdown,
    MsgPcieOffload,
    MsgMacroRegister,
    MsgMacroPeerList,
    MsgMacroPeerJoined,
    MsgModelsQuery,
    MsgModelsReply,
    MsgClientReq,
    MsgInstanceGenerate,
    MsgInstanceToken,
    MsgInstanceFinish,
    MsgInstanceError,
    MsgStepScheduled,
    MsgStepDone,
    MsgStateWindowReady,
    MsgStateReady,
    MsgStateArrivedWait,
    MsgStateChain,
    MsgRegisterStateChannel,
    MsgPcieStatePush,
    MsgPcieStatePull,
    MsgPcieRegisterState,
)
_decoders = {int(cls().op): msgspec.msgpack.Decoder(cls) for cls in _MSG_TYPES}
_encoder = msgspec.msgpack.Encoder()


def serialize(msg: Any) -> bytes:
    """1-byte Op prefix + msgpack payload."""
    return bytes((msg.op,)) + _encoder.encode(msg)


def deserialize(data: bytes) -> Any:
    """Dispatch to the matching decoder by the leading Op."""
    if not data:
        raise ValueError("empty message")
    dec = _decoders.get(data[0])
    if dec is None:
        raise ValueError(f"unknown op: {data[0]}")
    return dec.decode(memoryview(data)[1:])
