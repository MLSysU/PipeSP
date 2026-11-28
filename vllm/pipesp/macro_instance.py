"""Macro scheduler: instance registry + request split dispatch.

sp_size is fixed to num_instances; a CLIENT_REQ is split by equal compute time
according to the TTFT profile as soon as it arrives (equal-length split when no
profile is available) and dispatched, with consistency guaranteed by the vLLM
scheduler's single-request/batch cap.

Started via `python -m vllm.pipesp.macro_instance`.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import signal
import sys
from dataclasses import dataclass, field

import zmq

from vllm.pipesp.messages import (
    MsgClientReq,
    MsgInstanceGenerate,
    MsgMacroPeerJoined,
    MsgMacroPeerList,
    MsgMacroRegister,
    MsgModelsReply,
    MsgRequestStart,
    MsgSubmitChunk,
    Op,
    PeerEntry,
    deserialize,
    serialize,
)
from vllm.pipesp.spec import SPChunkSpec, SPPeer

_DEBUG = os.environ.get("PIPESP_MACRO_DEBUG", "0") not in (
    "0",
    "",
    "false",
    "False",
)


def _log(msg: str, *, debug: bool = False) -> None:
    if debug and not _DEBUG:
        return
    sys.stderr.write(msg)


@dataclass
class MacroState:
    num_instances: int
    pp_size: int
    tp_size: int
    model_name: str
    block_size: int
    ctx: zmq.Context | None = None
    # The following four maps use a composite (instance_id, pp_rank, tp_rank) key
    registry: dict[tuple[int, int, int], PeerEntry] = field(default_factory=dict)
    identities: dict[tuple[int, int, int], bytes] = field(default_factory=dict)
    daemon_pushes: dict[tuple[int, int, int], zmq.Socket] = field(default_factory=dict)
    seq_counters: dict[tuple[int, int, int], int] = field(default_factory=dict)
    # There is one entrypoint per instance, so key only by instance_id
    instance_dealers: dict[int, zmq.Socket] = field(default_factory=dict)
    # TTFT profile (empty = equal-length split)
    profile_lens: list[int] = field(default_factory=list)
    profile_times: list[float] = field(default_factory=list)
    # Attention pool block size after hybrid HMA page alignment (reported by
    # the worker at registration); the granularity of splitting and block
    # counting, 0 = use CLI block_size
    attn_block_size: int = 0
    min_adaptive_len: int = 2048
    ready: bool = False
    running: bool = True


def equal_split(total_len: int, sp_size: int, block_size: int) -> list[int]:
    """Equal-length split: return each chunk's token end (block-aligned); the
    last chunk takes the remainder."""
    aligned = (total_len // block_size) * block_size
    ends = [
        ((aligned * (i + 1) // sp_size) // block_size) * block_size
        for i in range(sp_size)
    ]
    ends[-1] = total_len
    return ends


def load_profile(csv_path: str) -> tuple[list[int], list[float]]:
    """Read the TTFT profile CSV (prompt_len, avg_ttft_ms columns); return
    sorted by length ascending."""
    raw: dict[int, float] = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            raw[int(row["prompt_len"])] = float(row["avg_ttft_ms"])
    lens = sorted(raw.keys())
    return lens, [raw[ln] for ln in lens]


def adaptive_split(
    total_len: int,
    sp_size: int,
    lens: list[int],
    times: list[float],
    block_size: int,
    min_adaptive_len: int = 2048,
) -> list[int]:
    """Equal-time split: make each chunk's compute duration roughly equal using
    the TTFT profile.

    The cost of rank r is t(ends[r]) - t(starts[r]) (the full-duration
    difference includes prefix attention). After dividing the total duration
    equally, invert the cut points: interpolate lengths between profile entries
    by time ratio, then block-align (a larger prefix makes each token more
    expensive, so earlier chunks get more tokens and later chunks fewer); the
    last chunk takes the remainder. Falls back to an equal-length split when
    aligned < min_adaptive_len or shorter than the smallest profile entry;
    raises ValueError beyond profile coverage.
    """
    aligned = (total_len // block_size) * block_size
    if aligned < min_adaptive_len or aligned < lens[0]:
        # Below threshold or shorter than the smallest profile entry: equal split
        return equal_split(total_len, sp_size, block_size)
    if aligned > lens[-1]:
        raise ValueError(
            f"Sequence length {aligned} exceeds max profiled length {lens[-1]}"
        )

    pos = bisect.bisect_right(lens, aligned)
    if pos < len(lens):
        i = pos - 1
        ratio = (aligned - lens[i]) / (lens[i + 1] - lens[i])
        total_time = times[i] + ratio * (times[i + 1] - times[i])
    else:
        total_time = times[-1]

    target = total_time / sp_size
    ends: list[int] = []
    prev = 0
    for r in range(sp_size - 1):
        tgt = target * (r + 1)
        idx = bisect.bisect_right(times, tgt) - 1
        if idx < 0:
            # Target below the first entry: extrapolate length linearly
            best = int(lens[0] * tgt / times[0] / block_size) * block_size
        elif idx >= len(lens) - 1:
            best = lens[-1]
        else:
            # Interpolate length by time ratio between entries, then block-align
            ratio = (tgt - times[idx]) / (times[idx + 1] - times[idx])
            est = lens[idx] + ratio * (lens[idx + 1] - lens[idx])
            best = int(est / block_size) * block_size
        best = min(best, aligned)
        if best <= prev:
            best = prev + block_size
        ends.append(best)
        prev = best
    ends.append(total_len)
    return ends


def _socket(
    ctx: zmq.Context, kind: int, *, bind: str | None = None, connect: str | None = None
) -> zmq.Socket:
    sock = ctx.socket(kind)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.SNDHWM, 10000)
    sock.setsockopt(zmq.RCVHWM, 10000)
    if connect is not None:
        # Do not set IMMEDIATE: the peer (e.g. the instance entrypoint) may not
        # have bound yet; queue messages until the connection is established
        sock.connect(connect)
    if bind is not None:
        sock.bind(bind)
    return sock


def _send_to_daemon(state: MacroState, key: tuple[int, int, int], msg) -> None:
    state.seq_counters[key] += 1
    msg.seq_id = state.seq_counters[key]
    state.daemon_pushes[key].send(serialize(msg), zmq.NOBLOCK)


def _handle_register(
    state: MacroState, router: zmq.Socket, identity: bytes, msg: MsgMacroRegister
) -> None:
    iid = msg.instance_id
    pp_rank = msg.pp_rank
    tp_rank = msg.tp_rank
    key = (iid, pp_rank, tp_rank)

    # The entrypoint is carried only on the (pp_rank=0, tp_rank=0) peer; macro
    # creates an entrypoint dealer only for it
    entrypoint_addr = msg.entrypoint_address if (pp_rank == 0 and tp_rank == 0) else ""
    new_peer = PeerEntry(
        instance_id=iid,
        pp_rank=pp_rank,
        tp_rank=tp_rank,
        gpu_id=msg.gpu_id,
        daemon_address=msg.daemon_address,
        daemon_host=msg.daemon_host,
        entrypoint_address=entrypoint_addr,
        pool_handles=dict(msg.pool_handles),
        pool_handle_offsets=dict(msg.pool_handle_offsets),
    )

    # macro broadcasts peers only within the same (pp_rank, tp_rank) group: KV
    # transfer between daemons is sharded independently per (pp, tp) group, so
    # cross-group peers are useless to workers / daemons.
    same_group_peers = [
        p
        for p in state.registry.values()
        if p.pp_rank == pp_rank and p.tp_rank == tp_rank
    ]
    router.send_multipart(
        [
            identity,
            serialize(MsgMacroPeerList(peers=same_group_peers)),
        ]
    )
    joined = serialize(MsgMacroPeerJoined(peer=new_peer))
    for other_key, other_identity in state.identities.items():
        if other_key[1] != pp_rank or other_key[2] != tp_rank:
            continue
        router.send_multipart([other_identity, joined])

    state.registry[key] = new_peer
    state.identities[key] = identity
    state.seq_counters[key] = 0
    if msg.attn_block_size:
        state.attn_block_size = msg.attn_block_size
    state.daemon_pushes[key] = _socket(state.ctx, zmq.PUSH, connect=msg.daemon_address)
    if pp_rank == 0 and tp_rank == 0 and entrypoint_addr:
        state.instance_dealers[iid] = _socket(
            state.ctx, zmq.DEALER, connect=entrypoint_addr
        )

    expected = state.num_instances * state.pp_size * state.tp_size
    _log(
        f"[macro] registered (inst={iid}, pp={pp_rank}, tp={tp_rank}) "
        f"daemon={msg.daemon_address} entrypoint={entrypoint_addr}; "
        f"total={len(state.registry)}/{expected}\n"
    )

    if len(state.registry) == expected:
        state.ready = True
        _log("[macro] all (instance, pp_rank, tp_rank) registered; ready\n")
        sys.stderr.flush()


def _dispatch_request(state: MacroState, msg: MsgClientReq) -> None:
    """Broadcast submit_chunk / request_start to all daemons as soon as a
    CLIENT_REQ arrives.

    The daemon side slots them with pull_tasks[req_idx], absorbing differences
    in arrival order across channels.
    """
    if not state.ready:
        _log(
            f"[macro] drop req_idx={msg.req_idx}: registry not ready "
            f"({len(state.registry)}/"
            f"{state.num_instances * state.pp_size * state.tp_size})\n"
        )
        return

    tokens = msg.prompt_token_ids
    prompt_len = len(tokens)
    req_idx = msg.req_idx
    sp_size = state.num_instances
    pp_size = state.pp_size
    tp_size = state.tp_size
    bs = state.attn_block_size or state.block_size

    if msg.split_ends:
        ends = msg.split_ends
        ok = (
            len(ends) == sp_size
            and ends[-1] == prompt_len
            and all(e % bs == 0 for e in ends[:-1])
            and all(a < b for a, b in zip(ends, ends[1:]))
        )
        if not ok:
            _log(f"[macro] invalid split_ends={ends}, fallback to profile split\n")
            ends = []
    if not msg.split_ends or not ok:
        if state.profile_lens:
            ends = adaptive_split(
                prompt_len,
                sp_size,
                state.profile_lens,
                state.profile_times,
                bs,
                state.min_adaptive_len,
            )
        else:
            ends = equal_split(prompt_len, sp_size, bs)
    starts = [0] + ends[:-1]

    # Each (pp, tp) group splits the same prompt independently (every TP shard
    # sees the same token sequence and stores its own KV head shard)
    for k in range(pp_size):
        for t in range(tp_size):
            iids = sorted(
                key[0] for key in state.registry if key[1] == k and key[2] == t
            )
            group_peers = [
                SPPeer(
                    node_id=state.registry[(iid, k, t)].daemon_host,
                    instance_id=iid,
                    gpu_id=state.registry[(iid, k, t)].gpu_id,
                    sp_rank=j,
                    token_range=(starts[j], ends[j]),
                    n_blocks=math.ceil((ends[j] - starts[j]) / bs),
                    pp_rank=k,
                    pp_size=pp_size,
                )
                for j, iid in enumerate(iids)
            ]
            for r in range(sp_size - 1, -1, -1):
                spec = SPChunkSpec(
                    request_id=f"macro-{req_idx}",
                    chunk_id=r,
                    total_chunks=sp_size,
                    token_range=(starts[r], ends[r]),
                    prefix_tokens=starts[r],
                    self_peer=group_peers[r],
                    upstream_peers=group_peers[:r],
                    downstream_peers=group_peers[r + 1 :],
                )
                iid = group_peers[r].instance_id
                _send_to_daemon(
                    state, (iid, k, t), MsgSubmitChunk(req_idx=req_idx, spec=spec)
                )
            head_iid = group_peers[0].instance_id
            _send_to_daemon(
                state,
                (head_iid, k, t),
                MsgRequestStart(req_idx=req_idx),
            )

    # INSTANCE_GENERATE is sent to each instance entrypoint in instance order
    # (the entrypoint is carried only on peers in the (pp0, tp0) group). Rank r
    # receives tokens[:ends[r]]: the prefix part is marked by the connector as
    # externally loaded, so only this chunk is actually computed.
    head_group_iids = sorted(
        key[0] for key in state.registry if key[1] == 0 and key[2] == 0
    )
    for r, iid in enumerate(head_group_iids):
        dealer = state.instance_dealers.get(iid)
        if dealer is None:
            continue
        rank_tokens = tokens if ends[r] == prompt_len else tokens[: ends[r]]
        gen = MsgInstanceGenerate(
            request_id=f"macro-{req_idx}-r{r}",
            prompt_token_ids=rank_tokens,
            max_tokens=msg.max_tokens,
            temperature=msg.temperature,
            is_tail=(r == sp_size - 1),
            kv_transfer_params={
                "is_pipesp": True,
                "sp_rank": r,
                "sp_size": sp_size,
                "prefix_tokens": starts[r],
                "req_idx": req_idx,
            },
        )
        dealer.send(serialize(gen), zmq.NOBLOCK)

    _log(
        f"[macro] req_idx={req_idx} prompt_len={prompt_len} "
        f"sp_size={sp_size} pp_size={pp_size} tp_size={tp_size} ends={ends}\n"
    )


def _handle_api(state: MacroState, router: zmq.Socket, identity: bytes, msg) -> None:
    if msg.op == Op.MODELS_QUERY:
        router.send_multipart(
            [
                identity,
                serialize(MsgModelsReply(ready=state.ready, model=state.model_name)),
            ]
        )
    elif msg.op == Op.CLIENT_REQ:
        _dispatch_request(state, msg)
    else:
        _log(f"[macro] api bridge unexpected op: {msg.op}\n")


def _drain_router(router: zmq.Socket, on_message) -> None:
    while True:
        try:
            identity, payload = router.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            return
        try:
            on_message(identity, deserialize(payload))
        except Exception as e:
            _log(
                "[macro] handler error (failed to handle op message, "
                f"scheduler stays alive): {e}\n"
            )


def main_loop(state: MacroState, listen_port: int, api_bridge_port: int) -> None:
    state.ctx = zmq.Context()
    reg_router = _socket(state.ctx, zmq.ROUTER, bind=f"tcp://0.0.0.0:{listen_port}")
    api_router = _socket(state.ctx, zmq.ROUTER, bind=f"tcp://0.0.0.0:{api_bridge_port}")

    poller = zmq.Poller()
    poller.register(reg_router, zmq.POLLIN)
    poller.register(api_router, zmq.POLLIN)

    def _stop(*_) -> None:
        state.running = False

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _stop)

    _log(
        f"[macro] scheduler up: instance ZMQ :{listen_port} "
        f"api bridge :{api_bridge_port} model={state.model_name} "
        f"pid={os.getpid()}\n"
    )
    sys.stderr.flush()

    def _on_reg(identity: bytes, msg) -> None:
        if msg.op == Op.MACRO_REGISTER:
            _handle_register(state, reg_router, identity, msg)
        elif msg.op == Op.STEP_SCHEDULED:
            _log(
                f"[macro] step_scheduled inst={msg.instance_id} "
                f"step={msg.step_id} reqs={msg.req_ids}\n",
                debug=True,
            )
        elif msg.op == Op.STEP_DONE:
            _log(
                f"[macro] step_done inst={msg.instance_id} step={msg.step_id} "
                f"elapsed_ms={msg.elapsed_ms:.1f}\n",
                debug=True,
            )
        else:
            _log(f"[macro] reg_router unexpected op: {msg.op}\n")

    def _on_api(identity: bytes, msg) -> None:
        _handle_api(state, api_router, identity, msg)

    try:
        while state.running:
            socks = dict(poller.poll(timeout=1000))
            if reg_router in socks:
                _drain_router(reg_router, _on_reg)
            if api_router in socks:
                _drain_router(api_router, _on_api)
    finally:
        for sock in (
            reg_router,
            api_router,
            *state.daemon_pushes.values(),
            *state.instance_dealers.values(),
        ):
            sock.close(linger=0)
        state.ctx.term()
        _log("[macro] shutdown\n")
        sys.stderr.flush()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--listen-port",
        type=int,
        required=True,
        help="ROUTER port for instance registration",
    )
    p.add_argument(
        "--api-bridge-port",
        type=int,
        required=True,
        help="ROUTER port of the api_server bridge (MODELS_QUERY / CLIENT_REQ)",
    )
    p.add_argument("--num-instances", type=int, required=True)
    p.add_argument(
        "--pp-size",
        type=int,
        default=1,
        help="Pipeline parallel size",
    )
    p.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallel size; macro waits for "
        "num_instances*pp_size*tp_size registrations",
    )
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--block-size", type=int, required=True)
    p.add_argument(
        "--profile-csv",
        type=str,
        default="",
        help="TTFT profile (prompt_len, avg_ttft_ms); equal split if not given",
    )
    p.add_argument(
        "--min-adaptive-len",
        type=int,
        default=2048,
        help="Use an equal split below this length",
    )
    return p


def main() -> int:
    args = _build_arg_parser().parse_args()
    lens: list[int] = []
    times: list[float] = []
    if args.profile_csv:
        lens, times = load_profile(args.profile_csv)
    state = MacroState(
        num_instances=args.num_instances,
        pp_size=args.pp_size,
        tp_size=args.tp_size,
        model_name=args.model,
        block_size=args.block_size,
        profile_lens=lens,
        profile_times=times,
        min_adaptive_len=args.min_adaptive_len,
    )
    _log(
        f"[macro] split mode: "
        f"{'adaptive' if lens else 'equal'}"
        f"{f' ({len(lens)} profile points)' if lens else ''}\n"
    )
    main_loop(state, args.listen_port, args.api_bridge_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
