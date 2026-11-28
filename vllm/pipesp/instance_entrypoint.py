"""Instance entrypoint -- PipeSP instance entry that replaces ``vllm serve``.

Imports AsyncLLM directly to drive EngineCore; receives sub-requests from macro
over a ZMQ ROUTER and streams back tokens by token_id, skipping the
HTTP/JSON/uvicorn/OpenAI router layers.

Startup:
    python -m vllm.pipesp.instance_entrypoint \
        --model <path> --instance-id <r> --listen-port <port> \
        --token-addr tcp://127.0.0.1:17002 \
        --block-size 128 --max-num-batched-tokens 40960
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys

import zmq
import zmq.asyncio

from vllm import TokensPrompt
from vllm.config.kv_transfer import KVTransferConfig
from vllm.config.parallel import ParallelConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.pipesp.messages import (
    MsgInstanceFinish,
    MsgInstanceToken,
    Op,
    deserialize,
    serialize,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")


def _build_engine_args(args: argparse.Namespace) -> AsyncEngineArgs:
    pp_size = getattr(args, "pipeline_parallel_size", 1)
    nnodes = getattr(args, "nnodes", 1)
    hf_overrides = getattr(args, "hf_overrides", None)
    hf_overrides = json.loads(hf_overrides) if hf_overrides else {}
    return AsyncEngineArgs(
        model=args.model,
        enforce_eager=True,
        enable_async_prefill=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=getattr(args, "max_num_seqs", 1),
        max_model_len=getattr(args, "max_model_len", None),
        hf_overrides=hf_overrides,
        block_size=args.block_size,
        pipeline_parallel_size=pp_size,
        # Multi-node PP: vLLM forces the mp backend when nnodes>1 (see
        # arg_utils); pass node info through to ParallelConfig; single-node
        # defaults are unchanged.
        nnodes=nnodes,
        node_rank=getattr(args, "node_rank", 0),
        master_addr=getattr(args, "master_addr", ParallelConfig.master_addr),
        master_port=getattr(args, "master_port", ParallelConfig.master_port),
        distributed_executor_backend="mp" if nnodes > 1 else None,
        async_scheduling=None,
        kv_transfer_config=KVTransferConfig(
            kv_connector="PipeSPConnector",
            kv_role="kv_both",
        ),
        disable_log_stats=True,
        gpu_memory_utilization=getattr(args, "gpu_memory_utilization", 0.97),
    )


def run_headless(args: argparse.Namespace) -> None:
    """Worker-node entry: runs only MultiprocExecutor to host the tail PP stage,
    without creating AsyncLLM / ROUTER. Mirrors vllm serve's run_headless (PP
    branch). The KV-transfer daemon is still started by each worker's
    init_device and registers with the master's macro.
    """
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    engine_args = _build_engine_args(args)
    vllm_config = engine_args.create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER, headless=True
    )

    def _sig(signum, _frame) -> None:
        raise SystemExit

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    sys.stderr.write(
        f"[instance] headless worker node_rank={args.node_rank} "
        f"master={args.master_addr}:{args.master_port} pid={os.getpid()}\n"
    )
    sys.stderr.flush()

    executor = MultiprocExecutor(vllm_config, monitor_workers=False)
    executor.start_worker_monitor(inline=True)


async def _run_request(
    engine: AsyncLLM,
    push: zmq.asyncio.Socket,
    msg,
) -> None:
    # Only the tail rank returns tokens/finish to api_server
    send = msg.is_tail
    sys.stderr.write(
        f"[instance] generate start: {msg.request_id} "
        f"tokens={len(msg.prompt_token_ids)} tail={send}\n"
    )
    sys.stderr.flush()
    sp = SamplingParams(
        max_tokens=msg.max_tokens,
        temperature=msg.temperature,
        output_kind=RequestOutputKind.DELTA,
        logprobs=20 if send else None,
        extra_args={"kv_transfer_params": msg.kv_transfer_params},
    )
    prompt = TokensPrompt(prompt_token_ids=msg.prompt_token_ids)
    async for out in engine.generate(prompt, sp, request_id=msg.request_id):
        if send and out.outputs:
            token_ids = list(out.outputs[0].token_ids)
            if token_ids:
                lps: dict[int, float] = {}
                for pos in out.outputs[0].logprobs or []:
                    lps.update({tid: lp.logprob for tid, lp in pos.items()})
                await push.send(
                    serialize(
                        MsgInstanceToken(
                            request_id=msg.request_id,
                            token_ids=token_ids,
                            logprobs=lps,
                        )
                    )
                )
        if out.finished:
            reason = (out.outputs[0].finish_reason if out.outputs else "stop") or "stop"
            if send:
                await push.send(
                    serialize(
                        MsgInstanceFinish(
                            request_id=msg.request_id,
                            finish_reason=str(reason),
                        )
                    )
                )


async def serve_loop(engine: AsyncLLM, listen_port: int, token_addr: str) -> None:
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    router.setsockopt(zmq.SNDHWM, 10000)
    router.setsockopt(zmq.RCVHWM, 10000)
    router.bind(f"tcp://0.0.0.0:{listen_port}")

    push = ctx.socket(zmq.PUSH)
    push.setsockopt(zmq.LINGER, 0)
    push.setsockopt(zmq.SNDHWM, 10000)
    push.connect(token_addr)

    sys.stderr.write(
        f"[instance] ROUTER listening on tcp://0.0.0.0:{listen_port} "
        f"token PUSH → {token_addr} pid={os.getpid()}\n"
    )
    sys.stderr.flush()

    try:
        while True:
            _identity, payload = await router.recv_multipart()
            msg = deserialize(payload)
            if msg.op == Op.INSTANCE_GENERATE:
                asyncio.create_task(_run_request(engine, push, msg))
            else:
                sys.stderr.write(f"[instance] unexpected op: {msg.op}\n")
    except asyncio.CancelledError:
        pass
    finally:
        push.close(linger=0)
        router.close(linger=0)
        ctx.term()


async def main_async(args: argparse.Namespace) -> None:
    engine_args = _build_engine_args(args)
    engine = AsyncLLM.from_engine_args(engine_args)

    serve_task = asyncio.create_task(
        serve_loop(engine, args.listen_port, args.token_addr)
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _shutdown() -> None:
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _shutdown)

    try:
        await stop_event.wait()
    finally:
        serve_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task
        engine.shutdown()
        sys.stderr.write("[instance] shutdown\n")
        sys.stderr.flush()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--instance-id", type=int, required=True)
    p.add_argument(
        "--listen-port",
        type=int,
        required=True,
        help="ZMQ ROUTER port for macro to connect",
    )
    p.add_argument(
        "--token-addr",
        type=str,
        required=True,
        help="api_server PULL address for token return",
    )
    p.add_argument("--block-size", type=int, required=True)
    p.add_argument("--max-num-batched-tokens", type=int, default=40960)
    p.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Model context length (max_model_len)",
    )
    p.add_argument(
        "--hf-overrides",
        type=str,
        default=None,
        help="JSON dict merged into the HF config, e.g. yarn rope",
    )
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.97,
        help="Fraction of GPU memory for the engine",
    )
    p.add_argument(
        "--max-num-seqs",
        type=int,
        default=1,
        help=(
            "Fixed value so the warmup dummy batch matches across ranks in "
            "multi-node PP"
        ),
    )
    p.add_argument(
        "--pipeline-parallel-size", type=int, default=1, help="Pipeline parallel size"
    )
    p.add_argument(
        "--nnodes",
        type=int,
        default=1,
        help="Number of nodes for multi-node PP (mp backend)",
    )
    p.add_argument(
        "--node-rank", type=int, default=0, help="This node's rank in [0, nnodes)"
    )
    p.add_argument(
        "--master-addr",
        type=str,
        default=ParallelConfig.master_addr,
        help="Head node (node_rank 0) address for the PP process group",
    )
    p.add_argument(
        "--master-port",
        type=int,
        default=ParallelConfig.master_port,
        help="Per-instance torch.distributed master port",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="Worker node: run bare MultiprocExecutor, no ROUTER",
    )
    args = p.parse_args()

    if args.headless:
        run_headless(args)
    else:
        asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
