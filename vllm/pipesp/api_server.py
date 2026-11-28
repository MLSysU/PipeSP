"""api_server — standalone OpenAI-compatible HTTP frontend.

Forwards client requests to macro's api bridge (ROUTER) over a ZMQ DEALER;
after macro dispatches the split, the tail rank instance PUSHes tokens/finish/
error directly back to this process's PULL, which routes them to the matching
HTTP connection by req_idx.

Startup:
    python -m vllm.pipesp.api_server \
        --api-port 18000 --scheduler-addr tcp://127.0.0.1:17001 \
        --token-port 17002 --model /path/to/model
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import signal
import sys

import uvicorn
import zmq
import zmq.asyncio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm.pipesp.messages import (
    MsgClientReq,
    MsgInstanceFinish,
    MsgInstanceToken,
    MsgModelsQuery,
    Op,
    deserialize,
    serialize,
)


class ApiState:
    def __init__(self, scheduler_addr: str, token_port: int, model: str):
        self.model = model
        self.ctx = zmq.asyncio.Context()
        self.bridge = self.ctx.socket(zmq.DEALER)
        self.bridge.setsockopt(zmq.LINGER, 0)
        self.bridge.setsockopt(zmq.SNDHWM, 10000)
        self.bridge.setsockopt(zmq.RCVHWM, 10000)
        self.bridge.connect(scheduler_addr)
        self.bridge_lock = asyncio.Lock()
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.setsockopt(zmq.LINGER, 0)
        self.pull.setsockopt(zmq.RCVHWM, 10000)
        self.pull.bind(f"tcp://0.0.0.0:{token_port}")
        self.pending: dict[int, asyncio.Queue] = {}
        self.req_idx_iter = itertools.count(1000)


app = FastAPI()


async def pull_loop(state: ApiState) -> None:
    try:
        while True:
            msg = deserialize(await state.pull.recv())
            req_id = getattr(msg, "request_id", "")
            try:
                req_idx = int(req_id.split("-")[1])
            except (IndexError, ValueError):
                continue
            q = state.pending.get(req_idx)
            if q is not None:
                await q.put(msg)
    except asyncio.CancelledError:
        pass


@app.get("/v1/models")
async def list_models() -> JSONResponse:
    state: ApiState = app.state.api
    async with state.bridge_lock:
        await state.bridge.send(serialize(MsgModelsQuery()))
        reply = deserialize(await state.bridge.recv())
    if not reply.ready:
        raise HTTPException(status_code=503, detail="scheduler not ready")
    return JSONResponse(
        {"object": "list", "data": [{"id": reply.model, "object": "model"}]}
    )


@app.post("/v1/completions")
async def completions(request: Request):
    state: ApiState = app.state.api

    body = await request.json()
    tokens = body.get("prompt")
    if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
        raise HTTPException(
            status_code=400, detail="prompt must be a list[int] of token ids"
        )

    req_idx = next(state.req_idx_iter)
    response_headers = {"X-PipeSP-Req-Idx": str(req_idx)}
    max_tokens = int(body.get("max_tokens", 1))
    temperature = float(body.get("temperature", 0.0))
    stream = bool(body.get("stream", False))

    q: asyncio.Queue = asyncio.Queue()
    state.pending[req_idx] = q

    async with state.bridge_lock:
        await state.bridge.send(
            serialize(
                MsgClientReq(
                    req_idx=req_idx,
                    prompt_token_ids=tokens,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    split_ends=[int(x) for x in body.get("split_ends", [])],
                )
            )
        )

    def _cleanup() -> None:
        state.pending.pop(req_idx, None)

    if stream:

        async def _sse_iter():
            try:
                while True:
                    msg = await q.get()
                    if isinstance(msg, MsgInstanceToken):
                        lps = {str(t): lp for t, lp in msg.logprobs.items()}
                        chunk = json.dumps(
                            {"token_ids": msg.token_ids, "logprobs": lps}
                        )
                        yield f"data: {chunk}\n\n".encode()
                    elif isinstance(msg, MsgInstanceFinish):
                        yield (
                            f"data: {json.dumps({'finish_reason': msg.finish_reason})}"
                            f"\n\n"
                        ).encode()
                        yield b"data: [DONE]\n\n"
                        break
                    elif msg.op == Op.INSTANCE_ERROR:
                        yield f"data: {json.dumps({'error': msg.message})}\n\n".encode()
                        yield b"data: [DONE]\n\n"
                        break
            finally:
                _cleanup()

        return StreamingResponse(
            _sse_iter(), media_type="text/event-stream", headers=response_headers
        )

    try:
        out_tokens: list[int] = []
        out_logprobs: dict[int, float] = {}
        finish_reason = "stop"
        while True:
            msg = await q.get()
            if isinstance(msg, MsgInstanceToken):
                out_tokens.extend(msg.token_ids)
                out_logprobs.update(msg.logprobs)
            elif isinstance(msg, MsgInstanceFinish):
                finish_reason = msg.finish_reason
                break
            elif msg.op == Op.INSTANCE_ERROR:
                raise HTTPException(status_code=500, detail=msg.message)
        return JSONResponse(
            {
                "token_ids": out_tokens,
                "finish_reason": finish_reason,
                "logprobs": {str(t): lp for t, lp in out_logprobs.items()},
            },
            headers=response_headers,
        )
    finally:
        _cleanup()


async def main_async(args: argparse.Namespace) -> None:
    state = ApiState(args.scheduler_addr, args.token_port, args.model)
    app.state.api = state

    config = uvicorn.Config(
        app, host="0.0.0.0", port=args.api_port, log_config=None, access_log=False
    )
    server = uvicorn.Server(config)

    pull_task = asyncio.create_task(pull_loop(state))

    loop = asyncio.get_running_loop()

    def _shutdown() -> None:
        server.should_exit = True
        pull_task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _shutdown)

    sys.stderr.write(
        f"[api_server] HTTP :{args.api_port} → scheduler {args.scheduler_addr} "
        f"token PULL :{args.token_port}\n"
    )
    sys.stderr.flush()

    try:
        await server.serve()
    finally:
        pull_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pull_task
        state.bridge.close(linger=0)
        state.pull.close(linger=0)
        state.ctx.term()
        sys.stderr.write("[api_server] shutdown\n")
        sys.stderr.flush()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--api-port", type=int, required=True)
    p.add_argument("--scheduler-addr", type=str, required=True)
    p.add_argument(
        "--token-port",
        type=int,
        required=True,
        help="ZMQ PULL port for instance token return",
    )
    p.add_argument("--model", type=str, required=True)
    args = p.parse_args()

    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
