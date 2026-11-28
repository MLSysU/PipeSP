"""Send a completion request to a running PipeSP API server.

The server accepts token ids. Use ``--prompt-len`` to send a deterministic
token-id prompt of a given length, or pass ``--prompt`` / ``--prompt-file`` to
tokenize text with the model's tokenizer. Non-streaming responses are printed
as JSON; with ``--stream`` the server-sent events are forwarded to stdout.

Example:
    python scripts/pipesp/send_request.py \
        --model /path/to/model --prompt-len 8192
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PipeSP completion client")
    parser.add_argument(
        "--model",
        required=True,
        help="Model or tokenizer path",
    )
    parser.add_argument("--prompt", default="", help="Prompt text")
    parser.add_argument("--prompt-file", default="", help="Read the prompt from a file")
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=0,
        help="Generate a deterministic token-id prompt of this length",
    )
    parser.add_argument("--prompt-seed", type=int, default=31)
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:18000",
        help="Base URL of the PipeSP API server",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stream", action="store_true", help="Use SSE streaming")
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args()


def make_prompt(length: int, seed: int = 31) -> list[int]:
    """Deterministic token-id prompt; the seed selects a content family."""
    return [(i * seed + 7) % 149000 + 10 for i in range(length)]


def main() -> None:
    args = parse_args()
    if args.prompt_len > 0:
        prompt_ids = make_prompt(args.prompt_len, args.prompt_seed)
    else:
        prompt = args.prompt
        if args.prompt_file:
            with open(args.prompt_file) as handle:
                prompt = handle.read()
        if not prompt:
            sys.exit("error: pass --prompt-len, or --prompt/--prompt-file")

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        prompt_ids = tokenizer.encode(prompt)

    body = json.dumps(
        {
            "prompt": prompt_ids,
            "max_tokens": 1,
            "temperature": args.temperature,
            "stream": args.stream,
        }
    ).encode()
    request = urllib.request.Request(
        f"{args.api_url.rstrip('/')}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    if args.stream:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            for raw in response:
                line = raw.decode(errors="replace").rstrip()
                if not line:
                    continue
                print(line)
                if line == "data: [DONE]":
                    break
        return

    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        print(json.dumps(json.load(response), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
