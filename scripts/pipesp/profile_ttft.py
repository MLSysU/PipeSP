"""Engine-side TTFT profiler for PipeSP.

Measures single-instance engine end-to-end time (admission to first token) at
block-size granularity and writes a CSV with ``prompt_len,avg_ttft_ms``, which
the macro scheduler consumes through ``--profile-csv``.

Timing comes from ``VLLM_ENGINE_TIMING``: EngineCore emits one ``ENGINE_E2E``
line per request, parsed from the engine log. Results are appended per prompt
length (flush + fsync), so an interrupted run resumes on the next start unless
``--reset`` is given.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/pipesp/profile_ttft.py \
        --model /path/to/model \
        --block-size 128 --max-len 16384 --num-runs 3 \
        --output results/ttft_profile.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import sys

os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
os.environ.setdefault("VLLM_ENGINE_TIMING", "1")

CSV_FIELDS = [
    "prompt_len",
    "num_blocks",
    "avg_ttft_ms",
    "std_ttft_ms",
    "median_ttft_ms",
    "min_ttft_ms",
    "max_ttft_ms",
    "runs",
]

_ENGINE_TIMING_RE = re.compile(
    r"ENGINE_E2E request_id=(\S+) req_idx=(None|\d+) "
    r"sp_rank=(\d+) sp_size=(\d+) engine_e2e_ms=([\d.]+) "
    r"start_ns=(\d+) end_ns=(\d+)"
)


def make_prompt(length: int, seed: int = 31) -> list[int]:
    """Deterministic token-id prompt; the seed selects a content family."""
    return [(i * seed + 7) % 149000 + 10 for i in range(length)]


def parse_engine_timings(text: str) -> list[float]:
    """Return the engine end-to-end times of completed measurements."""
    return [float(match[5]) for match in _ENGINE_TIMING_RE.finditer(text)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Engine-side TTFT profiler (block-size granularity, resumable)"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--min-len", type=int, default=0, help="0: use block size")
    parser.add_argument("--max-len", type=int, default=16384)
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", "-o", default="results/ttft_profile.csv")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument(
        "--std-threshold",
        type=float,
        default=5.0,
        help="Re-measure a length when the sample std exceeds this (ms)",
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--reset", action="store_true", help="Discard the CSV")
    return parser.parse_args()


def load_done_lengths(csv_path: str) -> set[int]:
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path) as handle:
        return {int(row["prompt_len"]) for row in csv.DictReader(handle)}


class CsvAppender:
    """Append one row at a time and fsync, so partial runs stay valid."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        self.file = open(path, "a", newline="")  # noqa: SIM115
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        if not exists:
            self.writer.writeheader()
            self.file.flush()

    def append(self, row: dict) -> None:
        self.writer.writerow(row)
        self.file.flush()
        os.fsync(self.file.fileno())


def main() -> None:
    args = parse_args()
    block_size = args.block_size
    min_len = args.min_len if args.min_len > 0 else block_size
    prompt_lens = list(range(min_len, args.max_len + 1, block_size))
    if not prompt_lens:
        print("Error: empty length range", file=sys.stderr)
        sys.exit(1)

    csv_path = args.output
    if args.reset and os.path.exists(csv_path):
        os.remove(csv_path)
    done = load_done_lengths(csv_path)
    todo = [length for length in prompt_lens if length not in done]

    # Keep the progress stream on the original stdout; redirect fd 1/2 so that
    # EngineCore's ENGINE_E2E lines (inherited fds) land in the engine log.
    console = os.dup(1)
    log_path = csv_path + ".engine.log"
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)

    def report(message: str) -> None:
        os.write(console, (message + "\n").encode())

    report(
        f"Profile range: {prompt_lens[0]}..{prompt_lens[-1]} step {block_size}, "
        f"{len(prompt_lens)} lengths; already done {len(done)}, "
        f"to measure {len(todo)}"
    )
    if not todo:
        report(f"All lengths already present in {csv_path} (use --reset)")
        return

    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(
        model=args.model,
        enforce_eager=True,
        block_size=block_size,
        max_model_len=args.max_len + 64,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_log_stats=True,
        # Repeated measurements of the same prompt; prefix caching would skip
        # prefill after the first run.
        enable_prefix_caching=False,
        pipeline_parallel_size=args.pipeline_parallel_size,
        max_num_seqs=args.max_num_seqs,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=1)
    parsed_offset = 0

    def collect_new_timings() -> list[float]:
        nonlocal parsed_offset
        with open(log_path, "rb") as handle:
            handle.seek(parsed_offset)
            chunk = handle.read().decode(errors="replace")
            parsed_offset = handle.tell()
        return parse_engine_timings(chunk)

    def measure(length: int) -> float:
        prompt = TokensPrompt(prompt_token_ids=make_prompt(length))
        llm.generate([prompt], sampling)
        timings = collect_new_timings()
        if len(timings) != 1:
            raise RuntimeError(
                f"len={length}: expected one ENGINE_E2E line, got "
                f"{len(timings)}: {log_path}"
            )
        return timings[0]

    for _ in range(args.warmup):
        measure(block_size)

    appender = CsvAppender(csv_path)
    report(
        f"{'Prompt Len':>12} | {'Blocks':>6} | {'Avg':>9} | {'Std':>7} | "
        f"{'Median':>9} | {'Min':>9} | {'Max':>9}"
    )
    for length in todo:
        for attempt in range(1 + args.max_retries):
            samples = [measure(length) for _ in range(args.num_runs)]
            std = statistics.stdev(samples) if len(samples) > 1 else 0.0
            if std <= args.std_threshold or attempt == args.max_retries:
                break
            report(
                f"{length:>12} | std={std:.2f}ms exceeds threshold, retry "
                f"{attempt + 1}/{args.max_retries}"
            )
        appender.append(
            {
                "prompt_len": length,
                "num_blocks": length // block_size,
                "avg_ttft_ms": round(statistics.mean(samples), 2),
                "std_ttft_ms": round(std, 2),
                "median_ttft_ms": round(statistics.median(samples), 2),
                "min_ttft_ms": round(min(samples), 2),
                "max_ttft_ms": round(max(samples), 2),
                "runs": args.num_runs,
            }
        )
        report(
            f"{length:>12} | {length // block_size:>6} | "
            f"{statistics.mean(samples):>8.2f}ms | {std:>6.2f}ms | "
            f"{statistics.median(samples):>8.2f}ms | "
            f"{min(samples):>8.2f}ms | {max(samples):>8.2f}ms"
        )

    report(f"Done; results in {csv_path} (engine log {log_path})")


if __name__ == "__main__":
    main()
