<!-- markdownlint-disable MD001 MD041 -->
<h2 align="center">
PipeSP: Near-zero Communication Overhead in LLM Prefill with Pipelined Sequence Parallelism
</h2>

<p align="center">
| <b>English</b> | <a href="README_zh.md">简体中文</a> |
</p>

<!-- Replace with the PipeSP logo when the asset is available.
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipesp-dark.png">
    <img alt="PipeSP" src="assets/pipesp.png" width=55%>
  </picture>
</p>
-->

## About

**PipeSP** is a sequence-parallel prefill engine built on top of [vLLM](https://github.com/vllm-project/vllm) that achieves near-zero communication overhead for long-context LLM prefill. Instead of synchronizing full-layer activations or blocking on coarse-grained KV transfers, PipeSP partitions each long prompt across multiple sequence-parallel (SP) ranks and pipelines KV-cache transfers layer by layer—overlapping upstream KV communication with local attention and FFN computation to minimize time-to-first-token (TTFT) while maximizing throughput.

> Our paper will be available on arXiv soon.

Key design highlights:

- **Request-level sequence parallelism with adaptive splitting.** A macro scheduler divides each prompt into block-aligned chunks and dispatches one sub-request per SP rank. Given an offline TTFT profile, it computes equal-time split points that account for quadratic prefix-attention cost, balancing compute across ranks (falling back to equal-length splitting when no profile is provided).
- **Layer-wise pipelined KV transfer.** Upstream ranks signal availability as soon as each layer's KV is ready; downstream ranks asynchronously pull that layer while continuing their own computation, hiding communication behind compute.
- **Dual-pool KV memory layout.** Attention layers are grouped by parity; each parity owns an arena combining a shared prefix region (ping-pong rotated between layers) with one full-block slice per layer to keep memory overhead bounded.
- **Pluggable `pcie` and `nvlink` transports.** `pcie` stages KV through pinned shared memory (`/dev/shm`) for PCIe-connected GPUs; `nvlink` lets downstream ranks pull directly from source GPU memory via CUDA IPC and `cudaMemcpyPeerAsync`.

## QuickStart

### Requirements

- Python 3.12
- CUDA 13.0
- GPUs: `sp_size × pp_size` in total

### Installation

```bash
git clone https://github.com/MLSysU/PipeSP.git
cd PipeSP

conda create -n pipesp python=3.12 -y
conda activate pipesp

pip install uv

# Optional: reuse vLLM's precompiled wheel to skip local C++/CUDA compilation.
# export VLLM_USE_PRECOMPILED=1
# export VLLM_PRECOMPILED_WHEEL_COMMIT=2cf0a6915ce544dc493a0990f2ea38d81601128a

uv pip install -e .
```

### Profile TTFT

To enable profile-guided equal-time splitting, run the single-instance profiler once on your target model and GPU to generate a CSV (`prompt_len,avg_ttft_ms`):

```bash
mkdir -p results
python scripts/pipesp/profile_ttft.py \
    --model /path/to/model \
    --block-size 128 --max-len 16384 --num-runs 3 \
    --output results/ttft_profile.csv
```

Measurements are appended per prompt length and flushed immediately, so an interrupted run automatically resumes from the existing CSV unless `--reset` is passed.

### Single-Node Launch

```bash
bash scripts/pipesp/launch_pipesp.sh \
    --num-instances 2 \
    --pp-size 1 \
    --gpus 0,1 \
    --model /path/to/model \
    --profile-csv results/ttft_profile.csv \
    --transport nvlink      # or pcie (default)
```

Omit `--profile-csv` to use equal-length splitting. The script launches the macro scheduler, the HTTP API server, and one vLLM worker per SP rank:

- **Default ports:** macro scheduler `17000`, API bridge `17001`, token return `17002`, HTTP API `18000`.
- **Readiness check:** the launcher waits until `GET /v1/models` returns `200` (e.g., `curl http://127.0.0.1:18000/v1/models`).
- **Stop:** `kill $(cat logs/pp/pids.txt)` (or pass `--log-dir` to customize the log directory).

### Send a Request

`send_request.py` sends a prefill request (`max_tokens=1`) to the running HTTP API server:

```bash
# Deterministic synthetic token-id prompt of a given length
python scripts/pipesp/send_request.py \
    --model /path/to/model --prompt-len 8192

# Or tokenize a custom text prompt (use --prompt-file for a file)
python scripts/pipesp/send_request.py \
    --model /path/to/model --prompt "Explain pipelined sequence parallelism."
```

### Multi-Node Deployment

Run `launch_pipesp_multinode.sh` on every node. Pipeline stages are partitioned across nodes (`pp_size` must be divisible by `nnodes`), keeping SP ranks co-located within each node. Each node hosts `pp_size / nnodes` local PP stages and `num_instances` SP instances per stage, requiring `(pp_size / nnodes) × num_instances` local GPUs in `--gpus`.

```bash
# Head node: starts the macro scheduler, HTTP API server, and head instances
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 0 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.1 \
    --num-instances 2 --pp-size 4 --gpus 0,1,2,3 \
    --model /path/to/model --profile-csv results/ttft_profile.csv

# Worker node: starts headless instances only
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 1 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.2 \
    --num-instances 2 --pp-size 4 --gpus 4,5,6,7 \
    --model /path/to/model
```

The HTTP API is exposed on the head node at `--api-port` (default `18000`). Adjust `--nccl-ifname` and `--nccl-ib-disable` to match your cluster interconnect.

## Acknowledgments

PipeSP is built on [vLLM](https://github.com/vllm-project/vllm). We thank the vLLM team and community for their open-source serving engine. This repository is released under the Apache-2.0 license; see [LICENSE](LICENSE).
