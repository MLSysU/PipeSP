<!-- markdownlint-disable MD001 MD041 -->
<h3 align="center">
PipeSP: Pipelined Sequence Parallelism for Low-Latency Long-Context Prefill
</h3>

<p align="center">
| <a href="#citation"><b>Paper (PPoPP 2027)</b></a> | <b>English</b> | <a href="README_zh.md">简体中文</a> |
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

**PipeSP** is a sequence-parallel prefill system built on top of vLLM. It splits
one long-context request across multiple SP ranks and pipelines the KV-cache
transfer layer by layer, so a rank can start its own attention as soon as the
upstream KV of that layer arrives. The goal is to reduce time-to-first-token
for long prompts while maximizing throughput.

Key ideas:

- **Request-level sequence parallelism.** A macro scheduler splits the prompt
  into block-aligned chunks and dispatches one sub-request to each SP rank.
- **Layer-wise pipelined KV transfer.** Upstream ranks notify the availability
  of one layer at a time; downstream ranks pull that layer while continuing
  their own computation.
- **Dual-pool KV layout.** Attention layers are grouped by parity; each parity
  owns an arena with a shared prefix region (ping-pong rotated between layers)
  and one full-block slice per layer.
- **Two transports.** `pcie` offloads KV to shared pinned memory and the
  destination loads it from there; `nvlink` lets the destination pull directly
  from the source GPU through CUDA IPC and `cudaMemcpyPeerAsync`.

## QuickStart

### Dependencies

- Python 3.12
- CUDA 13.0
- GPUs: `sp_size × pp_size` in total

### Install

```bash
git clone <this repository>
cd PipeSP

conda create -n pipesp python=3.12 -y
conda activate pipesp

pip install uv

# Optional: reuse vLLM's precompiled wheel to skip local compilation.
# export VLLM_USE_PRECOMPILED=1
# export VLLM_PRECOMPILED_WHEEL_COMMIT=2cf0a6915ce544dc493a0990f2ea38d81601128a

uv pip install -e .
```

### Launch

```bash
bash scripts/pipesp/launch_pipesp.sh \
    --num-instances 2 \
    --pp-size 1 \
    --gpus 0,1 \
    --model /path/to/model \
    --profile-csv /path/to/ttft_profile.csv \
    --transport nvlink      # or pcie (default)
```

The script starts the macro scheduler, the HTTP API server, and one vLLM worker
per SP rank. Default ports: macro scheduler `17000`, API bridge `17001`, token
return `17002`, HTTP API `18000`. Wait until `GET /v1/models` returns 200.

`--profile-csv` optionally supplies a TTFT profile with columns
`prompt_len,avg_ttft_ms`; with it the scheduler uses equal-time splitting,
otherwise equal-length splitting. Generate the CSV with a single-instance
profiler before launching the stack:

```bash
python scripts/pipesp/profile_ttft.py \
    --model /path/to/model \
    --block-size 128 --max-len 16384 --num-runs 3 \
    --output results/ttft_profile.csv
```

It appends one row per prompt length and resumes from an existing CSV unless
`--reset` is given.

### Multi-node

Use `launch_pipesp_multinode.sh` on every node. PP stages are split across
nodes (`pp_size` must be divisible by `nnodes`); each node hosts
`pp_size / nnodes` stages and `num_instances` SP instances per local stage.
`--gpus` lists `(pp_size / nnodes) * num_instances` local GPUs.

```bash
# Head node: runs the macro scheduler, API server, and head instances
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 0 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.1 \
    --num-instances 2 --pp-size 4 --gpus 0,1,2,3 \
    --model /path/to/model --profile-csv /path/to/ttft_profile.csv

# Worker node: runs headless instances only
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 1 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.2 \
    --num-instances 2 --pp-size 4 --gpus 4,5,6,7 \
    --model /path/to/model
```

The HTTP API is served by the head node on `--api-port` (default `18000`).
Set `--nccl-ifname` / `--nccl-ib-disable` to match the cluster interconnect.

### Send a request

```bash
python scripts/pipesp/send_request.py \
    --model /path/to/model --prompt-len 8192
```

## Citation

If you use PipeSP in your research, please cite our paper accepted at PPoPP
2027:

```bibtex
@inproceedings{wei2027pipesp,
  author    = {Taosheng Wei and Hongbin Zhang and Jiazhi Jiang and
               Zhiguang Chen and Jiangsu Du and Yutong Lu},
  title     = {{PipeSP}: Pipelined Sequence Parallelism for Low-Latency
               Long-Context Prefill},
  booktitle = {Proceedings of the 32nd ACM SIGPLAN Annual Symposium on
               Principles and Practice of Parallel Programming
               (PPoPP '27)},
  year      = {2027}
}
```

## Acknowledgments

PipeSP is built on [vLLM](https://github.com/vllm-project/vllm). We thank the
vLLM project and community for the serving stack this work extends. The
repository is distributed under the Apache-2.0 license; see `LICENSE`.
