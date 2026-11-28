<!-- markdownlint-disable MD001 MD041 -->
<h3 align="center">
PipeSP：面向长上下文预填充的低延迟流水化序列并行
</h3>

<p align="center">
| <a href="#引用"><b>论文（PPoPP 2027）</b></a> | <a href="README.md">English</a> | <b>简体中文</b> |
</p>

<!-- 有 logo 资产后替换此占位。
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipesp-dark.png">
    <img alt="PipeSP" src="assets/pipesp.png" width=55%>
  </picture>
</p>
-->

## 简介

**PipeSP**（Pipelined Sequence Parallelism）是一个构建在 vLLM 之上的序列并行
预填充系统。它把一条长上下文请求切分到多个 SP rank，并按层流水地传输 KV cache，
使下游 rank 在收到某一层的上游 KV 后立即开始该层的 attention。目标是降低长
prompt 的首 token 时延（TTFT），同时最大化吞吐量。

核心思路：

- **请求级序列并行。** macro 调度器把 prompt 切成块对齐的若干段，给每个 SP rank
  下发一个子请求。
- **逐层流水 KV 传输。** 上游 rank 算完一层就通知下游；下游在继续自身计算的
  同时拉取该层 KV。
- **双池 KV 布局。** 注意力层按奇偶分组，每组各有一个 arena：共享前缀区（层间
  乒乓轮换）加上每层一块 full 切片。
- **两种传输后端。** `pcie` 先把 KV offload 到共享 pinned 内存、下游再加载；
  `nvlink` 由下游通过 CUDA IPC 直接读源 GPU 并用 `cudaMemcpyPeerAsync` 拷贝。

## 快速开始

### 依赖

- Python 3.12
- CUDA 13.0
- 所需 GPU：共 `sp_size × pp_size` 张

### 安装

```bash
git clone <this repository>
cd PipeSP

conda create -n pipesp python=3.12 -y
conda activate pipesp

pip install uv

# 可选：复用 vLLM 的预编译包，跳过本地编译。
# export VLLM_USE_PRECOMPILED=1
# export VLLM_PRECOMPILED_WHEEL_COMMIT=2cf0a6915ce544dc493a0990f2ea38d81601128a

uv pip install -e .
```

### 启动

```bash
bash scripts/pipesp/launch_pipesp.sh \
    --num-instances 2 \
    --pp-size 1 \
    --gpus 0,1 \
    --model /path/to/model \
    --profile-csv /path/to/ttft_profile.csv \
    --transport nvlink      # 或 pcie（默认）
```

脚本会拉起 macro 调度器、HTTP API server，以及每个 SP rank 一个 vLLM worker。
默认端口：macro 调度器 `17000`、API bridge `17001`、token 回传 `17002`、HTTP API
`18000`。等到 `GET /v1/models` 返回 200 即可发送请求。

`--profile-csv` 可选，格式为 `prompt_len,avg_ttft_ms`；提供时调度器按等时切分，
否则按等长切分。可在起栈前用单实例 profiler 生成：

```bash
python scripts/pipesp/profile_ttft.py \
    --model /path/to/model \
    --block-size 128 --max-len 16384 --num-runs 3 \
    --output results/ttft_profile.csv
```

它按 prompt 长度逐行追加，中断后重跑会跳过已完成的长度（`--reset` 重测）。

### 多节点

每个节点都运行 `launch_pipesp_multinode.sh`。PP stage 跨节点切分（`pp_size`
必须能被 `nnodes` 整除）；每个节点承载 `pp_size / nnodes` 个 stage，每个本地
stage 上跑 `num_instances` 个 SP 实例，`--gpus` 给出
`(pp_size / nnodes) * num_instances` 张本地卡。

```bash
# Head 节点：跑 macro 调度器、API server 和 head 实例
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 0 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.1 \
    --num-instances 2 --pp-size 4 --gpus 0,1,2,3 \
    --model /path/to/model --profile-csv /path/to/ttft_profile.csv

# Worker 节点：只跑 headless 实例
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 1 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.2 \
    --num-instances 2 --pp-size 4 --gpus 4,5,6,7 \
    --model /path/to/model
```

HTTP API 由 head 节点提供，端口 `--api-port`（默认 `18000`）。按集群互联设置
`--nccl-ifname` / `--nccl-ib-disable`。

### 发送请求

```bash
python scripts/pipesp/send_request.py \
    --model /path/to/model --prompt-len 8192
```

## 引用

如果 PipeSP 对你的研究有帮助，请引用我们在 PPoPP 2027 录用的论文：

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

## 致谢

PipeSP 构建在 [vLLM](https://github.com/vllm-project/vllm) 之上。感谢 vLLM
项目与社区提供的服务栈。本仓库以 Apache-2.0 许可证发布，详见 `LICENSE`。
