<!-- markdownlint-disable MD001 MD041 -->
<h2 align="center">
PipeSP：基于流水化序列并行的近零通信开销 LLM 预填充
</h2>

<p align="center">
| <a href="README.md">English</a> | <b>简体中文</b> |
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

**PipeSP**（Pipelined Sequence Parallelism）是一个构建在 [vLLM](https://github.com/vllm-project/vllm) 之上的序列并行预填充引擎，旨在为长上下文 LLM 预填充实现近零通信开销。PipeSP 将单条长 prompt 切分到多个序列并行（SP）rank 上，并按层流水地传输 KV cache——将上游 KV 通信与本地注意力及 FFN 计算深度重叠，从而显著降低首 token 时延（TTFT）并最大化吞吐量。

> 相关论文将于近期发布至 arXiv。

核心设计：

- **请求级序列并行与自适应等时切分。** macro 调度器将长 prompt 切分为块对齐的若干段，并向每个 SP rank 下发子请求。加载离线 TTFT profile 后，调度器会结合注意力随前缀长度二次增长的开销计算等时切分点，实现跨卡负载均衡（未提供 profile 时退化为等长切分）。
- **逐层流水 KV 传输。** 上游 rank 每完成一层计算即通知下游；下游在继续自身计算的同时异步拉取该层 KV，将通信开销隐藏在计算之后。
- **双池 KV 内存布局。** 注意力层按奇偶分组，每组维护一个 arena，由共享前缀区（层间乒乓轮换）与每层一块 full 切片组成，有效控制显存开销。
- **可插拔 `pcie` / `nvlink` 传输后端。** `pcie` 通过 pinned 共享内存（`/dev/shm`）中转，适用于 PCIe 互联 GPU；`nvlink` 由下游直接通过 CUDA IPC 与 `cudaMemcpyPeerAsync` 从源 GPU 拉取。

## 快速开始

### 环境依赖

- Python 3.12
- CUDA 13.0
- GPU 数量：共 `sp_size × pp_size` 张

### 安装

```bash
git clone https://github.com/MLSysU/PipeSP.git
cd PipeSP

conda create -n pipesp python=3.12 -y
conda activate pipesp

pip install uv

# 可选：复用 vLLM 预编译 wheel，跳过本地 C++/CUDA 编译。
# export VLLM_USE_PRECOMPILED=1
# export VLLM_PRECOMPILED_WHEEL_COMMIT=2cf0a6915ce544dc493a0990f2ea38d81601128a

uv pip install -e .
```

### Profile TTFT

如需启用基于 profile 的自适应等时切分，可先在目标模型与 GPU 上运行一次单实例 profiler，生成 `prompt_len,avg_ttft_ms` 格式的 CSV：

```bash
mkdir -p results
python scripts/pipesp/profile_ttft.py \
    --model /path/to/model \
    --block-size 128 --max-len 16384 --num-runs 3 \
    --output results/ttft_profile.csv
```

脚本按 prompt 长度逐行追加并立即落盘；若中途中断，重跑会自动跳过已完成的长度（传入 `--reset` 可重新测试）。

### 单节点启动

```bash
bash scripts/pipesp/launch_pipesp.sh \
    --num-instances 2 \
    --pp-size 1 \
    --gpus 0,1 \
    --model /path/to/model \
    --profile-csv results/ttft_profile.csv \
    --transport nvlink      # 或 pcie（默认）
```

省略 `--profile-csv` 时默认采用等长切分。脚本会自动拉起 macro 调度器、HTTP API 服务，以及每个 SP rank 对应的 vLLM worker：

- **默认端口**：macro 调度器 `17000`、API bridge `17001`、token 回传 `17002`、HTTP API `18000`。
- **就绪检查**：启动脚本会等待 `GET /v1/models` 返回 `200`（亦可手动执行 `curl http://127.0.0.1:18000/v1/models` 确认）。
- **停止服务**：`kill $(cat logs/pp/pids.txt)`（可通过 `--log-dir` 自定义日志目录）。

### 发送请求

`send_request.py` 会向运行中的 HTTP API 服务发送预填充请求（固定 `max_tokens=1`）：

```bash
# 按指定长度生成确定性 token-id prompt
python scripts/pipesp/send_request.py \
    --model /path/to/model --prompt-len 8192

# 或直接传入文本 prompt（读取文件可使用 --prompt-file）
python scripts/pipesp/send_request.py \
    --model /path/to/model --prompt "Explain pipelined sequence parallelism."
```

### 多节点部署

在每个节点上运行 `launch_pipesp_multinode.sh`。PP stage 跨节点切分（`pp_size` 须能被 `nnodes` 整除），同 stage 内的 SP rank 保持在节点内。每个节点承载 `pp_size / nnodes` 个本地 stage，每个 stage 运行 `num_instances` 个 SP 实例，`--gpus` 需列出 `(pp_size / nnodes) × num_instances` 张本地 GPU。

```bash
# Head 节点：启动 macro 调度器、HTTP API 服务与 head 实例
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 0 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.1 \
    --num-instances 2 --pp-size 4 --gpus 0,1,2,3 \
    --model /path/to/model --profile-csv results/ttft_profile.csv

# Worker 节点：仅启动 headless 实例
bash scripts/pipesp/launch_pipesp_multinode.sh \
    --nnodes 2 --node-rank 1 \
    --master-addr 10.0.0.1 --host-ip 10.0.0.2 \
    --num-instances 2 --pp-size 4 --gpus 4,5,6,7 \
    --model /path/to/model
```

HTTP API 由 head 节点在 `--api-port`（默认 `18000`）提供；请按集群互联环境配置 `--nccl-ifname` 与 `--nccl-ib-disable`。

## 致谢

PipeSP 构建在 [vLLM](https://github.com/vllm-project/vllm) 之上。感谢 vLLM 团队与开源社区提供的推理服务栈。本仓库基于 Apache-2.0 许可证开源，详见 [LICENSE](LICENSE)。
