#!/usr/bin/env bash
# launch_pipesp_multinode.sh — multi-node version of launch_pipesp.sh
#
# Topology: SP=num_instances instances, each with PP=pp_size pipelines. Node
# boundaries are cut along PP (SP prefers same node): pp_size must divide by
# nnodes; each machine hosts local_pp = pp_size / nnodes stages, SP instances
# co-located per stage. Thus local GPU count = local_pp * num_instances.
#
# Global PP stage numbering: local stage lk(0..local_pp-1) on node_rank
#   -> global_stage = node_rank * local_pp + lk
# CUDA_VISIBLE_DEVICES for local instance i (in increasing local stage = PP
#   local_rank order): gpu(lk, i) = GPU_LIST[lk * num_instances + i]
# Identical to single-node gpu = pp_k*N + i, except pp_k spans the local range.
#
# Each instance is a separate torch.distributed PP group and needs its own master_port
#   -> instance i uses MASTER_PORT_BASE + i.
#
# Usage (compare the vllm serve multi-node mp doc docs/serving/parallelism_scaling.md):
#   # Head node (node 0: runs scheduler + api_server + N head instances)
#   bash launch_pipesp_multinode.sh --nnodes 2 --node-rank 0 \
#       --master-addr 10.0.0.1 --host-ip 10.0.0.1 \
#       --num-instances 2 --pp-size 4 --gpus 0,1,2,3
#   # Worker node (node 1: runs N headless instances)
#   bash launch_pipesp_multinode.sh --nnodes 2 --node-rank 1 \
#       --master-addr 10.0.0.1 --host-ip 10.0.0.2 \
#       --num-instances 2 --pp-size 4 --gpus 4,5,6,7
#
# Defaults target Qwen3-30B-A3B (YaRN 131k context; compare single-node equivalent):
#   VLLM_USE_V2_MODEL_RUNNER=1 CUDA_VISIBLE_DEVICES=4,5,6,7 \
#     vllm serve /path/to/model \
#       --pipeline-parallel-size 4 --tensor-parallel-size 1 \
#       --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":40960,"rope_theta":1000000}}' \
#       --max-model-len 131073 --max-num-batched-tokens 131072 --block-size 512 \
#       --enforce-eager --gpu-memory-utilization 0.9 --no-enable-prefix-caching
# Override model-related options: --model / --hf-overrides / --max-model-len / --gpu-memory-utilization

set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

# ── Multi-node settings ──
NNODES=2
NODE_RANK=0
MASTER_ADDR="127.0.0.1"
MASTER_PORT_BASE=29500
HOST_IP=""                    # This node's externally reachable IP (feeds daemon_host / VLLM_HOST_IP); empty = MASTER_ADDR
NCCL_SOCKET_IFNAME="eth0"
NCCL_IB_DISABLE=1

# ── Scale ──
NUM_INSTANCES=8               # SP size
PP_SIZE=2                     # Global pipeline-parallel size
GPUS=""                       # Local GPU list; count must be = (PP_SIZE/NNODES)*NUM_INSTANCES

# ── Model / ports / misc ──
MODEL=""
BASE_PORT=8200
DAEMON_BASE_PORT=15400
MACRO_PORT=17000
API_BRIDGE_PORT=17001
TOKEN_PORT=17002
API_PORT=18000
PROFILE_CSV="result/ttft_profile_30BA3b.csv"
BLOCK_SIZE=512
MAX_NUM_BATCHED_TOKENS=42000
MAX_NUM_SEQS=128
MAX_MODEL_LEN=131073
GPU_MEMORY_UTILIZATION=0.95
# Qwen3-30B-A3B YaRN extended to 131k context (compare vllm serve --hf-overrides).
HF_OVERRIDES='{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":40960,"rope_theta":1000000}}'
MIN_ADAPTIVE_LEN=8193
LOG_DIR="./logs/pp"
SCHEDULER_WAIT_SECS=120

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nnodes)            NNODES="$2";            shift 2 ;;
        --node-rank)         NODE_RANK="$2";         shift 2 ;;
        --master-addr)       MASTER_ADDR="$2";       shift 2 ;;
        --master-port-base)  MASTER_PORT_BASE="$2";  shift 2 ;;
        --host-ip)           HOST_IP="$2";           shift 2 ;;
        --nccl-ifname)       NCCL_SOCKET_IFNAME="$2"; shift 2 ;;
        --nccl-ib-disable)   NCCL_IB_DISABLE="$2";   shift 2 ;;
        --num-instances)     NUM_INSTANCES="$2";     shift 2 ;;
        --pp-size)           PP_SIZE="$2";           shift 2 ;;
        --gpus)              GPUS="$2";              shift 2 ;;
        --model)             MODEL="$2";             shift 2 ;;
        --base-port)         BASE_PORT="$2";         shift 2 ;;
        --daemon-base-port)  DAEMON_BASE_PORT="$2";  shift 2 ;;
        --macro-port)        MACRO_PORT="$2";        shift 2 ;;
        --api-bridge-port)   API_BRIDGE_PORT="$2";   shift 2 ;;
        --token-port)        TOKEN_PORT="$2";        shift 2 ;;
        --api-port)          API_PORT="$2";          shift 2 ;;
        --profile-csv)       PROFILE_CSV="$2";       shift 2 ;;
        --block-size)        BLOCK_SIZE="$2";        shift 2 ;;
        --max-num-batched-tokens) MAX_NUM_BATCHED_TOKENS="$2"; shift 2 ;;
        --max-num-seqs)      MAX_NUM_SEQS="$2";      shift 2 ;;
        --max-model-len)     MAX_MODEL_LEN="$2";     shift 2 ;;
        --hf-overrides)      HF_OVERRIDES="$2";      shift 2 ;;
        --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
        --min-adaptive-len)  MIN_ADAPTIVE_LEN="$2";  shift 2 ;;
        --log-dir)           LOG_DIR="$2";           shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[[ -z "$HOST_IP" ]] && HOST_IP="$MASTER_ADDR"

if [[ -z "$MODEL" ]]; then
    echo "[ERROR] --model is required"
    exit 1
fi

# ── Validate topology ──
if (( PP_SIZE % NNODES != 0 )); then
    echo "[ERROR] pp_size=$PP_SIZE must be divisible by nnodes=$NNODES"
    exit 1
fi
LOCAL_PP=$((PP_SIZE / NNODES))
EXPECT_LOCAL_GPUS=$((LOCAL_PP * NUM_INSTANCES))

IFS=',' read -ra GPU_LIST <<< "$GPUS"
if [[ ${#GPU_LIST[@]} -ne $EXPECT_LOCAL_GPUS ]]; then
    echo "[ERROR] --gpus must have local_pp*num_instances=$EXPECT_LOCAL_GPUS GPUs on this node"
    echo "        (local_pp = pp_size/nnodes = $PP_SIZE/$NNODES = $LOCAL_PP; got ${#GPU_LIST[@]}: $GPUS)"
    exit 1
fi
if (( NODE_RANK >= NNODES )); then
    echo "[ERROR] node_rank=$NODE_RANK must be < nnodes=$NNODES"
    exit 1
fi

IS_MASTER=false
(( NODE_RANK == 0 )) && IS_MASTER=true

MACRO_ADDR="tcp://${MASTER_ADDR}:${MACRO_PORT}"
SCHEDULER_BRIDGE_ADDR="tcp://${MASTER_ADDR}:${API_BRIDGE_PORT}"
TOKEN_ADDR="tcp://${MASTER_ADDR}:${TOKEN_PORT}"

PYTHON="${PYTHON:-python}"

mkdir -p "$LOG_DIR"
> "$LOG_DIR/pids.txt"
> "$LOG_DIR/shms.txt"

check_port_free() {
    local port=$1
    if (echo > "/dev/tcp/127.0.0.1/${port}") 2>/dev/null; then
        echo "[ERROR] port ${port} already in use; stop the previous run first"
        exit 1
    fi
}

# Only the master node checks/holds scheduler-related ports
if $IS_MASTER; then
    check_port_free "$MACRO_PORT"
    check_port_free "$API_BRIDGE_PORT"
    check_port_free "$TOKEN_PORT"
    check_port_free "$API_PORT"
fi
for ((i=0; i<NUM_INSTANCES; i++)); do
    $IS_MASTER && check_port_free $((BASE_PORT + i))
    for ((lk=0; lk<LOCAL_PP; lk++)); do
        global_stage=$((NODE_RANK * LOCAL_PP + lk))
        check_port_free $((DAEMON_BASE_PORT + (global_stage * NUM_INSTANCES + i) * 2))
    done
done

# Remove stale shm for each stage hosted on this node (shm names include node_id, so machines are isolated)
for ((lk=0; lk<LOCAL_PP; lk++)); do
    global_stage=$((NODE_RANK * LOCAL_PP + lk))
    shm="pipesp_shm_pp${global_stage}_node${NODE_RANK}"
    echo "$shm" >> "$LOG_DIR/shms.txt"
    if [[ -e "/dev/shm/$shm" ]]; then
        echo "[pre] removing stale /dev/shm/$shm"
        rm -f "/dev/shm/$shm"
    fi
done

echo "============================================================"
echo " PipeSP Multinode  node_rank=$NODE_RANK/$NNODES  master=$MASTER_ADDR"
echo " SP(num_instances)=$NUM_INSTANCES  PP=$PP_SIZE  local_pp=$LOCAL_PP"
echo " local GPUs:       $GPUS  (gpu = local_pp_k*N + i)"
echo " host_ip:          $HOST_IP  (daemon_host / VLLM_HOST_IP)"
echo " Model:            $MODEL"
echo " max_model_len:    $MAX_MODEL_LEN  gpu_mem_util=$GPU_MEMORY_UTILIZATION  block=$BLOCK_SIZE"
echo " hf_overrides:     $HF_OVERRIDES"
echo " Scheduler ZMQ:    $MACRO_ADDR  (expect $((NUM_INSTANCES * PP_SIZE)) registrations)"
if $IS_MASTER; then
echo " api↔sched bridge: $SCHEDULER_BRIDGE_ADDR"
echo " token PULL:       $TOKEN_ADDR"
echo " HTTP API:         http://${MASTER_ADDR}:${API_PORT}"
fi
echo " Log dir:          $LOG_DIR"
echo "============================================================"

# ── 1. scheduler + api_server (master node only) ──
if $IS_MASTER; then
    "$PYTHON" -m vllm.pipesp.macro_instance \
        --listen-port "$MACRO_PORT" \
        --api-bridge-port "$API_BRIDGE_PORT" \
        --num-instances "$NUM_INSTANCES" \
        --pp-size "$PP_SIZE" \
        --model "$MODEL" \
        --block-size "$BLOCK_SIZE" \
        --min-adaptive-len "$MIN_ADAPTIVE_LEN" \
        --profile-csv "$PROFILE_CSV" \
        > "$LOG_DIR/scheduler.log" 2>&1 &
    SCHED_PID=$!
    echo "$SCHED_PID" >> "$LOG_DIR/pids.txt"
    echo "[scheduler] PID=$SCHED_PID"

    ready=false
    for _ in $(seq 1 $((SCHEDULER_WAIT_SECS * 10))); do
        if (echo > "/dev/tcp/127.0.0.1/${MACRO_PORT}") 2>/dev/null \
           && (echo > "/dev/tcp/127.0.0.1/${API_BRIDGE_PORT}") 2>/dev/null; then
            ready=true; break
        fi
        if ! kill -0 "$SCHED_PID" 2>/dev/null; then
            echo "[ERROR] scheduler died. See $LOG_DIR/scheduler.log"; exit 1
        fi
        sleep 0.1
    done
    $ready || {
        echo "[ERROR] scheduler did not bind ports in ${SCHEDULER_WAIT_SECS}s"
        kill "$SCHED_PID" 2>/dev/null || true
        exit 1
    }

    "$PYTHON" -m vllm.pipesp.api_server \
        --api-port "$API_PORT" \
        --scheduler-addr "$SCHEDULER_BRIDGE_ADDR" \
        --token-port "$TOKEN_PORT" \
        --model "$MODEL" \
        > "$LOG_DIR/api_server.log" 2>&1 &
    API_PID=$!
    echo "$API_PID" >> "$LOG_DIR/pids.txt"
    echo "[api_server] PID=$API_PID"
else
    echo "[worker] node_rank=$NODE_RANK: waiting for master($MASTER_ADDR) scheduler to become ready..."
    ready=false
    for _ in $(seq 1 $((SCHEDULER_WAIT_SECS * 10))); do
        if (echo > "/dev/tcp/${MASTER_ADDR}/${MACRO_PORT}") 2>/dev/null; then
            ready=true; break
        fi
        sleep 0.1
    done
    $ready || { echo "[ERROR] cannot reach master scheduler ${MASTER_ADDR}:${MACRO_PORT}"; exit 1; }
fi

# ── 2. N instances: master=head(node_rank 0), others=headless worker ──
for ((i=0; i<NUM_INSTANCES; i++)); do
    gpu_csv=""
    for ((lk=0; lk<LOCAL_PP; lk++)); do
        gpu_idx=$((lk * NUM_INSTANCES + i))
        gpu="${GPU_LIST[$gpu_idx]}"
        if [[ -z "$gpu_csv" ]]; then gpu_csv="$gpu"; else gpu_csv="${gpu_csv},${gpu}"; fi
    done

    entry_port=$((BASE_PORT + i))
    inst_master_port=$((MASTER_PORT_BASE + i))
    echo "[inst ${i}] CUDA_VISIBLE_DEVICES=$gpu_csv node_rank=$NODE_RANK master_port=$inst_master_port"

    common_env=(
        CUDA_VISIBLE_DEVICES="$gpu_csv"
        VLLM_HOST_IP="$HOST_IP"
        NCCL_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME"
        NCCL_IB_DISABLE="$NCCL_IB_DISABLE"
        VLLM_INSTANCE_ID="$i"
        PIPESP_MACRO_ADDR="$MACRO_ADDR"
        PIPESP_NUM_INSTANCES="$NUM_INSTANCES"
        PIPESP_DAEMON_BASE_PORT="$DAEMON_BASE_PORT"
        PIPESP_PP_SIZE="$PP_SIZE"
        PIPESP_NODE_ID="$NODE_RANK"
        PIPESP_DAEMON_HOST="$HOST_IP"
        VLLM_USE_V2_MODEL_RUNNER=1
    )

    # Model/engine entrypoint args (shared by head and worker so ranks agree)
    model_args=(
        --model "$MODEL"
        --instance-id "$i"
        --listen-port "$entry_port"
        --token-addr "$TOKEN_ADDR"
        --block-size "$BLOCK_SIZE"
        --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-model-len "$MAX_MODEL_LEN"
        --hf-overrides "$HF_OVERRIDES"
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
        --pipeline-parallel-size "$PP_SIZE"
        --nnodes "$NNODES"
        --node-rank "$NODE_RANK"
        --master-addr "$MASTER_ADDR"
        --master-port "$inst_master_port"
    )

    if $IS_MASTER; then
        # head: runs ROUTER + AsyncLLM, node-rank 0
        env "${common_env[@]}" \
            PIPESP_INSTANCE_PORT="$entry_port" \
            "$PYTHON" -m vllm.pipesp.instance_entrypoint \
                "${model_args[@]}" \
                > "$LOG_DIR/inst_${i}.log" 2>&1 &
    else
        # worker: headless, runs only MultiprocExecutor for tail PP stages, no ROUTER
        env "${common_env[@]}" \
            "$PYTHON" -m vllm.pipesp.instance_entrypoint \
                "${model_args[@]}" \
                --headless \
                > "$LOG_DIR/inst_${i}.log" 2>&1 &
    fi

    pid=$!
    echo "$pid" >> "$LOG_DIR/pids.txt"
    echo "[inst ${i}] PID=$pid"
done

# ── 3. health ──
if $IS_MASTER; then
    echo ""
    echo "Waiting for api_server /v1/models 200 (expect $((NUM_INSTANCES * PP_SIZE)) registrations across $NNODES nodes)..."
    for _ in $(seq 1 120); do
        if curl -sf -o /dev/null --max-time 2 \
                "http://127.0.0.1:${API_PORT}/v1/models" 2>/dev/null; then
            echo ""
            echo "============================================================"
            echo " PipeSP up: SP=$NUM_INSTANCES PP=$PP_SIZE nnodes=$NNODES"
            echo " HTTP API:  http://${MASTER_ADDR}:${API_PORT}"
            echo " Stop:      bash scripts/pipesp/stop_with_macro.sh --log-dir $LOG_DIR"
            echo "============================================================"
            exit 0
        fi
        while read -r pid; do
            if ! kill -0 "$pid" 2>/dev/null; then
                echo "[ERROR] Process $pid died. Check logs in $LOG_DIR/"
                exit 1
            fi
        done < "$LOG_DIR/pids.txt"
        sleep 2
    done
    echo "[ERROR] Not healthy after 240s. Check $LOG_DIR/"
    exit 1
else
    echo ""
    echo "[worker] node_rank=$NODE_RANK: launched $NUM_INSTANCES headless instances, registered with master."
    echo "[worker] staying in foreground (Ctrl-C to exit); logs in $LOG_DIR/inst_*.log"
    wait
fi
