#!/usr/bin/env bash
# launch_pipesp.sh — start scheduler + api_server + N instance_entrypoints
# GPU allocation: gpu_id(inst_i, pp_k) = pp_k * N + i
# KV transport backend: --transport pcie (default, 2-hop shm) | nvlink (same node, no offload)

set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

NUM_INSTANCES=2
PP_SIZE=1
GPUS=""
MODEL=""
BASE_PORT=8200
DAEMON_BASE_PORT=15400
MACRO_PORT=17000
API_BRIDGE_PORT=17001
TOKEN_PORT=17002
API_PORT=18000
PROFILE_CSV=""
BLOCK_SIZE=128
MIN_ADAPTIVE_LEN=2048
LOG_DIR="./logs/pp"
NODE_ID=0
SCHEDULER_WAIT_SECS=30
TRANSPORT="pcie"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --num-instances)    NUM_INSTANCES="$2";    shift 2 ;;
        --pp-size)          PP_SIZE="$2";          shift 2 ;;
        --gpus)             GPUS="$2";             shift 2 ;;
        --model)            MODEL="$2";            shift 2 ;;
        --base-port)        BASE_PORT="$2";        shift 2 ;;
        --daemon-base-port) DAEMON_BASE_PORT="$2"; shift 2 ;;
        --macro-port)       MACRO_PORT="$2";       shift 2 ;;
        --api-bridge-port)  API_BRIDGE_PORT="$2";  shift 2 ;;
        --token-port)       TOKEN_PORT="$2";       shift 2 ;;
        --api-port)         API_PORT="$2";         shift 2 ;;
        --profile-csv)      PROFILE_CSV="$2";      shift 2 ;;
        --block-size)       BLOCK_SIZE="$2";       shift 2 ;;
        --min-adaptive-len) MIN_ADAPTIVE_LEN="$2"; shift 2 ;;
        --node-id)          NODE_ID="$2";          shift 2 ;;
        --log-dir)          LOG_DIR="$2";          shift 2 ;;
        --transport)        TRANSPORT="$2";        shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ "$TRANSPORT" != "pcie" && "$TRANSPORT" != "nvlink" ]]; then
    echo "[ERROR] --transport must be pcie or nvlink (got '$TRANSPORT')"
    exit 1
fi

if [[ -z "$MODEL" ]]; then
    echo "[ERROR] --model is required"
    exit 1
fi

IFS=',' read -ra GPU_LIST <<< "$GPUS"
EXPECT=$((NUM_INSTANCES * PP_SIZE))
if [[ ${#GPU_LIST[@]} -ne $EXPECT ]]; then
    echo "[ERROR] --gpus must have num_instances*pp_size=$EXPECT GPUs (got ${#GPU_LIST[@]}: $GPUS)"
    exit 1
fi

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
check_port_free "$MACRO_PORT"
check_port_free "$API_BRIDGE_PORT"
check_port_free "$TOKEN_PORT"
check_port_free "$API_PORT"
for ((i=0; i<NUM_INSTANCES; i++)); do
    check_port_free $((BASE_PORT + i))
    for ((k=0; k<PP_SIZE; k++)); do
        check_port_free $((DAEMON_BASE_PORT + (k * NUM_INSTANCES + i) * 2))
    done
done

# Remove stale same-name shm segments left by a previous crash
for ((k=0; k<PP_SIZE; k++)); do
    shm="pipesp_shm_pp${k}_node${NODE_ID}"
    echo "$shm" >> "$LOG_DIR/shms.txt"
    if [[ -e "/dev/shm/$shm" ]]; then
        echo "[pre] removing stale /dev/shm/$shm"
        rm -f "/dev/shm/$shm"
    fi
done

PYTHON="${PYTHON:-python}"
MACRO_ADDR="tcp://127.0.0.1:${MACRO_PORT}"
SCHEDULER_BRIDGE_ADDR="tcp://127.0.0.1:${API_BRIDGE_PORT}"
TOKEN_ADDR="tcp://127.0.0.1:${TOKEN_PORT}"

echo "============================================================"
echo " PipeSP Launch  num_instances=$NUM_INSTANCES pp_size=$PP_SIZE"
echo " GPUs:             $GPUS  (gpu = pp_k*N + i)"
echo " Model:            $MODEL"
echo " Transport:        $TRANSPORT"
echo " Scheduler ZMQ:    $MACRO_ADDR  (expect $EXPECT registrations)"
echo " api↔sched bridge: $SCHEDULER_BRIDGE_ADDR"
echo " token PULL:       $TOKEN_ADDR"
echo " HTTP API:         http://127.0.0.1:${API_PORT}"
echo " Profile CSV:      ${PROFILE_CSV:-<none>}"
echo " Block size:       $BLOCK_SIZE"
echo " Scheduler wait:   ${SCHEDULER_WAIT_SECS}s"
echo " Log dir:          $LOG_DIR"
echo "============================================================"

# ── 1. scheduler ──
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

# ── 2. api_server ──
"$PYTHON" -m vllm.pipesp.api_server \
    --api-port "$API_PORT" \
    --scheduler-addr "$SCHEDULER_BRIDGE_ADDR" \
    --token-port "$TOKEN_PORT" \
    --model "$MODEL" \
    > "$LOG_DIR/api_server.log" 2>&1 &
API_PID=$!
echo "$API_PID" >> "$LOG_DIR/pids.txt"
echo "[api_server] PID=$API_PID"

# ── 3. N entrypoints, each sees K GPUs ──
for ((i=0; i<NUM_INSTANCES; i++)); do
    gpu_csv=""
    for ((k=0; k<PP_SIZE; k++)); do
        gpu_idx=$((k * NUM_INSTANCES + i))
        gpu="${GPU_LIST[$gpu_idx]}"
        if [[ -z "$gpu_csv" ]]; then
            gpu_csv="$gpu"
        else
            gpu_csv="${gpu_csv},${gpu}"
        fi
    done

    entry_port=$((BASE_PORT + i))
    echo "[inst ${i}] CUDA_VISIBLE_DEVICES=$gpu_csv entry=:$entry_port"

    CUDA_VISIBLE_DEVICES="$gpu_csv" \
    VLLM_INSTANCE_ID="$i" \
    PIPESP_MACRO_ADDR="$MACRO_ADDR" \
    PIPESP_NUM_INSTANCES="$NUM_INSTANCES" \
    PIPESP_DAEMON_BASE_PORT="$DAEMON_BASE_PORT" \
    PIPESP_INSTANCE_PORT="$entry_port" \
    PIPESP_PP_SIZE="$PP_SIZE" \
    PIPESP_NODE_ID="$NODE_ID" \
    PIPESP_DAEMON_HOST="127.0.0.1" \
    PIPESP_TRANSPORT="$TRANSPORT" \
    "$PYTHON" -m vllm.pipesp.instance_entrypoint \
        --model "$MODEL" \
        --instance-id "$i" \
        --listen-port "$entry_port" \
        --token-addr "$TOKEN_ADDR" \
        --block-size "$BLOCK_SIZE" \
        --max-num-batched-tokens 40960 \
        --pipeline-parallel-size "$PP_SIZE" \
        > "$LOG_DIR/inst_${i}.log" 2>&1 &

    pid=$!
    echo "$pid" >> "$LOG_DIR/pids.txt"
    echo "[inst ${i}] PID=$pid"
done

# ── 4. health ──
echo ""
echo "Waiting for api_server /v1/models 200 (expect $EXPECT daemon registrations)..."
for _ in $(seq 1 120); do
    if curl -sf -o /dev/null --max-time 2 \
            "http://127.0.0.1:${API_PORT}/v1/models" 2>/dev/null; then
        echo ""
        echo "============================================================"
        echo " PipeSP up: N=$NUM_INSTANCES K=$PP_SIZE  total=$EXPECT  transport=$TRANSPORT"
        echo " HTTP API:  http://127.0.0.1:${API_PORT}"
        echo " Stop:      kill \$(cat $LOG_DIR/pids.txt)"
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
