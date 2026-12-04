#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
source axis_probe/env.sh

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

MODEL="${MODEL:-/root/autodl-tmp/ES-zero-order-RL/Qwen2.5-3B-Instruct}"
GPU="${GPU:-0}"
TP="${TP:-1}"
SEED="${SEED:-0}"
N="${N:-30}"
B="${B:-100}"
STEPS="${STEPS:-100}"
SIGMA="${SIGMA:-1e-3}"
ALPHA="${ALPHA:-5e-4}"
MINI_BATCH="${MINI_BATCH:-64}"
MAXTOK="${MAXTOK:-2048}"
EVAL_CAP="${EVAL_CAP:-300}"
EVAL_EVERY="${EVAL_EVERY:-10}"
ES_MEM_UTIL="${ES_MEM_UTIL:-0.70}"
LAMBDA_MIN="${LAMBDA_MIN:-0.5}"
LAMBDA_MAX="${LAMBDA_MAX:-2.0}"
REGRESSION_DECAY="${REGRESSION_DECAY:-0.8}"
MOM_BETA="${MOM_BETA:-0.9}"
TILT_WARMUP="${TILT_WARMUP:-1}"

TAG="${TAG_MODEL:-countdown_3b}_N${N}_B${B}${RUN_SUFFIX:-}"
PREFIX="axis_probe/results/${TAG}/regression_tilt_N${N}_B${B}_s${SEED}"
LOG_DIR="axis_probe/logs/${TAG}/regression_tilt_N${N}_B${B}_s${SEED}"
mkdir -p "$(dirname "$PREFIX")" "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/train.log"
MEM_CSV="$LOG_DIR/gpu_mem.csv"
SUMMARY="${PREFIX}_summary.json"

if [[ -s "$SUMMARY" ]]; then
  echo "Refusing to overwrite existing result: $SUMMARY" >&2
  exit 2
fi

if [[ ! -d "$MODEL" || ! -s "$MODEL/config.json" ]]; then
  echo "Model directory is missing or incomplete: $MODEL" >&2
  exit 2
fi

if [[ ! -s ../../../countdown/data/countdown.json ]]; then
  echo "Countdown training data is missing." >&2
  exit 2
fi

used="$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)"
if (( used > 5000 )); then
  echo "GPU $GPU already has $used MiB allocated. Refusing to start alongside another workload." >&2
  exit 3
fi

cat > "$LOG_DIR/config.txt" <<EOF
model=$MODEL
gpu=$GPU
tensor_parallel_size=$TP
population_size=$N
batch=$B
num_steps=$STEPS
pop_seed=$SEED
sigma=$SIGMA
alpha=$ALPHA
mini_batch=$MINI_BATCH
max_tokens=$MAXTOK
eval_interval=$EVAL_EVERY
eval_cap=$EVAL_CAP
gpu_mem_util=$ES_MEM_UTIL
regression_lambda_min=$LAMBDA_MIN
regression_lambda_max=$LAMBDA_MAX
regression_decay=$REGRESSION_DECAY
tilt_mom_beta=$MOM_BETA
tilt_warmup=$TILT_WARMUP
EOF

echo "phase,timestamp,mem_used_mib" > "$MEM_CSV"
(while true; do
  mem="$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ "${mem:-0}" =~ ^[0-9]+$ ]]; then
    echo "regression_tilt,$(date +%s),$mem" >> "$MEM_CSV"
  fi
  sleep 10
done) &
SAMPLER_PID=$!
trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT

echo "Starting Regression Tilt. Config: $LOG_DIR/config.txt"
CUDA_VISIBLE_DEVICES="$GPU" "$P4_PY" axis_probe/src/es_train_axis.py \
  --variant regression_tilt \
  --dataset countdown \
  --population_size "$N" \
  --batch "$B" \
  --num_steps "$STEPS" \
  --pop_seed "$SEED" \
  --sigma "$SIGMA" \
  --alpha "$ALPHA" \
  --max_tokens "$MAXTOK" \
  --mini_batch "$MINI_BATCH" \
  --tilt_mom_beta "$MOM_BETA" \
  --tilt_warmup "$TILT_WARMUP" \
  --regression_lambda_min "$LAMBDA_MIN" \
  --regression_lambda_max "$LAMBDA_MAX" \
  --regression_decay "$REGRESSION_DECAY" \
  --eval_interval "$EVAL_EVERY" \
  --eval_final \
  --eval_cap "$EVAL_CAP" \
  --gpu "$GPU" \
  --tensor_parallel_size "$TP" \
  --gpu_mem_util "$ES_MEM_UTIL" \
  --out_prefix "$PREFIX" 2>&1 | tee "$TRAIN_LOG"
