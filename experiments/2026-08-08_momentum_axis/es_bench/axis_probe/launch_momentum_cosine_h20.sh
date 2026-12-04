#!/usr/bin/env bash
# Run Countdown with momentum-cosine Tilt and optionally stream metrics to SwanLab.
set -uo pipefail
cd "$(dirname "$0")"                       # axis_probe
source env.sh

MODEL="${MODEL:-/root/autodl-tmp/ES-zero-order-RL/Qwen2.5-3B-Instruct}"
UPDATE_ARGS=()
DEFAULT_TAG=countdown_3b_momentum_cosine_swanlab
if [[ "${SCALED_MOMENTUM_UPDATE:-0}" == "1" ]]; then
  UPDATE_ARGS=(--scaled_momentum_update)
  DEFAULT_TAG+=_scaled_update
fi
TAG="${TAG:-$DEFAULT_TAG}"
GPU="${GPU:-0}"
TP="${TP:-1}"
N="${N:-30}"
B="${B:-100}"
STEPS="${STEPS:-100}"
SIGMA="${SIGMA:-1e-3}"
ALPHA="${ALPHA:-5e-4}"
MINI_BATCH="${MINI_BATCH:-64}"
MAXTOK="${MAXTOK:-2048}"
EVAL_EVERY="${EVAL_EVERY:-10}"
EVAL_CAP="${EVAL_CAP:-300}"
MEM_UTIL="${MEM_UTIL:-0.70}"
KAPPA_MAX="${KAPPA_MAX:-0.05}"
KAPPA_MIN="${KAPPA_MIN:-0.01}"
COSINE_LO="${COSINE_LO:-0.0}"
COSINE_HI="${COSINE_HI:-1.0}"
MOM_BETA="${MOM_BETA:-0.9}"
LOG_DIR="logs/${TAG}"
RESULT_DIR="results/${TAG}"
mkdir -p "$LOG_DIR" "$RESULT_DIR"

SWANLAB_ARGS=()
if [[ "${SWANLAB:-1}" == "1" ]]; then
  SWANLAB_ARGS=(--swanlab)
  [[ -n "${SWANLAB_PROJECT:-}" ]] && SWANLAB_ARGS+=(--swanlab_project "$SWANLAB_PROJECT")
  [[ -n "${SWANLAB_WORKSPACE:-}" ]] && SWANLAB_ARGS+=(--swanlab_workspace "$SWANLAB_WORKSPACE")
  [[ -n "${SWANLAB_EXPERIMENT:-}" ]] && SWANLAB_ARGS+=(--swanlab_experiment "$SWANLAB_EXPERIMENT")
fi

# The launcher passes these names as CLI arguments. SwanLab's settings parser
# also reads the environment and expects a structured value for SWANLAB_PROJECT.
env -u SWANLAB_PROJECT -u SWANLAB_WORKSPACE -u SWANLAB_EXPERIMENT \
  "$P4_PY" src/es_train_axis.py \
  --variant momentum_cosine_tilt --dataset countdown --pop_seed "${SEED:-0}" \
  --population_size "$N" --batch "$B" --num_steps "$STEPS" \
  --sigma "$SIGMA" --alpha "$ALPHA" --max_tokens "$MAXTOK" \
  --tilt_kappa "$KAPPA_MAX" --tilt_kappa_min "$KAPPA_MIN" \
  --momentum_cosine_lo "$COSINE_LO" --momentum_cosine_hi "$COSINE_HI" \
  --tilt_mom_beta "$MOM_BETA" --tilt_warmup "${TILT_WARMUP:-1}" \
  --eval_interval "$EVAL_EVERY" --eval_cap "$EVAL_CAP" --eval_final \
  --mini_batch "$MINI_BATCH" --gpu "$GPU" --tensor_parallel_size "$TP" \
  --gpu_mem_util "$MEM_UTIL" --out_prefix "$RESULT_DIR/momentum_cosine_tilt_N${N}_B${B}_s${SEED:-0}" \
  "${UPDATE_ARGS[@]}" "${SWANLAB_ARGS[@]}" > "$LOG_DIR/train.log" 2>&1
rc=$?
echo "momentum_cosine_tilt exit=$rc log=$LOG_DIR/train.log results=$RESULT_DIR"
exit "$rc"
