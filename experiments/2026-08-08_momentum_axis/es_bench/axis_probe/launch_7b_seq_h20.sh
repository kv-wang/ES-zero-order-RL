#!/usr/bin/env bash
# Countdown on Qwen2.5-7B-Instruct, single H20, three arms run SERIALLY:
#   vanilla  ->  tiltadapt  ->  tiltadaptinv
# Every flag other than the model and ES_MEM_UTIL is the 3B countdown H20 setup
# (N=30 B=100 steps=100 sigma=1e-3 alpha=5e-4 maxtok=2048 mini_batch=64 eval every 10 steps cap 300,
# kappa in [0.01,0.05], corr map [0,0.5], beta=0.9, warmup=1, seed 0): this script only calls
# launch_vanilla_h20.sh / launch_tilt_adaptive_h20.sh with MODEL and TAG pointed at 7B.
#
# WHY ES_MEM_UTIL=0.30 (3B used 0.70)
# -----------------------------------
# ES keeps an fp32 copy of every weight (es_worker._es_base) and the tilt arms add an fp32 momentum
# buffer (axis_worker._mom). Both are allocated AFTER vLLM sizes itself, so they sit outside
# gpu_memory_utilization. On a 97.9 GB card at 7B (7.62e9 params):
#   vLLM at util u ............ u * 97.9 GB   (bf16 weights 15.2 GB + KV + activations)
#   _es_base fp32 ............. 30.5 GB
#   _mom fp32 (tilt only) ..... 30.5 GB
#   per-tensor temporaries .... ~5 GB         (fp32 noise + delta for the 152064x3584 embedding)
# tilt needs u*97.9 + 66 <= ~96  ->  u <= 0.30. All three arms use the SAME util so their KV budgets
# (and therefore batching) match; vanilla would fit a larger one but is kept equal on purpose.
#
#   SMOKE=1 ./launch_7b_seq_h20.sh                 # every arm, 3 steps at N=8 B=16, checks memory fits
#   ARMS="tiltadapt" SMOKE=1 ./launch_7b_seq_h20.sh
#   ./launch_7b_seq_h20.sh                         # full run, all three arms
#   ARMS="tiltadapt tiltadaptinv" ./launch_7b_seq_h20.sh
#
# Re-runnable: each arm is skipped if its *_summary.json already exists, so after a container
# restart just run it again -- finished arms are kept, the interrupted arm restarts from step 0.
set -uo pipefail
cd "$(dirname "$0")"                                   # axis_probe dir

export MODEL="${MODEL:-/root/autodl-tmp/ES-zero-order-RL/Qwen2.5-7B-Instruct}"
export TAG="${TAG:-countdown_7b_N30_B100_h20}"
export ES_MEM_UTIL="${ES_MEM_UTIL:-0.30}"
ARMS="${ARMS:-vanilla tiltadapt tiltadaptinv}"

LOGS="logs/${TAG}"; [[ "${SMOKE:-0}" == "1" ]] && LOGS="logs/${TAG}_seq_smoke"
mkdir -p "$LOGS"
SEQ="$LOGS/seq.log"
say() { echo "[$(date +%F_%T)] $*" | tee -a "$SEQ"; }

[[ -d "$MODEL" ]] || { say "ABORT: MODEL dir $MODEL not found"; exit 2; }
say "7B countdown, arms: $ARMS | model=$MODEL | tag=$TAG | ES_MEM_UTIL=$ES_MEM_UTIL | smoke=${SMOKE:-0}"

declare -A rc
for arm in $ARMS; do
  say "==== ARM $arm START ===="
  case "$arm" in
    vanilla)       bash launch_vanilla_h20.sh ;;
    tiltadapt)     INVERT=0 bash launch_tilt_adaptive_h20.sh ;;
    tiltadaptinv)  INVERT=1 bash launch_tilt_adaptive_h20.sh ;;
    *) say "unknown arm $arm"; rc[$arm]=64; continue ;;
  esac
  rc[$arm]=$?
  say "==== ARM $arm END rc=${rc[$arm]} ===="
  sleep 20                                             # let the GPU release memory before the next arm's 5 GB check
done

say "ALL DONE: $(for a in $ARMS; do printf '%s=rc%s ' "$a" "${rc[$a]:-?}"; done)"
