#!/usr/bin/env bash
# Vanilla ES baseline on THIS machine (H20), paired with tilt_N30_B100_kappa0.05_half0.3_s0.
#
# The 3B vanilla arm in results/countdown_3b_N30_B100/ ran on an H200 NVL; the tilt k0.05/half0.3
# arm ran here, and its step-0 fitness already differs from the H200 arms (0.0740 vs 0.0687)
# with identical seeds/data/weights -- greedy vLLM decoding is not bit-identical across GPUs.
# This arm gives the tilt arm a same-hardware control. Every flag matches the tilt arm except
# --variant and the tilt flags; results go to a separate _h20 dir so the H200 vanilla stays put.
#
#   SMOKE=1 ./launch_vanilla_h20.sh     # 2 steps, cap 50
#   ./launch_vanilla_h20.sh             # full run
#   MODEL=<hf dir> TAG=<new tag> ./launch_vanilla_h20.sh   # start ES from another checkpoint
set -uo pipefail
cd "$(dirname "$0")/.."                       # es_bench dir
source axis_probe/env.sh

GPU="${GPU:-0}"; TP="${TP:-1}"; SEED="${SEED:-0}"
N="${N:-30}"; B="${B:-100}"; STEPS="${STEPS:-100}"
EVAL_EVERY="${EVAL_EVERY:-10}"; EVAL_CAP="${EVAL_CAP:-300}"; MAXTOK="${MAXTOK:-2048}"
SIGMA="${SIGMA:-1e-3}"; ALPHA="${ALPHA:-5e-4}"; MINI_BATCH="${MINI_BATCH:-64}"
ES_MEM_UTIL="${ES_MEM_UTIL:-0.70}"; RHO_SPLITS="${RHO_SPLITS:-20}"

# TAG override: the default dir already holds the base-model vanilla summary, so a run from another
# starting checkpoint (MODEL=...) must pass its own TAG or the SKIP check below reports the old run.
TAG="${TAG:-countdown_3b_N${N}_B${B}_h20}"
if [[ "${SMOKE:-0}" == "1" ]]; then STEPS=2; EVAL_CAP=50; EVAL_EVERY=1; TAG="${TAG}_smoke"; fi
RES="axis_probe/results/${TAG}"; LOGS="axis_probe/logs/${TAG}"
mkdir -p "$RES" "$LOGS"
DRIVER="$LOGS/driver.log"
prefix="vanilla_N${N}_B${B}_s${SEED}"
say() { echo "[$(date +%F_%T)] $*" | tee -a "$DRIVER"; }

say "vanilla @ $(nvidia-smi --id="$GPU" --query-gpu=name --format=csv,noheader)  model=$MODEL"
say "N=$N B=$B steps=$STEPS sigma=$SIGMA alpha=$ALPHA mem_util=$ES_MEM_UTIL eval_every=$EVAL_EVERY cap=$EVAL_CAP"
if [[ -s "$RES/${prefix}_summary.json" ]]; then say "SKIP: $RES/${prefix}_summary.json exists"; exit 0; fi

used=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ ${used:-0} -gt 5000 ]]; then say "ABORT: gpu$GPU has ${used} MiB in use"; exit 3; fi

say "START $prefix -> $LOGS/${prefix}.log"
"$P4_PY" axis_probe/src/es_train_axis.py \
    --dataset countdown --variant vanilla \
    --pop_seed "$SEED" \
    --population_size "$N" --batch "$B" --num_steps "$STEPS" \
    --sigma "$SIGMA" --alpha "$ALPHA" --max_tokens "$MAXTOK" \
    --eval_interval "$EVAL_EVERY" --eval_cap "$EVAL_CAP" --eval_final \
    --mini_batch "$MINI_BATCH" --gpu "$GPU" --tensor_parallel_size "$TP" \
    --gpu_mem_util "$ES_MEM_UTIL" \
    --out_prefix "$RES/${prefix}" > "$LOGS/${prefix}.log" 2>&1
rc=$?
say "END   $prefix rc=$rc"
[[ $rc -eq 0 ]] || exit $rc

"$P4_PY" axis_probe/rho_curve.py --jsonl "$RES/${prefix}.jsonl" --splits "$RHO_SPLITS" \
    > "$LOGS/${prefix}_rho.log" 2>&1
say "rho rc=$?  ALL DONE -> $RES/"
