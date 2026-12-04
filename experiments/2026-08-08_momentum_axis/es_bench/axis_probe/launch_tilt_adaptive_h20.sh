#!/usr/bin/env bash
# Adaptive-κ tilt on THIS machine (H20), paired with results/countdown_3b_N30_B100_h20/vanilla.
#
# κ_t is set from the previous tilted step's corr(z_i, ζ_i) -- how well member fitness tracks
# each member's displacement along the momentum direction m̂:
#     κ_t = κ_min + (κ_max - κ_min) · clip((HI - c) / (HI - LO), 0, 1)
# so a strong positive corr pulls sampling back toward isotropic and a weak/negative one
# concentrates it on m̂. See tilt_adaptive_kappa() in src/es_train_axis.py.
# Every other flag matches launch_vanilla_h20.sh, so step 0 (tilt off) is bit-identical to it.
#
#   SMOKE=1 ./launch_tilt_adaptive_h20.sh     # 3 steps at N=8 B=16, cap 50: checks κ moves
#   ./launch_tilt_adaptive_h20.sh             # full run
#   INVERT=1 ./launch_tilt_adaptive_h20.sh    # tilt_adapt_invert: higher corr -> LARGER κ
set -uo pipefail
cd "$(dirname "$0")/.."                       # es_bench dir
source axis_probe/env.sh

GPU="${GPU:-0}"; TP="${TP:-1}"; SEED="${SEED:-0}"
N="${N:-30}"; B="${B:-100}"; STEPS="${STEPS:-100}"
EVAL_EVERY="${EVAL_EVERY:-10}"; EVAL_CAP="${EVAL_CAP:-300}"; MAXTOK="${MAXTOK:-2048}"
SIGMA="${SIGMA:-1e-3}"; ALPHA="${ALPHA:-5e-4}"; MINI_BATCH="${MINI_BATCH:-64}"
ES_MEM_UTIL="${ES_MEM_UTIL:-0.70}"; RHO_SPLITS="${RHO_SPLITS:-20}"
KAPPA_MAX="${KAPPA_MAX:-0.05}"; KAPPA_MIN="${KAPPA_MIN:-0.01}"
ADAPT_LO="${ADAPT_LO:-0.0}"; ADAPT_HI="${ADAPT_HI:-0.5}"
TILT_MOM_BETA="${TILT_MOM_BETA:-0.9}"; TILT_WARMUP="${TILT_WARMUP:-1}"
INVERT="${INVERT:-0}"
NAME=tiltadapt; INV_FLAG=()
if [[ "$INVERT" == "1" ]]; then NAME=tiltadaptinv; INV_FLAG=(--tilt_adapt_invert); fi

# TAG override: start from another checkpoint (MODEL=...) into its own dir, as in launch_vanilla_h20.sh.
TAG_SET="${TAG:+1}"
TAG="${TAG:-countdown_3b_N${N}_B${B}_h20}"
if [[ "${SMOKE:-0}" == "1" ]]; then
  N=8; B=16; STEPS=3; EVAL_CAP=50; EVAL_EVERY=3
  if [[ -n "$TAG_SET" ]]; then TAG="${TAG}_${NAME}_smoke"; else TAG="countdown_3b_${NAME}_smoke"; fi
fi
RES="axis_probe/results/${TAG}"; LOGS="axis_probe/logs/${TAG}"
mkdir -p "$RES" "$LOGS"
DRIVER="$LOGS/driver.log"
prefix="${NAME}_N${N}_B${B}_kmax${KAPPA_MAX}_kmin${KAPPA_MIN}_lo${ADAPT_LO}_hi${ADAPT_HI}_s${SEED}"
say() { echo "[$(date +%F_%T)] $*" | tee -a "$DRIVER"; }

say "tilt-adaptive @ $(nvidia-smi --id="$GPU" --query-gpu=name --format=csv,noheader)  model=$MODEL"
say "N=$N B=$B steps=$STEPS sigma=$SIGMA alpha=$ALPHA mem_util=$ES_MEM_UTIL eval_every=$EVAL_EVERY cap=$EVAL_CAP"
say "kappa in [$KAPPA_MIN, $KAPPA_MAX]  corr map [lo=$ADAPT_LO, hi=$ADAPT_HI]  invert=$INVERT  beta=$TILT_MOM_BETA warmup=$TILT_WARMUP"
if [[ -s "$RES/${prefix}_summary.json" ]]; then say "SKIP: $RES/${prefix}_summary.json exists"; exit 0; fi

used=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ ${used:-0} -gt 5000 ]]; then say "ABORT: gpu$GPU has ${used} MiB in use"; exit 3; fi

say "START $prefix -> $LOGS/${prefix}.log"
"$P4_PY" axis_probe/src/es_train_axis.py \
    --dataset countdown --variant tilt \
    --pop_seed "$SEED" \
    --population_size "$N" --batch "$B" --num_steps "$STEPS" \
    --sigma "$SIGMA" --alpha "$ALPHA" --max_tokens "$MAXTOK" \
    --tilt_adaptive --tilt_kappa "$KAPPA_MAX" --tilt_kappa_min "$KAPPA_MIN" \
    --tilt_adapt_lo "$ADAPT_LO" --tilt_adapt_hi "$ADAPT_HI" "${INV_FLAG[@]}" \
    --tilt_mom_beta "$TILT_MOM_BETA" --tilt_warmup "$TILT_WARMUP" \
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
