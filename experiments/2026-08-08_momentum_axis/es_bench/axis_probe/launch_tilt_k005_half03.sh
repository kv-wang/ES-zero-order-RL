#!/usr/bin/env bash
# tilt κ=0.05 for the first 30% of steps (0..29), vanilla ES for steps 30..99.
# Countdown, Qwen2.5-3B-Instruct, N=30 B=100 steps=100 -- same shape as the other 3B arms.
#
#   SMOKE=1 ./launch_tilt_k005_half03.sh     # 2 steps, cap 50 -> logs/countdown_3b_N30_B100_smoke/
#   ./launch_tilt_k005_half03.sh             # full run inside tmux session "tilt005"
#
# Stage 0 is skipped: base_summary.json for this line already exists.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

export TILT_KAPPA=0.05
export TILT_SWITCH_FRAC=0.3
export STAGES="${STAGES:-6 4}"

exec bash "$HERE/run_countdown_3b_tilt_half.sh" "$@"
