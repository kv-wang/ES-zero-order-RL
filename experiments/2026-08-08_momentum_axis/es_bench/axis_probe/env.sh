#!/usr/bin/env bash
# Machine-specific paths. Defaults are the original /home/hyin66 box; on autodl
# (/root/autodl-tmp present) they switch to the local conda env and caches.
if [[ -d /root/autodl-tmp ]]; then
  export P4_PY="${P4_PY:-/root/miniconda3/envs/es/bin/python}"
  export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_home}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/root/autodl-tmp/hf_home/datasets}"
  export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-/root/autodl-tmp/.cache/p4_xdg_config}"
  export CKPT_ROOT="${CKPT_ROOT:-/root/autodl-tmp/es_ckpts}"
  export OOD_LOCAL_DIR="${OOD_LOCAL_DIR:-/root/autodl-tmp/ood_datasets}"   # see eval_core.load_rows
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"               # huggingface.co is unreachable here
  # Local copy of Qwen/Qwen2.5-3B-Instruct; summaries record this path in their "model" field.
  export MODEL="${MODEL:-/root/autodl-tmp/ES-zero-order-RL/Qwen2.5-3B-Instruct}"
else
  export P4_PY=/home/hyin66/micromamba/envs/verl/bin/python
  export HF_DATASETS_CACHE=/home/hyin66/.cache/hf_datasets
  export XDG_CONFIG_HOME=/home/hyin66/.cache/p4_xdg_config
  export CKPT_ROOT="${CKPT_ROOT:-/home/hyin66/es_ckpts}"
fi
export HF_HUB_DISABLE_XET=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_LOGGING_LEVEL=WARNING
mkdir -p "$XDG_CONFIG_HOME"
