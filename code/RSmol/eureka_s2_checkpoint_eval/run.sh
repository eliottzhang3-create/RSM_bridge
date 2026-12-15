#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 1 ]] || { echo 'use run_eureka_s2_checkpoint_eval_3090.sh MODEL BENCHMARK' >&2; exit 2; }
ACTION=$1
shift
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "${EUREKA_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}/etc/profile.d/conda.sh"
conda activate Eureka
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$ACTION" in
  submit) CUDA_VISIBLE_DEVICES='' python -B -u -m eureka_s2_checkpoint_eval.submit "$@" ;;
  summary) python -B -u -m eureka_s2_checkpoint_eval.summary "$@" ;;
  benchmark) python -B -u -m eureka_s2_checkpoint_eval.benchmark "$@" ;;
  *) echo "unknown action: $ACTION" >&2; exit 2 ;;
esac
