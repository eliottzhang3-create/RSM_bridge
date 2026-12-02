#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"
case "$MODE" in prepare|submit|launch|worker|merge|verify) ;; *) echo 'Expected prepare/submit/launch/worker/merge/verify' >&2; exit 2 ;; esac
shift
RSMOL_CONDA_BASE="${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}"
source "$RSMOL_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${AUDIOMCQ_COT3_ENV:-audiomcq_qwen35_pilot}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$MODE" != launch && "$MODE" != worker ]]; then export CUDA_VISIBLE_DEVICES=''; fi
cd "$(dirname "$SCRIPT_DIR")"
exec python -u -B -m audiomcq_cot3_full_4x4090 "$MODE" "$@"
