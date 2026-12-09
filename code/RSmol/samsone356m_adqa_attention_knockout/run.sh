#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"
case "$MODE" in
  dispatch|submit|evaluate|worker|analyze|compare|finalize) MODULE="samsone356m_adqa_attention_knockout.$MODE" ;;
  *) echo 'Expected dispatch/submit/evaluate/worker/analyze/compare/finalize' >&2; exit 2 ;;
esac
shift
RSMOL_CONDA_BASE="${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}"
source "$RSMOL_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${SAMSONE_CONDA_ENV:-mellow_c8204d8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$MODE" == dispatch || "$MODE" == submit || "$MODE" == analyze || "$MODE" == compare || "$MODE" == finalize ]]; then export CUDA_VISIBLE_DEVICES=''; fi
cd "$(dirname "$SCRIPT_DIR")"
exec python -u -B -m "$MODULE" "$@"
