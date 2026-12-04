#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"
shift
case "$MODE" in
  submit) MODULE=eureka_analysis.submit ;;
  evaluate) MODULE=eureka_analysis.coordinator ;;
  analyze|plot) MODULE=eureka_analysis.reanalyze ;;
  *) echo 'Expected submit/evaluate/analyze/plot' >&2; exit 2 ;;
esac
source "${EUREKA_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}/etc/profile.d/conda.sh"
conda activate Eureka
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$SCRIPT_DIR")"
exec python -u -B -m "$MODULE" "$@"
