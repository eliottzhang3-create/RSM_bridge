#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_DIR=$(dirname "$PACKAGE_DIR")
MODE=${1:-}
case "$MODE" in
  submit|run|worker|analyze) ;;
  *) echo 'Expected submit/run/worker/analyze; phase1 cannot train' >&2; exit 2 ;;
esac
shift
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SCRIPT_DIR"
if [[ "$MODE" == submit ]]; then
  export CUDA_VISIBLE_DEVICES=''
  for ARG in "$@"; do
    if [[ "$ARG" == --check-args || "$ARG" == --help ]]; then
      exec "${SAMSONE_PREVIEW_PYTHON:-python}" -B -u -m "samsone356m_s2_option_logitnorm_calibration.$MODE" "$@"
    fi
  done
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
if [[ "$MODE" == analyze ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec python -B -u -m "samsone356m_s2_option_logitnorm_calibration.$MODE" "$@"
