#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"
case "$MODE" in
 submit|preflight|worker|pack|summarize|reference) MODULE="samsone356m_repool_v2_2e_analysis.$MODE" ;;
 compare) MODULE="samsone356m_repool_v2_2e_analysis.cross_analysis" ;;
 *) echo 'Expected submit/preflight/worker/pack/summarize/reference/compare' >&2; exit 2 ;;
esac
shift
RSMOL_CONDA_BASE="${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}"
source "$RSMOL_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${SAMSONE_CONDA_ENV:-mellow_c8204d8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$SCRIPT_DIR")"
exec python -u -B -m "$MODULE" "$@"
