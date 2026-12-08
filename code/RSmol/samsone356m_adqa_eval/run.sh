#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"
case "$MODE" in
  env) MODULE=samsone_stage1.environment ;;
  benchmark|submit) MODULE="samsone356m_adqa_eval.$MODE" ;;
  score) MODULE=samsone356m_adqa_eval.scoring ;;
  *) echo 'Expected env/benchmark/submit/score' >&2; exit 2 ;;
esac
shift
RSMOL_CONDA_BASE="${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}"
source "$RSMOL_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${SAMSONE_CONDA_ENV:-mellow_c8204d8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
cd "$(dirname "$SCRIPT_DIR")"
exec python -u -B -m "$MODULE" "$@"
