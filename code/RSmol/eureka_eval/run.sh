#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"
case "$MODE" in
  benchmark|submit) MODULE="eureka_eval.$MODE" ;;
  *) echo 'Expected benchmark/submit' >&2; exit 2 ;;
esac
shift
source "${EUREKA_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}/etc/profile.d/conda.sh"
conda activate Eureka
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
cd "$(dirname "$SCRIPT_DIR")"
exec python -u -B -m "$MODULE" "$@"
