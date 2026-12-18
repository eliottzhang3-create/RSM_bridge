#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"
MODE="${1:-}"
shift || true
case "$MODE" in
  evaluate|collect)
    RSMOL_CONDA_BASE="${RSMOL_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}"
    source "$RSMOL_CONDA_BASE/etc/profile.d/conda.sh"
    conda activate mellow_c8204d8
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    if [[ "$MODE" == collect ]]; then
      exec python -B -u -m mizar_ced_native_slots_analysis.analysis "$@"
    fi
    exec python -B -u -m mizar_ced_native_slots_analysis.worker "$@"
    ;;
  *) echo 'usage: run.sh evaluate|collect [arguments]' >&2; exit 2 ;;
esac
