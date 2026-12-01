#!/usr/bin/env bash
# Explicit opt-in fallback: check source first, then clone and adapt only a new environment.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ENV="${AUDIOMCQ_COT3_SOURCE_ENV:-mellow_c8204d8}"
DEST_ENV="${AUDIOMCQ_COT3_CLONE_ENV:-audiomcq_qwen35_pilot}"
REPORT_DIR="${AUDIOMCQ_COT3_ENV_REPORT_DIR:-/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_v1/environment}"
MODEL_DIR="/hpc_stor03/sjtu_home/jinwei.zhang/models/Qwen4B"
TOKENIZER_DIR="/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE_ENV="$2"; shift 2 ;;
    --destination) DEST_ENV="$2"; shift 2 ;;
    --report-dir) REPORT_DIR="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --tokenizer-dir) TOKENIZER_DIR="$2"; shift 2 ;;
    *) echo "Unknown clone option: $1" >&2; exit 2 ;;
  esac
done
if [[ ! "$DEST_ENV" =~ ^[a-zA-Z0-9_-]+$ || "$DEST_ENV" == base || "$DEST_ENV" == rsmol || "$DEST_ENV" == mellow_c8204d8 || "$DEST_ENV" == "$SOURCE_ENV" ]]; then
  echo 'Destination must be a new task-specific conda name, separate from existing training environments.' >&2
  exit 2
fi
RSMOL_CONDA_BASE="${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}"
source "$RSMOL_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$SOURCE_ENV"
SOURCE_PREFIX="$CONDA_PREFIX"
if [[ -e "$RSMOL_CONDA_BASE/envs/$DEST_ENV" ]]; then echo 'Destination already exists; refusing to modify it.' >&2; exit 2; fi
mkdir -p "$REPORT_DIR"
if [[ -e "$REPORT_DIR/source_environment.json" ]]; then echo 'Use a new --report-dir for environment adaptation.' >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES='' PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false
cd "$(dirname "$SCRIPT_DIR")"
if python -u -B -m audiomcq_cot3 env --model-dir "$MODEL_DIR" --tokenizer-dir "$TOKENIZER_DIR" --report "$REPORT_DIR/source_environment.json"; then
  echo "Existing environment is CPU_READY: $SOURCE_PREFIX. No clone or installation was performed."
  exit 0
fi
python - "$REPORT_DIR/source_environment.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding='utf-8'))
if report.get('failure_category') != 'environment':
    raise SystemExit('Fix model artifacts first; environment cloning is not appropriate for this failure.')
PY
conda create --yes --name "$DEST_ENV" --clone "$SOURCE_PREFIX"
conda activate "$DEST_ENV"
if [[ "$CONDA_PREFIX" == "$SOURCE_PREFIX" ]]; then echo 'Clone activation did not change environment.' >&2; exit 2; fi
python -m pip freeze > "$REPORT_DIR/clone_before.txt"
python - "$REPORT_DIR/torch_constraint.txt" <<'PY'
import pathlib, sys, torch
pathlib.Path(sys.argv[1]).write_text('torch==' + torch.__version__ + '\n', encoding='utf-8')
PY
# 5.3.0 documents Qwen3.5 and supports Python 3.10. No torch/CUDA wheel upgrade,
# optional FlashAttention/causal-conv1d/FLA compilation, or source-env mutation.
python -m pip install --constraint "$REPORT_DIR/torch_constraint.txt" 'transformers==5.3.0'
python -m pip freeze > "$REPORT_DIR/clone_after.txt"
python -m pip check > "$REPORT_DIR/pip_check.txt" 2>&1 || {
  cat "$REPORT_DIR/pip_check.txt" >&2
  echo 'Cloned training-only packages may have old version constraints. Review this report; GPU compatibility still requires the pilot.' >&2
}
python -u -B -m audiomcq_cot3 env --model-dir "$MODEL_DIR" --tokenizer-dir "$TOKENIZER_DIR" --report "$REPORT_DIR/clone_environment.json"
echo "Use: export AUDIOMCQ_COT3_ENV='$CONDA_PREFIX'"
