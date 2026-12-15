#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo "expected admission config" >&2; exit 2; }
CONFIG=$1
ROUTE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_DIR=$(dirname "$ROUTE_DIR")
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
OUTPUT_ROOT=$(python -B -m samsone356m_s2_twopass_option_orthograd_diagnostic.runtime "$CONFIG" --field output_root)
PACKAGE=$(python -B -m samsone356m_s2_twopass_option_orthograd_diagnostic.runtime "$CONFIG" --field package)
mkdir -p "$OUTPUT_ROOT"
exec 9>"$OUTPUT_ROOT/.run.lock"
flock -n 9 || { echo "another job owns this output root" >&2; exit 2; }
python -B -m samsone356m_s2_twopass_option_orthograd_diagnostic.runtime "$CONFIG" --fresh
mkdir -p "$OUTPUT_ROOT/formal"
TOKEN="${SLURM_JOB_ID:-$$}_$(date +%Y%m%d_%H%M%S%N)"
STAGE_ROOT="/dev/shm/samsone_s2_ft_356m_ogdiag_$TOKEN"
cleanup() {
  local result=$?
  trap - EXIT
  set +e
  python -B -m "$PACKAGE.staging" --cleanup --root "$STAGE_ROOT" --token "$TOKEN"
  local cleanup_result=$?
  if [[ $result == 0 && $cleanup_result != 0 ]]; then result=$cleanup_result; fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
torchrun --standalone --nnodes=1 --nproc_per_node=8 --max-restarts=0 \
  -m "$PACKAGE.train" --config "$CONFIG" --stage-root "$STAGE_ROOT" --stage-token "$TOKEN"
python -B -m samsone356m_s2_twopass_option_orthograd_diagnostic.runtime "$CONFIG" --final
