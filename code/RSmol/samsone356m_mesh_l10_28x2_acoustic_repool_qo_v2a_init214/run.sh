#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo "use run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh" >&2; exit 2; }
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
OUTPUT_ROOT=$(python -B -c 'import sys; from samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214.contract import load_sealed; print(load_sealed(sys.argv[1])["output_root"])' "$CONFIG")
mkdir -p "$OUTPUT_ROOT"
exec 9>"$OUTPUT_ROOT/.run.lock"
flock -n 9 || { echo "another job owns this output root" >&2; exit 2; }
python -B -c 'import sys; from pathlib import Path; from samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214.contract import load_sealed; c=load_sealed(sys.argv[1]); r=Path(c["output_root"])/"formal"; assert c["resume_checkpoint"] or not (r.exists() and any(r.iterdir())), "fresh formal directory is not empty"' "$CONFIG"
mkdir -p "$OUTPUT_ROOT/formal"
TOKEN="${SLURM_JOB_ID:-$$}_$(date +%Y%m%d_%H%M%S%N)"
STAGE_ROOT="/dev/shm/samsone356m_repool_v2a_l10_28_$TOKEN"
cleanup() {
  local result=$?
  trap - EXIT
  set +e
  python -B -m samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214.staging --cleanup --root "$STAGE_ROOT" --token "$TOKEN"
  local cleanup_result=$?
  if [[ $result == 0 && $cleanup_result != 0 ]]; then result=$cleanup_result; fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
torchrun --standalone --nnodes=1 --nproc_per_node=8 --max-restarts=0 \
  -m samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214.train --config "$CONFIG" --stage-root "$STAGE_ROOT" --stage-token "$TOKEN"
python -B -c 'import json,sys; from pathlib import Path; from samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214.contract import load_sealed; c=load_sealed(sys.argv[1]); r=json.loads((Path(c["output_root"])/"formal/training_report.json").read_text()); assert r["status"]=="PASS" and r["geometry"]==c["contract"]["geometry"] and r["precision"]=="float32" and r["complete_all_epochs_coverage"] and r["epochs"]==2 and r["optimizer_cycles"]==2 and r["total_training_rows"]==2*r["dataset_rows"] and r["optimizer_steps"]==r["geometry"]["total_steps"] and r["prepare_optimizer_steps"]==214 and r["physical_optimizer_updates"]==r["optimizer_steps"]+214; print("TRAINING_PASS",r["checkpoint"])' "$CONFIG"
