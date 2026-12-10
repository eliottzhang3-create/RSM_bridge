#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo 'use run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh' >&2; exit 2; }
CONFIG=$1
ROUTE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_DIR=$(dirname "$ROUTE_DIR")
source "${EUREKA_CONDA_BASE:-/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3}/etc/profile.d/conda.sh"
conda activate Eureka
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
OUTPUT_ROOT=$(python -B -c 'import sys; from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import load_sealed; print(load_sealed(sys.argv[1])["output_root"])' "$CONFIG")
mkdir -p "$OUTPUT_ROOT"
exec 9>"$OUTPUT_ROOT/.run.lock"
flock -n 9 || { echo 'another job owns this output root' >&2; exit 2; }
python -B -c 'import sys; from pathlib import Path; from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import load_sealed; c=load_sealed(sys.argv[1]); r=Path(c["output_root"])/"formal"; assert c["resume_checkpoint"] or not (r.exists() and any(r.iterdir())), "fresh formal directory is not empty"' "$CONFIG"
mkdir -p "$OUTPUT_ROOT/formal"
MODE=$(python -B -c 'import sys; from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import load_sealed; print(load_sealed(sys.argv[1])["audio_read_mode"])' "$CONFIG")
STAGE_ROOT=""
TOKEN="${SLURM_JOB_ID:-$$}_$(date +%Y%m%d_%H%M%S%N)"
ARGS=(--config "$CONFIG")
if [[ "$MODE" == stage ]]; then
  STAGE_ROOT="/dev/shm/eureka_s2_l9_15inner_l18_26options_answer_$TOKEN"
  ARGS+=(--stage-root "$STAGE_ROOT" --stage-token "$TOKEN")
fi
cleanup() {
  local result=$?
  trap - EXIT
  set +e
  if [[ -n "$STAGE_ROOT" ]]; then
    python -B -m eureka_s2_l9_15attn2_l18_26x2_options_answer.staging --cleanup --root "$STAGE_ROOT" --token "$TOKEN"
    local cleanup_result=$?
    if [[ $result == 0 && $cleanup_result != 0 ]]; then result=$cleanup_result; fi
  fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
torchrun --standalone --nnodes=1 --nproc_per_node=8 --max-restarts=0 \
  -m eureka_s2_l9_15attn2_l18_26x2_options_answer.train "${ARGS[@]}"
python -B -c 'import json,sys; from pathlib import Path; from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import load_sealed; c=load_sealed(sys.argv[1]); r=json.loads((Path(c["output_root"])/"formal/training_report.json").read_text()); assert r["status"]=="PASS" and r["geometry"]==c["contract"]["geometry"] and r["precision"]=="bfloat16_mixed" and r["complete_epoch_coverage"] and r["optimizer_steps"]==r["geometry"]["total_steps"] and r["epochs"]==2; print("TRAINING_PASS",r["checkpoint"])' "$CONFIG"
