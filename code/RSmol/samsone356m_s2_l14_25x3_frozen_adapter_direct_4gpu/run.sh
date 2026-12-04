#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo "use run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh" >&2; exit 2; }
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
OUTPUT_ROOT=$(python -B -c 'import sys; from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.contract import load_sealed; print(load_sealed(sys.argv[1])["output_root"])' "$CONFIG")
mkdir -p "$OUTPUT_ROOT"
exec 9>"$OUTPUT_ROOT/.run.lock"
flock -n 9 || { echo "another job owns this output root" >&2; exit 2; }
python -B -c 'import sys; from pathlib import Path; from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.contract import load_sealed; c=load_sealed(sys.argv[1]); r=Path(c["output_root"])/"formal"; assert c["resume_checkpoint"] or not (r.exists() and any(r.iterdir())), "fresh formal directory is not empty"' "$CONFIG"
mkdir -p "$OUTPUT_ROOT/formal"
torchrun --standalone --nnodes=1 --nproc_per_node=4 --max-restarts=0 \
  -m samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.train --config "$CONFIG"
python -B -c 'import json,sys; from pathlib import Path; from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.contract import load_sealed; c=load_sealed(sys.argv[1]); r=json.loads((Path(c["output_root"])/"formal/training_report.json").read_text()); assert r["status"]=="PASS" and r["geometry"]==c["contract"]["geometry"] and r["precision"]=="float32" and r["audio_read_mode"]=="shared_direct" and r["staging"] is False and r["complete_epoch_coverage"] and r["optimizer_steps"]==r["geometry"]["total_steps"]; print("TRAINING_PASS",r["checkpoint"])' "$CONFIG"
