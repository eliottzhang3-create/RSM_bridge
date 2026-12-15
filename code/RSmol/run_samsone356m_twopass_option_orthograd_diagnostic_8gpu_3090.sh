#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
RUN_TAG=$(date +%Y%m%d_%H%M%S%N)
TARGET=loop_orthograd
PACKAGE=samsone356m_s2_twopass_option_orthograd_diagnostic
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"
TEXT_DIR="$SCRIPT_DIR/$PACKAGE/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_BASE="$BASE/outputs/RSmol/samsone356m_twopass_option_orthograd_diagnostic_from12789_1000updates_fp32_v1/$RUN_TAG"
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_twopass_option_orthograd_diagnostic_from12789_1000updates_fp32_v1/index_cache"
STAGE_WORKERS=4; LOADER_WORKERS=4; CHECK=0; PREFLIGHT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || { echo "missing argument: $1" >&2; exit 2; }
  case "$1" in
    --data-dir) DATA_DIR=$2 ;;
    --checkpoint) CHECKPOINT=$2 ;;
    --text-model-dir) TEXT_DIR=$2 ;;
    --whisper-dir) WHISPER_DIR=$2 ;;
    --output-dir) OUTPUT_BASE=$2 ;;
    --index-cache-root) CACHE_ROOT=$2 ;;
    --stage-workers) STAGE_WORKERS=$2 ;;
    --loader-workers) LOADER_WORKERS=$2 ;;
    *) echo "unsupported argument: $1" >&2; exit 2 ;;
  esac
  shift 2
done
[[ "$STAGE_WORKERS" =~ ^[1-9][0-9]*$ && "$LOADER_WORKERS" =~ ^[1-9][0-9]*$ ]] || exit 2
OUTPUT_ROOT="$OUTPUT_BASE"
if [[ $CHECK == 1 ]]; then
  printf 'target=%s\npackage=%s\nqueue=pdgpu-3090 gpus=8 cpus=64 memory=256G nodes=1\nupdates=1000 interval=25 source_step=12789\ncheckpoint_save=false optimizer_restore=false lr_schedule=original_three_epoch_restart\npasses=2 loss=original_Orthograd_weights0.20_0.80_plus_T2_textCE_beta1\nmetrics=raw_valid_option_logits_at_first_answer_predictor\noutput=%s/formal\n' "$TARGET" "$PACKAGE" "$OUTPUT_ROOT"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOG_DIR="$SCRIPT_DIR/log/samsone356m_s2_twopass_option_orthograd_diagnostic"
mkdir -p "$LOG_DIR"
CONFIG="$LOG_DIR/${RUN_TAG}_${TARGET}.admission.json"
CUDA_VISIBLE_DEVICES='' python -B -u -m "$PACKAGE.preflight" \
  --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR" \
  --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG" \
  --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$LOG_DIR/${RUN_TAG}_${TARGET}.JOB.log"
vc submit -p pdgpu-3090 -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m 256G -g 8 -n 1 -j "s356-ogdiag-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_s2_twopass_option_orthograd_diagnostic/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
