#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001"
AUDIO_REFERENCE="$BASE/data/Mizar/ac_full_avqa_merged_v1"
CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"
TEXT_DIR="$SCRIPT_DIR/samsone356m_cot3_l14_25x4_lora/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_audiomcq_cot3_l14_25x4_lora8_gate_fp32_2epochs_gbs64_lambda0p01_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--data-dir GENERATED_RUN] [--audio-reference-dir SEALED_AUDIO_REFERENCE] [--checkpoint FILE] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--check-args] [--preflight-only]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --data-dir) DATA_DIR=$2 ;;
    --audio-reference-dir) AUDIO_REFERENCE=$2 ;;
    --checkpoint) CHECKPOINT=$2 ;;
    --text-model-dir) TEXT_DIR=$2 ;;
    --whisper-dir) WHISPER_DIR=$2 ;;
    --output-dir) OUTPUT_ROOT=$2 ;;
    --resume-checkpoint) RESUME=$2 ;;
    --index-cache-root) CACHE_ROOT=$2 ;;
    --stage-workers) STAGE_WORKERS=$2 ;;
    --loader-workers) LOADER_WORKERS=$2 ;;
    *) usage ;;
  esac
  shift 2
done
[[ "$STAGE_WORKERS" =~ ^[1-9][0-9]*$ && "$LOADER_WORKERS" =~ ^[1-9][0-9]*$ ]] || usage
RUN_TAG=$(date +%Y%m%d_%H%M%S%N)
if [[ -n "$RESUME" && -z "$OUTPUT_ROOT" ]]; then
  OUTPUT_ROOT=$(dirname "$(dirname "$(dirname "$RESUME")")")
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone356m_audiomcq_cot3_l14_25x4_lora8_gate_fp32_2epochs_gbs64_lambda0p01_v1/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1\nrecipe=Samsone356M FP32 no_autocast no_TF32 projector_and_LM32 frozen_Whisper_SEP_embedding_tied_head L14-25x4_independent_LoRA8_alpha16_shared_gate_w0_b-2 four_exits_La+0.01meanLc_no_step_EOS epochs2 GBS64 micro1 GA8 warmup5pct_ceil\nlr_loop=4e-5/2e-6 lr_gate=8e-5/4e-6 lr_other=2e-5/1e-6\n'
  printf 'data_dir=%s\naudio_reference_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nsteps=2*ceil(N/64), N after dropping unmapped rows from OK manifest; exclusions audited in index/dropped_unmapped.jsonl\n' "$DATA_DIR" "$AUDIO_REFERENCE" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone356m_cot3_l14_25x4_lora"
CONFIG="$SCRIPT_DIR/log/samsone356m_cot3_l14_25x4_lora/$RUN_TAG.admission.json"
ARGS=(--data-dir "$DATA_DIR" --audio-reference-dir "$AUDIO_REFERENCE" --checkpoint "$CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone356m_cot3_l14_25x4_lora.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone356m_cot3_l14_25x4_lora/$RUN_TAG.JOB.log"
vc submit -p pdgpu-3090 -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m 256G -g 8 -n 1 -j "samsone356m-cot3-l14-25x4-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_cot3_l14_25x4_lora/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
