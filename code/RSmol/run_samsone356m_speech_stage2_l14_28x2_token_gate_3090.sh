#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/data/AURAL_prepared/samsone356m_cot_text_1024_v1"
AUDIO_DIR="$BASE/data/AURAL_prepared/v1"
CHECKPOINT="$BASE/outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_20261217_144141338917589/formal/checkpoints/model--step-3125.ckpt"
BASE_CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"
TEXT_DIR="$SCRIPT_DIR/samsone356m_speech_stage2_l14_28x2_token_gate/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--data-dir DIR] [--audio-dir DIR] [--checkpoint STAGE1_FILE] [--base-checkpoint RELEASE_FILE] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--check-args] [--preflight-only]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --data-dir) DATA_DIR=$2 ;;
    --audio-dir) AUDIO_DIR=$2 ;;
    --checkpoint) CHECKPOINT=$2 ;;
    --base-checkpoint) BASE_CHECKPOINT=$2 ;;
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
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1\nrecipe=Samsone356M FP32 no_autocast no_TF32 projector_LM32_shared_L14_28x2_token_gate_Whisper_blocks2_3 frozen_Whisper_front2_outputnorm_SEP_embedding_tied_head epochs3 GBS128 micro2 GA8 warmup1e-6_max2e-5_min2e-6 audio_lr1e-7_max2e-6_min2e-7 gate_lr1e-6_max8e-5_min4e-6 gate_W0_bminus2 beta2_.95 dropout0 clip1 max_tokens1024\n'
  printf 'data_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nsteps=3*ceil(N/128), 165395 Stage2 rows =>3879 updates/warmup194/tail19_each_epoch\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  printf 'audio_dir=%s\nstaging=all165276 unique FLAC before training; encoded12.578GiB plus overhead/reserve\n' "$AUDIO_DIR"
  printf 'prompt=think and respond. answer: \nsource_mode=Stage1 model only; reset optimizer/scheduler/RNG\nbase_checkpoint=%s\n' "$BASE_CHECKPOINT"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone356m_speech_stage2_l14_28x2_token_gate"
CONFIG="$SCRIPT_DIR/log/samsone356m_speech_stage2_l14_28x2_token_gate/$RUN_TAG.admission.json"
ARGS=(--data-dir "$DATA_DIR" --audio-dir "$AUDIO_DIR" --checkpoint "$CHECKPOINT" --base-checkpoint "$BASE_CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone356m_speech_stage2_l14_28x2_token_gate.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone356m_speech_stage2_l14_28x2_token_gate/$RUN_TAG.JOB.log"
vc submit -p pdgpu-3090 -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m 256G -g 8 -n 1 -j "speech356m-tgate-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_speech_stage2_l14_28x2_token_gate/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
