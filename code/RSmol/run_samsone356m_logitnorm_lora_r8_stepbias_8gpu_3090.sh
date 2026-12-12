#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"
TEXT_DIR="$SCRIPT_DIR/samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_s2_logitnorm_lora_r8_a32_stepbias_r3p5195_fp32_3epochs_gbs64_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
CHECK=0
PREFLIGHT=0
SMOKE=""
usage() { echo "usage: $0 [--data-dir DIR] [--checkpoint FILE] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--check-args] [--preflight-only] [--smoke-updates N]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --smoke-updates) SMOKE=$2 ;;
    --data-dir) DATA_DIR=$2 ;;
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
[[ -z "$SMOKE" || "$SMOKE" =~ ^[1-9][0-9]*$ ]] || usage
[[ -z "$SMOKE" || -z "$RESUME" ]] || usage
RUN_TAG=$(date +%Y%m%d_%H%M%S%N)
if [[ -n "$RESUME" && -z "$OUTPUT_ROOT" ]]; then
  OUTPUT_ROOT=$(dirname "$(dirname "$(dirname "$RESUME")")")
fi
RUN_KIND=formal
[[ -z "$SMOKE" ]] || RUN_KIND=smoke
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone356m_s2_logitnorm_lora_r8_a32_stepbias_r3p5195_fp32_3epochs_gbs64_v1/${RUN_KIND}_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1\nrecipe=Samsone356M FP32 no_autocast no_TF32 projector_and_LM32 frozen_Whisper_SEP_embedding_tied_head epochs3 GBS64 micro2 GA4 max_lr1e-5 min_lr1e-6 warmup5pct_ceil L14-25x3_shared_concat_channel_gate_w0_b-2 gate_all3passes\nlora=pass2_pass3_independent_rank8_alpha32_scale4_A_random_B0_drop0_stepbias2_stepbias3_zero\nlr_gate_lora_stepbias=4e-5/2e-6 lr_other=1e-5/1e-6\nloss=R3.5195_tau_derived_letter_T1T2T3_weights0.07_0.29_0.64_plus_T3_remaining_token_CE_beta1_global_independent_denominators\n'
  printf 'data_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nsteps=3*ceil(N/64), N from sealed S2 StrongAC-direct/AVQA\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias"
CONFIG="$SCRIPT_DIR/log/samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/$RUN_TAG.admission.json"
ARGS=(--data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS")
[[ -z "$SMOKE" ]] || ARGS+=(--smoke-updates "$SMOKE")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/$RUN_TAG.JOB.log"
vc submit -p pdgpu-3090 -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m 256G -g 8 -n 1 -j "s356-ln-lora8-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
