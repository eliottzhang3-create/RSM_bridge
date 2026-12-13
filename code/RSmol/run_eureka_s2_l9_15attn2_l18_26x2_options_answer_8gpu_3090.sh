#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
MODEL_DIR="$BASE/models/Eureka"
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
ROUTE=eureka_instruct_s2_l9_22x3_audioKV_delta_logitnorm_r16a32_bm1m2_bf16_1epoch_gbs32_8gpu3090_v1
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/$ROUTE/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
AUDIO_MODE=shared
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--model-dir DIR] [--data-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--audio-read-mode shared|stage] [--stage-workers N] [--loader-workers N] [--check-args] [--preflight-only]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --model-dir) MODEL_DIR=$2 ;;
    --data-dir) DATA_DIR=$2 ;;
    --output-dir) OUTPUT_ROOT=$2 ;;
    --resume-checkpoint) RESUME=$2 ;;
    --index-cache-root) CACHE_ROOT=$2 ;;
    --audio-read-mode) AUDIO_MODE=$2 ;;
    --stage-workers) STAGE_WORKERS=$2 ;;
    --loader-workers) LOADER_WORKERS=$2 ;;
    *) usage ;;
  esac
  shift 2
done
[[ "$STAGE_WORKERS" =~ ^[1-9][0-9]*$ && "$LOADER_WORKERS" =~ ^[1-9][0-9]*$ ]] || usage
[[ "$AUDIO_MODE" == shared || "$AUDIO_MODE" == stage ]] || usage
RUN_TAG=$(date +%Y%m%d_%H%M%S%N)
if [[ -n "$RESUME" && -z "$OUTPUT_ROOT" ]]; then
  OUTPUT_ROOT=$(dirname "$(dirname "$(dirname "$RESUME")")")
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/$ROUTE/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1 env=Eureka\n'
  printf 'recipe=Eureka-Instruct native_S2 thinkingFalse BF16 FP32_new_params_original_FROZEN L9-22x3_audioKV_only_question_options_answer_updated primary16/32/drop0 pass2_pass3_independent16/32/drop.05 shared_delta_Pidentity_RMS_b2minus1_b3minus2_e0 audio_MoE_FROZEN 39069696trainable epochs1 micro1 GA4 GBS32 seed1234 SDPA startLR1e-6 maxLR1e-4 minLR1e-5 warmup5pct clip1\nloss=OptionSubspace_LogitNorm_R3.5195_T1T2T3_weights.07_.29_.64_plus_T3_remaining_answer_EOS_raw_CE_global_independent_denominators\n'
  printf 'model_dir=%s\ndata_dir=%s\noutput_root=%s\nresume=%s\naudio_mode=%s\n' "$MODEL_DIR" "$DATA_DIR" "$OUTPUT_ROOT" "$RESUME" "$AUDIO_MODE"
  exit 0
fi
source "${EUREKA_CONDA_BASE:-$BASE/env/miniconda3}/etc/profile.d/conda.sh"
conda activate Eureka
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/eureka_s2_l9_15attn2_l18_26x2_options_answer"
CONFIG="$SCRIPT_DIR/log/eureka_s2_l9_15attn2_l18_26x2_options_answer/$RUN_TAG.admission.json"
ARGS=(--model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --output-root "$OUTPUT_ROOT"
      --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG" --audio-read-mode "$AUDIO_MODE"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m eureka_s2_l9_15attn2_l18_26x2_options_answer.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/eureka_s2_l9_15attn2_l18_26x2_options_answer/$RUN_TAG.JOB.log"
vc submit -p pdgpu-3090 -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m 256G -g 8 -n 1 -j "eureka-l9-22-ln-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash eureka_s2_l9_15attn2_l18_26x2_options_answer/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
