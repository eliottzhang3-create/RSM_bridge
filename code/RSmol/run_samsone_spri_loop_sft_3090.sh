#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
CHECKPOINT="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_20261217_211754611349036/formal/checkpoints/model--step-23086.ckpt"
INITIAL="$BASE/models/Samsone/samsone_134m_model_bf16.ckpt"
TEXT_DIR="$BASE/models/SmolLM2"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
QUEUE=pdgpu-3090
MEMORY_GIB=256
INIT_CACHE="$BASE/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/initialization_cache"
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--data-dir DIR] [--checkpoint LOOP_FINAL23086] [--initial-checkpoint RELEASED] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--initialization-cache-root DIR] [--queue pdgpu-3090|pdgpu-5090] [--memory-gib N] [--check-args] [--preflight-only]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --data-dir) DATA_DIR=$2 ;;
    --checkpoint) CHECKPOINT=$2 ;;
    --initial-checkpoint) INITIAL=$2 ;;
    --text-model-dir) TEXT_DIR=$2 ;;
    --whisper-dir) WHISPER_DIR=$2 ;;
    --output-dir) OUTPUT_ROOT=$2 ;;
    --resume-checkpoint) RESUME=$2 ;;
    --index-cache-root) CACHE_ROOT=$2 ;;
    --stage-workers) STAGE_WORKERS=$2 ;;
    --loader-workers) LOADER_WORKERS=$2 ;;
    --initialization-cache-root) INIT_CACHE=$2 ;;
    --queue) QUEUE=$2 ;;
    --memory-gib) MEMORY_GIB=$2 ;;
    *) usage ;;
  esac
  shift 2
done
[[ "$QUEUE" == pdgpu-3090 || "$QUEUE" == pdgpu-5090 ]] || usage
[[ "$MEMORY_GIB" =~ ^[1-9][0-9]*$ ]] || usage
[[ "$STAGE_WORKERS" =~ ^[1-9][0-9]*$ && "$LOADER_WORKERS" =~ ^[1-9][0-9]*$ ]] || usage
RUN_TAG=$(date +%Y%m%d_%H%M%S%N)
if [[ -n "$RESUME" && -z "$OUTPUT_ROOT" ]]; then
  OUTPUT_ROOT=$(dirname "$(dirname "$(dirname "$RESUME")")")
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'queue=%s cpus=64 memory=%sG gpus=8 nodes=1\nrecipe=Samsone134M SPRI4 L6-25 shared1 routed4 top2 FP32 dropout0 loop5+20x2+5 epochs2 GBS128 micro4 GA4 S2_direct epochs2 dynamic_rows pure_CE answer_plus_EOS no_CoT all_trainable_update1 adapter2e-5 lb0 z0 native_context_no_truncation clip1\n' "$QUEUE" "$MEMORY_GIB"
  printf 'data_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nsteps=2*ceil(N/128); historical_N272824_steps4264_warmup214_tail56; LR peaks backbone1e-5 expert2e-5 router1e-5 adapter2e-5\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone_spri_loop_sft"
CONFIG="$SCRIPT_DIR/log/samsone_spri_loop_sft/$RUN_TAG.admission.json"
ARGS=(--data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --initial-checkpoint "$INITIAL" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS"
      --initialization-cache-root "$INIT_CACHE" --job-memory-gib "$MEMORY_GIB")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone_spri_loop_sft.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone_spri_loop_sft/$RUN_TAG.JOB.log"
vc submit -p "$QUEUE" -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m "${MEMORY_GIB}G" -g 8 -n 1 -j "samsone-spri4-loop-sft-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone_spri_loop_sft/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
