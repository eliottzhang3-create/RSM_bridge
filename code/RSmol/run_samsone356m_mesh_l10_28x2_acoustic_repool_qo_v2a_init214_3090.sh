#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"
TEXT_DIR="$SCRIPT_DIR/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
QUEUE=pdgpu-3090
MEMORY_GIB=256
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--data-dir DIR] [--checkpoint PUBLISHED_356M] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--queue pdgpu-3090|pdgpu-5090] [--memory-gib N] [--check-args] [--preflight-only]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --data-dir) DATA_DIR=$2 ;;
    --checkpoint) CHECKPOINT=$2 ;;
    --text-model-dir) TEXT_DIR=$2 ;;
    --whisper-dir) WHISPER_DIR=$2 ;;
    --output-dir) OUTPUT_ROOT=$2 ;;
    --resume-checkpoint) RESUME=$2 ;;
    --index-cache-root) CACHE_ROOT=$2 ;;
    --stage-workers) STAGE_WORKERS=$2 ;;
    --loader-workers) LOADER_WORKERS=$2 ;;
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
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'experiment=REPOOL_V2A_L10_28_PREP214 schema=520 seed=1234 text_epochs=1,2\n'
  printf 'queue=%s cpus=64 memory=%sG gpus=8 nodes=1\nrecipe=published356M freshRouters copiedP2 V2A_dynamicFusion_WindowGate L10-28x2 logical51 physical32 slots5 routers6 added1493995 repool1465165 gammaMinus2 FP32 GBS128 micro4 GA4\n' "$QUEUE" "$MEMORY_GIB"
  printf 'data_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nprepare=214_actual_updates_original_E1_constant_all_groups_LR1e-6; preserve_model_reset_ALL_Adam_LR_RNG_cursor_step; formal_epochs2 E1_original_E2_uniform24; formal_warmup214_at_N272824_then_cosine; final_step4264; physical_updates4478_at_N272824; LM1e-6/5e-5/5e-6 P11e-6/3e-5/3e-6 router1e-6/1e-4/1e-5 QK_Norm_Gate1e-6/2e-4/2e-5 P21e-6/6e-5/6e-6; eleven_named_groups; no_E3_E4; stage_all_before_training\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214"
CONFIG="$SCRIPT_DIR/log/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214/$RUN_TAG.admission.json"
ARGS=(--data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS"
      --job-memory-gib "$MEMORY_GIB")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214/$RUN_TAG.JOB.log"
vc submit -p "$QUEUE" -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m "${MEMORY_GIB}G" -g 8 -n 1 -j "s356-rpa-l10-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
