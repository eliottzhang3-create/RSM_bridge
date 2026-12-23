#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"
TEXT_DIR="$SCRIPT_DIR/samsone356m_t1_resume3000_original/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
SOURCE_CHECKPOINT="$BASE/outputs/RSmol/samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt"
SOURCE_CACHE="$BASE/outputs/RSmol/samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/index_cache"
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_t1_resume3000_original_fp32_2epochs_gbs128_s1lr_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
QUEUE=pdgpu-3090
MEMORY_GIB=256
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--data-dir DIR] [--checkpoint RELEASED_356M] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--source-checkpoint ORIGINAL_T1_STEP3000] [--source-index-cache-root DIR] [--resume-checkpoint NEW_RUN_FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--queue pdgpu-3090|pdgpu-5090] [--memory-gib N] [--check-args] [--preflight-only]" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-args) CHECK=1; shift; continue ;;
    --preflight-only) PREFLIGHT=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --data-dir) DATA_DIR=$2 ;;
    --checkpoint) CHECKPOINT=$2 ;;
    --source-checkpoint) SOURCE_CHECKPOINT=$2 ;;
    --source-index-cache-root) SOURCE_CACHE=$2 ;;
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
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone356m_t1_resume3000_original_fp32_2epochs_gbs128_s1lr_v1/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'experiment=T1_RESUME3000_ORIGINAL schema=499 seed=1234 continuation_options=original source_step=3000\n'
  printf 'queue=%s cpus=64 memory=%sG gpus=8 nodes=1\nrecipe=Samsone356M native32 singlepass physical32 logical32 slots0 routers0 params0 direct_S2 full_state_resume3000 preserve_Adam_LR_RNG_cursor stage_all_before_training FP32 dropout0 epochs2 GBS128 micro4 GA4 sealed_S2 updates2*ceil(N/128) warmupceil5pct microbatch_mean_CE context8192 no_truncation clip1\n' "$QUEUE" "$MEMORY_GIB"
  printf 'data_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nsteps=2*ceil(S2_rows/128); keep_tail; LR peaks projector3e-5 LM5e-5 four_named_groups no_extra_parameters; all initial1e-6 final0.1peak\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  printf 'source_checkpoint=%s\nsource_index_cache=%s\n' "$SOURCE_CHECKPOINT" "$SOURCE_CACHE"
  printf 'continuation=restore saved nextLR; no warmup reset; first new step3001; original4264 horizon (N272824); all raw staged before gradients\n'
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone356m_t1_resume3000_original"
CONFIG="$SCRIPT_DIR/log/samsone356m_t1_resume3000_original/$RUN_TAG.admission.json"
ARGS=(--source-checkpoint "$SOURCE_CHECKPOINT" --source-index-cache-root "$SOURCE_CACHE" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS"
      --job-memory-gib "$MEMORY_GIB")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone356m_t1_resume3000_original.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone356m_t1_resume3000_original/$RUN_TAG.JOB.log"
vc submit -p "$QUEUE" -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m "${MEMORY_GIB}G" -g 8 -n 1 -j "s356-t1-r3000-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_t1_resume3000_original/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
