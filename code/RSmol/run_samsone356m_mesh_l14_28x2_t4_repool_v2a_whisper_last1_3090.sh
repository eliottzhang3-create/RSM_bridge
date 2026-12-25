#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=/hpc_stor03/sjtu_home/jinwei.zhang
DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"
CHECKPOINT="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt"
TEXT_DIR="$SCRIPT_DIR/samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1/assets/smollm2-360m"
WHISPER_DIR="$SCRIPT_DIR/samsone_stage1/assets/whisper-tiny"
OUTPUT_ROOT=""
RESUME=""
CACHE_ROOT="$BASE/outputs/RSmol/samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1_5slot_fp32_2epochs_gbs128_init504_step214_v1/index_cache"
STAGE_WORKERS=4
LOADER_WORKERS=4
QUEUE=pdgpu-3090
MEMORY_GIB=256
CHECK=0
PREFLIGHT=0
usage() { echo "usage: $0 [--data-dir DIR] [--checkpoint ORIGINAL_504_STEP214_MODEL_INIT] [--text-model-dir DIR] [--whisper-dir DIR] [--output-dir OUTER_ROOT] [--resume-checkpoint FILE] [--index-cache-root DIR] [--stage-workers N] [--loader-workers N] [--queue pdgpu-3090|pdgpu-5090] [--memory-gib N] [--check-args] [--preflight-only]" >&2; exit 2; }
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
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE/outputs/RSmol/samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1_5slot_fp32_2epochs_gbs128_init504_step214_v1/formal_$RUN_TAG}
if [[ $CHECK == 1 ]]; then
  printf 'experiment=MESH_T4_V2A_INIT504_STEP214 schema=512 seed=1234 text_epochs=original,uniform24\n'
  printf 'queue=%s cpus=64 memory=%sG gpus=8 nodes=1\nrecipe=Samsone356M MeSH direct_S2 original504_step214_modelOnly learned_routers fresh_V2A12_zero unfreeze_Whisper_block3_no_LoRA skip_project_stage1 L14-28x2 physical32 logical47 slots5 routers6 T4_intervention declared_added_params1493995 Whisper_block3_trainable1774080 FP32 dropout0 epochs2 GBS128 micro4 GA4 sealed_S2 updates2*ceil(N/128) warmupceil5pct microbatch_mean_CE context8192 no_truncation clip1\n' "$QUEUE" "$MEMORY_GIB"
  printf 'data_dir=%s\ncheckpoint=%s\ntext_model_dir=%s\nwhisper_dir=%s\noutput_root=%s\nresume=%s\nsteps=2*ceil(S2_rows/128); keep_tail; LR peaks projector3e-5 LM5e-5 routers1e-4; V2A_RePool2e-4_P26e-5 Whisper_block3_LR1e-7_5e-6_5e-7 no_LoRA; stage_all_before_training; shared_initial1e-6 audio_initial1e-7 final0.1peak\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
  exit 0
fi
CONDA_BASE=${RSMOL_CONDA_BASE:-${MELLOW_CONDA_BASE:-$BASE/env/miniconda3}}
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate mellow_c8204d8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$SCRIPT_DIR/log/samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1"
CONFIG="$SCRIPT_DIR/log/samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1/$RUN_TAG.admission.json"
ARGS=(--data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --text-model-dir "$TEXT_DIR" --whisper-dir "$WHISPER_DIR"
      --output-root "$OUTPUT_ROOT" --index-cache-root "$CACHE_ROOT" --config-output "$CONFIG"
      --stage-workers "$STAGE_WORKERS" --loader-workers "$LOADER_WORKERS"
      --job-memory-gib "$MEMORY_GIB")
[[ -z "$RESUME" ]] || ARGS+=(--resume-checkpoint "$RESUME")
CUDA_VISIBLE_DEVICES='' python -B -u -m samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1.preflight "${ARGS[@]}"
if [[ $PREFLIGHT == 1 ]]; then
  printf 'CPU preflight passed; no GPU submitted.\nconfig=%s\n' "$CONFIG"
  exit 0
fi
printf -v CONFIG_ARG '%q' "$CONFIG"
LOG="$SCRIPT_DIR/log/samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1/$RUN_TAG.JOB.log"
vc submit -p "$QUEUE" -i docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1 \
  -c 64 -m "${MEMORY_GIB}G" -g 8 -n 1 -j "s356-mesh-t4a-i214-$RUN_TAG" -d "$SCRIPT_DIR" \
  JOB=1:1 "$LOG" --cmd "bash samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1/run.sh $CONFIG_ARG"
printf 'Submitted once.\noutput=%s/formal\nconfig=%s\nlog=%s\n' "$OUTPUT_ROOT" "$CONFIG" "$LOG"
