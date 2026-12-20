#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/run.sh" submit "$@"
