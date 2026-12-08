#!/usr/bin/env bash
set -euo pipefail
# Compatibility entry: the shared submitter now requests one pdgpu-3090.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/samsone356m_adqa_eval/run.sh" submit "$@"
