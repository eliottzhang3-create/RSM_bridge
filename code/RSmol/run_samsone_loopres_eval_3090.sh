#!/usr/bin/env bash
# Each benchmark uses one GPU on pdgpu-3090.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/samsone_loopres_eval/run.sh" submit "$@"
