#!/usr/bin/env bash
# Full generation on eight RTX 3090 GPUs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/audiomcq_cot3_full/run.sh" submit "$@"
