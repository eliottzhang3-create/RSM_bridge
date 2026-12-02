#!/usr/bin/env bash
# Full generation on four RTX 4090 GPUs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/audiomcq_cot3_full_4x4090/run.sh" submit "$@"
