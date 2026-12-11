#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Compatibility entry point: phase-one calibration now uses one 4090.
exec bash "$SCRIPT_DIR/run_samsone356m_option_logitnorm_calibration_4090.sh" "$@"
