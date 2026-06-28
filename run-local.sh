#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

# Portable default: CPU/macOS/Linux without CUDA-only dependencies.
export PROJECT_EXTRAS="${PROJECT_EXTRAS:-}"

exec "${SCRIPT_DIR}/setup.sh"
