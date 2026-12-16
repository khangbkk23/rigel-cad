#!/usr/bin/env bash
# scripts/legacy/run_server_phase3.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec bash "$ROOT_DIR/scripts/legacy/workflows/run_server_phase3.sh" "$@"
