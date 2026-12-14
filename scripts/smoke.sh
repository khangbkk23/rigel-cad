#!/usr/bin/env bash
# scripts/smoke.sh
# Quick check before long runs: CPU unit tests, then one MPDD stream (smallest dataset) without bootstrap.
source "$(dirname "$0")/_common.sh"
ROOT=$(root_of mpdd)
run "$RIGEL_RESULTS/smoke/logs/pytest.log" $PYTHON -m pytest -q rigel_cad/tests
run "$RIGEL_RESULTS/smoke/logs/stream.log" $PYTHON -m rigel_cad stream --dataset mpdd --data-root "$ROOT" \
  --no-bootstrap --device "$DEVICE" --out "$RIGEL_RESULTS/smoke"
