#!/usr/bin/env bash
# scripts/make_tables.sh
# Paper tables (copied from the locked research results) and the results summary.
source "$(dirname "$0")/_common.sh"
EXTRA=()
[[ -f results/rigel_cad/q4t_integration/VERIFY_SUMMARY.json ]] && EXTRA+=(--q4t results/rigel_cad/q4t_integration/VERIFY_SUMMARY.json)
[[ -f results/rigel_cad/budget_sweep/SWEEP_SUMMARY.json ]] && EXTRA+=(--sweep results/rigel_cad/budget_sweep/SWEEP_SUMMARY.json)
run "$RIGEL_RESULTS/paper/logs/tables.log" $PYTHON -m rigel_cad.paper_tables --out results/rigel_cad/paper "${EXTRA[@]+"${EXTRA[@]}"}"
if [[ -f scripts/summarize_results.py ]]; then
  run "$RIGEL_RESULTS/paper/logs/summary.log" $PYTHON scripts/summarize_results.py
fi
