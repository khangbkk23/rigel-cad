#!/usr/bin/env bash
# scripts/run_budget_sweep.sh
# Budget curve 2-24 MiB for both storage formats (order a, seed 2711), then the summary tables.
source "$(dirname "$0")/_common.sh"
for ds in ${@:-mvtec visa mpdd}; do
  run "$RIGEL_RESULTS/budget_sweep/logs/$ds.log" $PYTHON -B -m exps.khang.rigel_budget_00.sweep "$ds"
done
run "$RIGEL_RESULTS/budget_sweep/logs/summary.log" $PYTHON -B -m exps.khang.rigel_budget_00.sweep summary
