#!/usr/bin/env bash
# scripts/make_figures.sh
# Thesis figures (chapters 5 and 6) from existing results and caches; no stream is re-run.
#   make_figures.sh [all|qual|ad2|pipe|white|stage|spectrum|fail|q4t] [--dry-run]
source "$(dirname "$0")/_common.sh"
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/rigel-mpl}
run "$RIGEL_RESULTS/figures/logs/figures.log" $PYTHON -B -m exps.khang.rigel_fig_01.figures "${1:-all}"
run "$RIGEL_RESULTS/figures/logs/nl_figures.log" $PYTHON -B exps/khang/rigel_fig_01/nl_figures.py
