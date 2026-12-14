#!/usr/bin/env bash
# scripts/run_ad2.sh
# MVTec AD 2: one continual stream over the 8 scenarios, per-stage AU-PRO and the test_private submission maps.
#   run_ad2.sh [fp16|int4_triangular] [--dry-run]
source "$(dirname "$0")/_common.sh"
need MVTEC_AD2_ROOT
STORAGE=${1:-fp16}; SFX=$([[ $STORAGE == fp16 ]] && echo "" || echo "_int4tri")
OUT=$RIGEL_RESULTS/ad2
done_or_run "$OUT/RESULTS_ad2${SFX}.json" "$OUT/logs/ad2${SFX}.log" \
  $PYTHON -m rigel_cad ad2 --data-root "$MVTEC_AD2_ROOT" --storage "$STORAGE" --per-stage \
  --device "$DEVICE" --cache-dir "$RIGEL_CACHE/rigel_cad" --out "$OUT"
