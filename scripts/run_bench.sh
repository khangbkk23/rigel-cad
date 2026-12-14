#!/usr/bin/env bash
# scripts/run_bench.sh
# Speed and memory from raw images (order a, seed 2711, 8 MiB): run_bench.sh [fp16|int4_triangular] [DATASET ...]
source "$(dirname "$0")/_common.sh"
STORAGE=${1:-fp16}; shift || true; SFX=$([[ $STORAGE == fp16 ]] && echo "" || echo "_int4tri")
OUT=$RIGEL_RESULTS/bench
for ds in ${@:-mvtec visa mpdd ad2}; do
  [[ $ds == ad2 ]] && { need MVTEC_AD2_ROOT; ROOT=$MVTEC_AD2_ROOT; } || ROOT=$(root_of "$ds")
  done_or_run "$OUT/BENCH_${ds}${SFX}.json" "$OUT/logs/${ds}${SFX}.log" \
    $PYTHON -m rigel_cad bench --dataset "$ds" --data-root "$ROOT" --storage "$STORAGE" --device "$DEVICE" --out "$OUT"
done
