#!/usr/bin/env bash
# scripts/run_paper.sh
# Main results: 3 datasets x 3 task orders x 3 seeds at 8 MiB, for both storage formats (54 streams).
#   run_paper.sh [DATASET ...] [--dry-run]
source "$(dirname "$0")/_common.sh"
DR=$( (( DRY_RUN )) && echo --dry-run || true )
for ds in ${@:-mvtec visa mpdd}; do for st in fp16 int4_triangular; do for o in a b c; do for s in 2711 2712 2713; do
  bash scripts/run_stream.sh "$ds" "$o" "$s" 8 "$st" $DR
done; done; done; done
