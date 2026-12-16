#!/usr/bin/env bash
# scripts/run_ablations.sh
# Ablations on order a, seed 2711: unbounded memory (U), fast level only (F), FIFO selection, ViT-B/8 backbone.
source "$(dirname "$0")/_common.sh"
DR=$( (( DRY_RUN )) && echo --dry-run || true )
for ds in ${@:-mvtec visa mpdd}; do
  bash scripts/run_stream.sh "$ds" a 2711 none fp16 $DR                            # U
  bash scripts/run_stream.sh "$ds" a 2711 8 fp16 --fast-only $DR                  # F
  bash scripts/run_stream.sh "$ds" a 2711 8 fp16 --selection fifo $DR             # FIFO
  bash scripts/run_stream.sh "$ds" a 2711 8 fp16 --backbone vit_b8_in21k $DR      # matched ViT-B/8
done
