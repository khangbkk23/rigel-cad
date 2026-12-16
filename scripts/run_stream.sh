#!/usr/bin/env bash
# scripts/run_stream.sh
# One continual stream: run_stream.sh DATASET [ORDER=a] [SEED=2711] [BUDGET_MIB=8] [STORAGE=fp16] [extra rigel-cad args]
source "$(dirname "$0")/_common.sh"
DS=${1:?usage: run_stream.sh DATASET [ORDER] [SEED] [BUDGET_MIB] [STORAGE] [extra args]}
ORDER=${2:-a}; SEED=${3:-2711}; BUDGET=${4:-8}; STORAGE=${5:-fp16}; shift $(( $# < 5 ? $# : 5 ))
OUT=$RIGEL_RESULTS/streams
SFX=$([[ $STORAGE == fp16 ]] && echo "" || echo "_int4tri")
B=$([[ $BUDGET == none ]] && echo inf || echo "$BUDGET")
TAG_EXTRA=""; for a in "$@"; do [[ $a == --fast-only ]] && TAG_EXTRA+="_fastonly"; done
[[ " $* " == *" fifo "* ]] && TAG_EXTRA+="_fifo"
BACKBONE=dinov2_vitb14_reg4; [[ " $* " == *" vit_b8_in21k "* ]] && BACKBONE=vit_b8_in21k
ROOT=$(root_of "$DS")
RESULT=$OUT/RESULTS_${DS}_${ORDER}${SEED}_${BACKBONE}_B${B}${TAG_EXTRA}${SFX}.json
done_or_run "$RESULT" "$OUT/logs/${DS}_${ORDER}${SEED}_B${B}${TAG_EXTRA}${SFX}.log" \
  $PYTHON -m rigel_cad stream --dataset "$DS" --data-root "$ROOT" --order "$ORDER" --seed "$SEED" \
  --budget-mib "$BUDGET" --storage "$STORAGE" --device "$DEVICE" --cache-dir "$RIGEL_CACHE/rigel_cad" --out "$OUT" "$@"
