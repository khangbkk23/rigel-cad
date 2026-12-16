#!/usr/bin/env bash
# exps/khang/nl_ret_00b/chain.sh
# NL-RET-00B: lock -> parity (stop on failure) -> run -> transitions. CPU only; never reruns a consumed step.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=
PY=${PY:-python}
R=results/hope_cad/nl_ret_00b
x() { echo "== $(date -u +%FT%TZ) $*"; $PY -m exps.khang.nl_ret_00b.decomp "$@"; }
[ -f $R/AUDIT_LOCK.json ] || x lock
[ -f $R/PARITY.json ] || x parity
x run
[ -f $R/TRANSITIONS.jsonl ] || x transitions
echo "== $(date -u +%FT%TZ) chain done"
