# scripts/_common.sh
# Shared helpers for the thesis scripts: environment, --dry-run, logging and resume (skip finished cells).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f scripts/env.sh ]] && source scripts/env.sh
: "${RIGEL_RESULTS:=results/rigel_cad}" "${RIGEL_CACHE:=cache}" "${DEVICE:=cuda}" "${PYTHON:=python}"
export RIGEL_CACHE
DRY_RUN=0
ARGS=()
for a in "$@"; do [[ $a == --dry-run ]] && DRY_RUN=1 || ARGS+=("$a"); done
set -- "${ARGS[@]+"${ARGS[@]}"}"

need() {  # need VAR...: stop with a clear message when a path variable is unset or missing
  for v in "$@"; do
    [[ -n ${!v:-} ]] || { echo "ERROR: set $v in scripts/env.sh" >&2; exit 1; }
    [[ -e ${!v} ]] || { echo "ERROR: $v=${!v} does not exist" >&2; exit 1; }
  done
}

root_of() {  # root_of DATASET -> data root
  case $1 in mvtec) need MVTEC_ROOT; echo "$MVTEC_ROOT" ;; visa) need VISA_ROOT; echo "$VISA_ROOT" ;;
             mpdd) need MPDD_ROOT; echo "$MPDD_ROOT" ;; *) echo "ERROR: unknown dataset $1" >&2; exit 1 ;; esac
}

run() {  # run LOGFILE CMD...: print, then execute with a log (skipped under --dry-run)
  local log=$1; shift
  echo "+ $*"
  (( DRY_RUN )) && return 0
  mkdir -p "$(dirname "$log")"
  { echo "# $(date -Is) $(hostname) $(git rev-parse --short HEAD 2>/dev/null || echo nogit)"; echo "# $*"; } >> "$log"
  "$@" 2>&1 | tee -a "$log"
}

done_or_run() {  # done_or_run RESULT_FILE LOGFILE CMD...: skip when RESULT_FILE already exists
  local out=$1; shift
  if [[ -f $out ]]; then echo "skip (exists): $out"; return 0; fi
  run "$@"
}
