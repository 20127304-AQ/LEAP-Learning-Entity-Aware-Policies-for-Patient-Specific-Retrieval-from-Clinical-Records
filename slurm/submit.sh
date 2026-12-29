#!/usr/bin/env bash
# LEAP Portable UIT Package — helper: creates the log directory BEFORE sbatch and submits from it.
# Usage: slurm/submit.sh gpu|cpu|array [sbatch options --] leap arguments...
#   slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --system original --retriever hybrid
#   slurm/submit.sh array --array=0-7%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=8 -- lora train --dataset forge --split dev
#   DRY=1 slurm/submit.sh ...   -> runs `sbatch --test-only` (validates the request without queueing)
# Prints the job id (sbatch --parsable) so it can be used with --dependency=afterok:<id>.
set -euo pipefail
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$_here/env_compat.sh"
: "${LEAP_PROJECT_ROOT:?}"; : "${LEAP_DATA_ROOT:?}"
kind="$1"; shift
opts=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do opts+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
case "$kind" in
  gpu) tpl=gpu_stage.sbatch ;; cpu) tpl=cpu_stage.sbatch ;; array) tpl=gpu_array.sbatch ;;
  *) echo "kind must be gpu|cpu|array" >&2; exit 2 ;;
esac
LOG="$LEAP_DATA_ROOT/slurm_logs"; mkdir -p "$LOG"
cd "$LOG"
if [ "${DRY:-0}" = "1" ]; then
  sbatch --test-only "${opts[@]}" "$LEAP_PROJECT_ROOT/slurm/$tpl" "$@"
else
  sbatch --parsable "${opts[@]}" "$LEAP_PROJECT_ROOT/slurm/$tpl" "$@"
fi
