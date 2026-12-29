#!/usr/bin/env bash
# LEAP Portable UIT Package — run a template's command WITHOUT Slurm (same command, local mode), e.g. for testing
# inside an interactive `srun --gres=shard:1 ... --pty bash` session.
# Usage: LEAP_ENV=core slurm/run_local.sh synthetic smoke
set -euo pipefail
source "${LEAP_PROJECT_ROOT:-${TRACECAP_PROJECT_ROOT:?set LEAP_PROJECT_ROOT}}/slurm/common.sh"
tc "$@"
