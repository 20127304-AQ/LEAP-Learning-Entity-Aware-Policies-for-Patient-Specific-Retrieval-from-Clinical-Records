#!/usr/bin/env bash
# LEAP Portable UIT Package — CPU-only stage (data import/validate, ON replay, scoring, tables, stats).
# The login node has 1 CPU / 2 GB: run every heavy CPU step through this template.
# Usage: sbatch slurm/cpu_stage.sbatch data import --dataset forge --legacy "$LEAP_DATA_ROOT/legacy"
#SBATCH --job-name=leap-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
source "${LEAP_PROJECT_ROOT:-${TRACECAP_PROJECT_ROOT:?set LEAP_PROJECT_ROOT}}/slurm/common.sh"
tc "$@"
