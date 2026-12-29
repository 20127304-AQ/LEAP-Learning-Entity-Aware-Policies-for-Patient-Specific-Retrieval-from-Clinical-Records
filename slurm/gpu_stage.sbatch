#!/usr/bin/env bash
# LEAP Portable UIT Package — one GPU stage on one shard (target peak < 20 GB; a shard does NOT guarantee 24 GB).
# Usage: mkdir -p "$LEAP_DATA_ROOT/slurm_logs"
#        sbatch --export=ALL,LEAP_ENV=infer slurm/gpu_stage.sbatch q2d --run dev1 --dataset forge --split dev
#SBATCH --job-name=leap-gpu
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
source "${LEAP_PROJECT_ROOT:-${TRACECAP_PROJECT_ROOT:?set LEAP_PROJECT_ROOT}}/slurm/common.sh"
tc "$@"
