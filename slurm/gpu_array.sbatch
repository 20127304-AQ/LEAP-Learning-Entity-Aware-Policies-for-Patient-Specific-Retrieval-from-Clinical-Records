#!/usr/bin/env bash
# LEAP Portable UIT Package — patient-sharded GPU job array. Each task processes patients with index % N == task
# (`--shard auto` reads SLURM_ARRAY_TASK_ID / LEAP_NUM_SHARDS). Verified outputs are skipped, so a failed or
# preempted array can simply be resubmitted. Limit concurrency with %K (shards are shared with other users).
# Usage: N=8; sbatch --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=$N \
#          slurm/gpu_array.sbatch lora train --dataset forge --split dev
#SBATCH --job-name=leap-array
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
source "${LEAP_PROJECT_ROOT:-${TRACECAP_PROJECT_ROOT:?set LEAP_PROJECT_ROOT}}/slurm/common.sh"
: "${LEAP_NUM_SHARDS:?set LEAP_NUM_SHARDS to the array size}"
tc "$@" --shard auto
