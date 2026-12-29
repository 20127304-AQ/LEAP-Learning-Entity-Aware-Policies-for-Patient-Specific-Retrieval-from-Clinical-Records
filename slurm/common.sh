#!/usr/bin/env bash
# LEAP Portable UIT Package — sourced by every sbatch template. Sets the private environment and the venv
# for the requested stage environment (core | infer | train | embed442). Never touches a shared environment.
# Variables: LEAP_PROJECT_ROOT, LEAP_DATA_ROOT, LEAP_PROFILE, LEAP_ENV (legacy TRACECAP_* accepted, LEAP_* wins);
# optional LEAP_HF_HOME (model weights on another storage area, e.g. DATA2; default $LEAP_DATA_ROOT/hf).
set -euo pipefail
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$_here/env_compat.sh"
: "${LEAP_PROJECT_ROOT:?set LEAP_PROJECT_ROOT (cloned code, e.g. ~/LEAP)}"
: "${LEAP_DATA_ROOT:?set LEAP_DATA_ROOT (private data root, e.g. ~/data/leap)}"
export LEAP_PROFILE="${LEAP_PROFILE:-$LEAP_PROJECT_ROOT/configs/machine_uit.yaml}"; export TRACECAP_PROFILE="$LEAP_PROFILE"
export HF_HOME="${LEAP_HF_HOME:-$LEAP_DATA_ROOT/hf}" UV_CACHE_DIR="$LEAP_DATA_ROOT/cache/uv" PIP_CACHE_DIR="$LEAP_DATA_ROOT/cache/pip"
export TMPDIR="$LEAP_DATA_ROOT/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_RPC_BASE_PATH="${VLLM_RPC_BASE_PATH:-/tmp}"   # vLLM IPC sockets on node-local disk (not on the network /data)
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TMPDIR"
LEAP_ENV="${LEAP_ENV:-core}"; export LEAP_ENV TRACECAP_ENV="$LEAP_ENV"
VENV="$LEAP_DATA_ROOT/envs/$LEAP_ENV"
if [ -x "$VENV/bin/leap" ]; then LEAP_BIN="$VENV/bin/leap"
elif [ -x "$VENV/bin/trace-cap" ]; then LEAP_BIN="$VENV/bin/trace-cap"      # environment built by v0.4.0
else
  echo "environment $VENV missing: run scripts/setup_uit.sh $LEAP_ENV first" >&2; exit 3
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
echo "[$(date -Is)] job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_TASK_ID:-none} env=$LEAP_ENV host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader || true
tc() { "$LEAP_BIN" --profile "$LEAP_PROFILE" "$@"; }
