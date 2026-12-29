#!/usr/bin/env bash
# LEAP Portable UIT Package — create a PRIVATE uv environment from the lockfile (never touches a shared env).
# Usage: scripts/setup_uit.sh core|infer|train|embed442|all
#   core     CPU stages + tests (data import/validate, ON replay, scoring, tables, stats)
#   infer    vLLM 0.33.0 (Query2doc, concepts, policies, readers) + MedCPT retrieval
#   train    torch 2.8.0 / transformers 4.56.2 / peft 0.21.2 (LoRA) + PyLate (Hybrid RAG reranker)
#   embed442 transformers 4.42.4 (NV-Embed-v2 and DR.EHR-large remote code)
# Run on the login node only for `core` (light); build GPU envs inside a Slurm job if the login node is too small:
#   sbatch --cpus-per-task=4 --mem=8G --time=02:00:00 --wrap "scripts/setup_uit.sh infer"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/slurm/env_compat.sh"   # LEAP_* wins, TRACECAP_* fallback
: "${LEAP_PROJECT_ROOT:?export LEAP_PROJECT_ROOT=<cloned code dir, e.g. ~/LEAP>}"
: "${LEAP_DATA_ROOT:?export LEAP_DATA_ROOT=<private data dir (100 GB quota), e.g. ~/data/leap>}"
which=${1:-core}
command -v uv >/dev/null || { echo "uv not found (install: https://docs.astral.sh/uv/ or 'pip install --user uv')" >&2; exit 2; }
export UV_CACHE_DIR="$LEAP_DATA_ROOT/cache/uv" PIP_CACHE_DIR="$LEAP_DATA_ROOT/cache/pip" TMPDIR="$LEAP_DATA_ROOT/tmp"
export UV_PYTHON_INSTALL_DIR="$LEAP_DATA_ROOT/envs/python"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TMPDIR" "$LEAP_DATA_ROOT/envs" "$LEAP_DATA_ROOT/slurm_logs"
# --- path / permission / free-space checks before any download
for d in "$LEAP_PROJECT_ROOT" "$LEAP_DATA_ROOT"; do
  [ -w "$d" ] || { echo "not writable: $d" >&2; exit 2; }
done
free_gb=$(df -Pk "$LEAP_DATA_ROOT" | awk 'NR==2{printf "%d", $4/1048576}')
echo "free space under LEAP_DATA_ROOT: ${free_gb} GB (df; your quota may be lower — check with 'quota -s')"
[ "$free_gb" -ge 10 ] || { echo "less than 10 GB free under LEAP_DATA_ROOT" >&2; exit 2; }
case "$LEAP_DATA_ROOT" in "$HOME"/*) echo "WARNING: LEAP_DATA_ROOT is under \$HOME (20 GB home quota). Use the data quota." >&2;; esac
mk() {
  local env=$1 extra=$2
  echo "== creating $LEAP_DATA_ROOT/envs/$env (extra: $extra) from uv.lock"
  ( cd "$LEAP_PROJECT_ROOT" && UV_PROJECT_ENVIRONMENT="$LEAP_DATA_ROOT/envs/$env" \
      uv sync --frozen --python 3.12 --extra "$extra" --extra test --no-dev )
  "$LEAP_DATA_ROOT/envs/$env/bin/leap" --version && "$LEAP_DATA_ROOT/envs/$env/bin/trace-cap" --version
}
case "$which" in
  core) mk core test ;;
  infer) mk infer infer ;;
  train) mk train train ;;
  embed442) mk embed442 embed442 ;;
  all) mk core test; mk infer infer; mk train train; mk embed442 embed442 ;;
  *) echo "usage: $0 core|infer|train|embed442|all" >&2; exit 2 ;;
esac
du -sh "$LEAP_DATA_ROOT/envs" "$UV_CACHE_DIR" 2>/dev/null || true
