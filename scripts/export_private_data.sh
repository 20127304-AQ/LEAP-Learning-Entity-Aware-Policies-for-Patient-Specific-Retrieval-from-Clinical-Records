#!/usr/bin/env bash
# LEAP — rebuild the PRIVATE data archives from an authorized source tree (run ONLY inside an environment approved
# under your data use agreement; the archives contain restricted clinical data and private patient IDs).
# The source tree must be laid out like DATA_ROOT (datasets/, legacy/, manifests/, teacher/); see DATASET_SETUP.md.
# Usage: scripts/export_private_data.sh <source_root> <out_dir> [comma-separated archive names]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/slurm/env_compat.sh"   # LEAP_* wins, TRACECAP_* fallback
SRC=${1:?source root (laid out like DATA_ROOT)}; OUT=${2:?output dir}; ONLY=${3:-}
: "${LEAP_PROJECT_ROOT:?}"; : "${LEAP_DATA_ROOT:?}"
if [ -n "$ONLY" ]; then leap data export-archives --source-root "$SRC" --out "$OUT" --only "$ONLY"
else leap data export-archives --source-root "$SRC" --out "$OUT"; fi
for a in "$OUT"/*.tar.gz; do leap data verify-archive --archive "$a"; done
