#!/usr/bin/env bash
# LEAP Portable UIT Package — offline validation of an unpacked package (no GPU, no network, no patient data).
# Usage: scripts/validate.sh            (uses $LEAP_DATA_ROOT/envs/core)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/slurm/env_compat.sh"   # LEAP_* wins, TRACECAP_* fallback
: "${LEAP_PROJECT_ROOT:?}"; : "${LEAP_DATA_ROOT:?}"
VENV="${LEAP_VENV:-$LEAP_DATA_ROOT/envs/core}"
PY="$VENV/bin/python"; TC="$VENV/bin/leap"
cd "$LEAP_PROJECT_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== 1. shell syntax"; for f in scripts/*.sh slurm/*.sh slurm/*.sbatch; do bash -n "$f"; done; echo ok
echo "== 2. config validation"; "$TC" config validate >/dev/null && "$TC" --profile configs/machine_uit.yaml config validate >/dev/null; echo ok
echo "== 3. CLI help for every subcommand"
for c in $("$PY" -c "from leap.cli import build_parser as b;p=b();s=[a for a in p._actions if a.__class__.__name__=='_SubParsersAction'][0];print(' '.join(s.choices))"); do
  "$TC" "$c" --help >/dev/null
done; echo ok
echo "== 4. import check"; "$PY" -c "import leap, leap.cli, leap.pipeline, leap.runs, leap.qa, leap.published, leap.indexing, leap.importers, leap.lora, leap.checks; print('ok', leap.__version__)"
echo "== 4b. legacy alias + import shim"; "$VENV/bin/trace-cap" --version && "$PY" -c "import tracecap.cli, leap.cli; assert tracecap.cli is leap.cli; print('shim ok')"
echo "== 5. unit tests"; "$PY" -m pytest -q tests
echo "== 6. synthetic end-to-end (all tables)"; "$TC" synthetic smoke --root "$LEAP_DATA_ROOT/tmp/synthetic_smoke" > "$LEAP_DATA_ROOT/tmp/synthetic_smoke.json"
"$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print('synthetic passed:', d['passed']);sys.exit(0 if d['passed'] else 1)" "$LEAP_DATA_ROOT/tmp/synthetic_smoke.json"
echo "== 7. named checks"; for c in metrics-example date-parsing vendored adapter-switching; do "$TC" check $c >/dev/null && echo "  $c ok"; done
echo "ALL VALIDATION STEPS PASSED"
