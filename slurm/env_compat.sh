#!/usr/bin/env bash
# LEAP Portable UIT Package — environment-variable compatibility (v0.5.0 rename TRACE-CAP -> LEAP).
# Sourced by slurm/common.sh, slurm/submit.sh, scripts/setup_uit.sh and scripts/validate.sh (same rule as
# src/leap/envcompat.py): LEAP_* wins; TRACECAP_* is the legacy fallback; when both are set and differ a warning is
# printed and LEAP_* is used. The effective value is exported under BOTH names (the machine profiles keep their
# v0.4.0 placeholders ${TRACECAP_DATA_ROOT}; they are filled from LEAP_DATA_ROOT).
for _s in PROJECT_ROOT DATA_ROOT PROFILE MANIFEST MANIFESTS ENV NUM_SHARDS VENV; do
  _n="LEAP_${_s}"; _o="TRACECAP_${_s}"
  _nv="${!_n:-}"; _ov="${!_o:-}"
  if [ -n "$_nv" ] && [ -n "$_ov" ] && [ "$_nv" != "$_ov" ]; then
    echo "leap: warning: both $_n=$_nv and $_o=$_ov are set and differ; using $_n (TRACECAP_* are legacy fallbacks)" >&2
  fi
  if [ -n "$_nv" ]; then export "$_o=$_nv"; elif [ -n "$_ov" ]; then export "$_n=$_ov"; fi
done
unset _s _n _o _nv _ov
