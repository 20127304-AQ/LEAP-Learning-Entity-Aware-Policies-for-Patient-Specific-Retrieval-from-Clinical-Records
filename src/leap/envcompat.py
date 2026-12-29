"""Environment-variable compatibility (v0.5.0 rename TRACE-CAP -> LEAP).

Every package variable exists under the new prefix LEAP_ and the legacy prefix TRACECAP_:
  LEAP_PROJECT_ROOT  LEAP_DATA_ROOT  LEAP_PROFILE  LEAP_MANIFEST  LEAP_MANIFESTS  LEAP_ENV  LEAP_NUM_SHARDS  LEAP_VENV
Rule: LEAP_* wins; TRACECAP_* is the fallback; when both are set and differ a warning is printed and LEAP_* is used.
Machine profiles keep their v0.4.0 placeholders `${TRACECAP_DATA_ROOT}` (values unchanged): they are expanded from
`effective_environ()`, where both names hold the effective value, so they resolve from LEAP_DATA_ROOT; a custom
profile may use `${LEAP_DATA_ROOT}` as well. The process environment is never modified (the Slurm templates apply
the same rule in slurm/env_compat.sh).
Path-only override (no scientific effect, not in any hash): LEAP_HF_HOME replaces the profile's paths.hf_home (e.g. a
second storage area for model weights). It has no TRACECAP_ counterpart.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

SUFFIXES = ("PROJECT_ROOT", "DATA_ROOT", "PROFILE", "MANIFEST", "MANIFESTS", "ENV", "NUM_SHARDS", "VENV")
NEW, OLD = "LEAP_", "TRACECAP_"
_warned: set = set()


def resolve(suffix: str, environ: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Effective value of LEAP_<suffix> (wins) / TRACECAP_<suffix> (fallback); None when neither is set."""
    env = os.environ if environ is None else environ
    new, old = env.get(NEW + suffix), env.get(OLD + suffix)
    if new not in (None, ""):
        return new
    if old not in (None, ""):
        return old
    return None


def getenv(suffix: str, default: Optional[str] = None) -> Optional[str]:
    v = resolve(suffix)
    return default if v is None else v


def conflicts(environ: Optional[Dict[str, str]] = None) -> List[str]:
    env = os.environ if environ is None else environ
    out = []
    for s in SUFFIXES:
        new, old = env.get(NEW + s), env.get(OLD + s)
        if new not in (None, "") and old not in (None, "") and new != old:
            out.append(s)
    return out


def effective_environ(environ: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Copy of the environment in which BOTH names of every variable hold the effective value (used to expand the
    machine-profile placeholders ${TRACECAP_*} / ${LEAP_*}). The process environment itself is never modified, so a
    child process started with an updated variable is never overridden by a stale mirror."""
    env = dict(os.environ if environ is None else environ)
    for s in SUFFIXES:
        v = resolve(s, env)
        if v is not None:
            env[NEW + s] = v
            env[OLD + s] = v
    return env


def warn_conflicts(environ: Optional[Dict[str, str]] = None, warn: bool = True) -> List[str]:
    """Warn once per variable when LEAP_<X> and TRACECAP_<X> are both set and differ (LEAP_<X> is used).
    Returns the warning strings."""
    env = os.environ if environ is None else environ
    msgs = []
    for s in conflicts(env):
        msg = (f"both {NEW}{s}={env[NEW + s]!r} and {OLD}{s}={env[OLD + s]!r} are set and differ; using {NEW}{s} "
               f"(the TRACECAP_* names are legacy fallbacks)")
        msgs.append(msg)
        if warn and s not in _warned:
            _warned.add(s)
            print(f"leap: warning: {msg}", file=sys.stderr, flush=True)
    return msgs


def hf_home_override() -> Optional[str]:
    v = os.environ.get("LEAP_HF_HOME")
    return v if v else None
