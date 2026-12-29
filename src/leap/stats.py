"""Paired statistics by question with patient-level resampling.

paired_diff(): per-question differences A - B on the SAME questions (pairs with a missing value are an error, never
  dropped silently). Patient-level aggregation rule (same in every replicate): mean over questions, where a
  bootstrap replicate resamples PATIENTS with replacement and takes all of their questions.
bootstrap_ci(): 10,000 replicates, numpy default_rng(seed=42), percentile 95% interval of the mean difference.
signflip_test(): two-sided randomisation test: flip the sign of each PATIENT's summed difference (all of the
  patient's questions together); statistic = mean over questions; p = (1 + #{|T*| >= |T|}) / (1 + reps).
holm(): Holm step-down adjusted p-values within a family.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Sequence

import numpy as np


def _by_patient(pids: Sequence[str], diffs: Sequence[float]):
    g: "OrderedDict[str, list]" = OrderedDict()
    for p, d in zip(pids, diffs):
        g.setdefault(str(p), []).append(float(d))
    sums = np.array([sum(v) for v in g.values()])
    counts = np.array([len(v) for v in g.values()])
    return list(g), sums, counts


def paired_diff(a: Dict[str, float], b: Dict[str, float], pid_of: Dict[str, str]):
    if set(a) != set(b):
        raise ValueError(f"paired comparison needs identical question sets (A-only {len(set(a) - set(b))}, "
                         f"B-only {len(set(b) - set(a))})")
    qs = sorted(a)
    if any(a[q] is None or b[q] is None for q in qs):
        raise ValueError("missing per-question value in a paired comparison")
    return qs, [pid_of[q] for q in qs], [a[q] - b[q] for q in qs]


def bootstrap_ci(pids: Sequence[str], diffs: Sequence[float], reps: int = 10000, seed: int = 42, alpha: float = 0.05):
    _, sums, counts = _by_patient(pids, diffs)
    rng = np.random.default_rng(seed)
    n = len(sums)
    idx = rng.integers(0, n, size=(reps, n))
    stat = sums[idx].sum(1) / counts[idx].sum(1)
    est = float(sums.sum() / counts.sum())
    lo, hi = np.quantile(stat, [alpha / 2, 1 - alpha / 2])
    return {"estimate": est, "ci_low": float(lo), "ci_high": float(hi), "reps": reps, "seed": seed,
            "n_patients": n, "n_questions": int(counts.sum())}


def signflip_test(pids: Sequence[str], diffs: Sequence[float], reps: int = 10000, seed: int = 42):
    _, sums, counts = _by_patient(pids, diffs)
    rng = np.random.default_rng(seed)
    T = sums.sum() / counts.sum()
    signs = rng.choice(np.array([-1.0, 1.0]), size=(reps, len(sums)))
    Ts = (signs * sums).sum(1) / counts.sum()
    p = (1 + int((np.abs(Ts) >= abs(T) - 1e-15).sum())) / (1 + reps)
    return {"statistic": float(T), "p_two_sided": float(p), "reps": reps, "seed": seed, "n_patients": len(sums)}


def holm(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = {"p": p, "p_holm": adj, "reject": adj <= alpha}
    return out
