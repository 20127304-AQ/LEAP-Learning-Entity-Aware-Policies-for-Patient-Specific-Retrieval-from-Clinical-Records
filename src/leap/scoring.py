"""Temporal scoring contract: cache complete pre-boost per-channel component scores, then rank either state.

Per question, the cache holds (for ALL eligible chunks of the patient, never a top-k):
  chunk_ids + store rows (stable tie key), per channel: raw component scores (bm25 and/or dense), the channel weight,
  channel label, query hashes; the component weights, normalisation rule, RRF k, the question mask and the
  information-cutoff eligibility vector. Normalisation parameters (min/max/shift) are recomputed deterministically
  and stored for audit.

Channel score (before the multiplier):
  Hybrid  = w_b * minmax(bm25) + w_d * minmax(dense), a constant component contributes 0
  single  = minmax(component)               (manifest retrieval.single_component_normalization = minmax; default,
                                             identical to the preflight/pilot executor)
          | component - min(component) if min < 0 else component         (= shift_min)
Multiplier: state OFF -> 1.0 everywhere; ON -> factor (1.5) on masked chunks, applied ONCE per channel to the
  channel score, before the per-channel sort and before fusion. Unmasked chunks are unchanged.
Non-negative before boosting (manifest retrieval.negative_scores = shift_by_min, validator-fixed): both
  normalisations already return non-negative channel scores (minmax -> [0, w]; shift_min shifts a negative minimum to
  0), so `nonneg_before_boost` is a guard that never changes the protocol scores; it exists so that a future
  normalisation can never let a multiplier > 1 push a negative score DOWN.
Per-channel order: (-score, store_row). Fusion: weighted RRF  sum_c w_c / (k + rank_c); order (-fused, rank in the
  question channel, store_row). Chunks outside the information cutoff are removed in BOTH states.
Two independent code paths are provided so they can be checked against each other:
  rank_from_cache()   replay from the stored (serialised) cache
  score_direct()      live path: scores computed by the caller's scorer functions and boosted immediately
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .common import sha256_bytes, sha256_obj

CACHE_FORMAT = "tracecap-score-cache-1"


def minmax(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x, (0.0, 0.0)
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / ((hi - lo) or 1.0), (lo, hi)


def shift_min(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    lo = float(x.min()) if x.size else 0.0
    return (x - lo if lo < 0 else x.copy()), (lo if lo < 0 else 0.0,)


@dataclass
class Channel:
    id: str
    kind: str                         # question | entity
    weight: float
    label: str                        # question | intended_concept | policy | policy_fallback_concept
    bm25_text: Optional[str] = None
    dense_text: Optional[str] = None
    entity: Optional[str] = None
    meta: dict = field(default_factory=dict)

    def public(self) -> dict:
        from .common import sha256_text
        return {"id": self.id, "kind": self.kind, "weight": self.weight, "label": self.label,
                "bm25_query_sha256": sha256_text(self.bm25_text) if self.bm25_text is not None else None,
                "dense_query_sha256": sha256_text(self.dense_text) if self.dense_text is not None else None,
                **{k: v for k, v in self.meta.items() if k != "text"}}


@dataclass
class ScoreCache:
    qid: str
    pid: str
    retriever: str                    # bm25 | medcpt | hybrid | nv_embed | ...
    chunk_ids: List[str]
    store_rows: np.ndarray            # int64 stable tie keys
    channels: List[dict]              # public channel metadata (weights, labels, hashes)
    weights: np.ndarray               # float64 per channel
    bm25: Optional[np.ndarray]        # [C, N] float64 raw or None
    dense: Optional[np.ndarray]       # [C, N] float64 raw or None
    component_weights: tuple          # (w_bm25, w_dense)
    normalization: str                # minmax | shift_min
    rrf_k: int
    mask: Optional[np.ndarray]        # [N] bool question mask (None = inactive)
    eligible: np.ndarray              # [N] bool information-cutoff eligibility
    meta: dict = field(default_factory=dict)

    # -------------------------------------------------------------- serialisation
    def save(self, path: str) -> str:
        arrays = {"store_rows": self.store_rows.astype(np.int64), "weights": self.weights.astype(np.float64),
                  "eligible": self.eligible.astype(bool)}
        if self.bm25 is not None:
            arrays["bm25"] = self.bm25.astype(np.float64)
        if self.dense is not None:
            arrays["dense"] = self.dense.astype(np.float64)
        if self.mask is not None:
            arrays["mask"] = self.mask.astype(bool)
        header = {"format": CACHE_FORMAT, "qid": self.qid, "pid": self.pid, "retriever": self.retriever,
                  "chunk_ids": self.chunk_ids, "channels": self.channels,
                  "component_weights": list(self.component_weights), "normalization": self.normalization,
                  "rrf_k": self.rrf_k, "meta": self.meta, "norm_params": self.norm_params()}
        buf = io.BytesIO()
        np.savez_compressed(buf, header=np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8), **arrays)
        data = buf.getvalue()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        return sha256_bytes(data)

    @classmethod
    def load(cls, path: str) -> "ScoreCache":
        z = np.load(path, allow_pickle=False)
        h = json.loads(bytes(z["header"]).decode("utf-8"))
        if h.get("format") != CACHE_FORMAT:
            raise ValueError(f"{path}: unknown cache format {h.get('format')}")
        return cls(h["qid"], h["pid"], h["retriever"], h["chunk_ids"], z["store_rows"], h["channels"], z["weights"],
                   z["bm25"] if "bm25" in z else None, z["dense"] if "dense" in z else None,
                   tuple(h["component_weights"]), h["normalization"], int(h["rrf_k"]),
                   z["mask"] if "mask" in z else None, z["eligible"], h.get("meta", {}))

    # -------------------------------------------------------------- scores
    @property
    def n_channels(self) -> int:
        return len(self.weights)

    def channel_score(self, c: int) -> np.ndarray:
        wb, wd = self.component_weights
        comps = [(w, a[c]) for w, a in ((wb, self.bm25), (wd, self.dense)) if a is not None and w != 0]
        if not comps:
            raise ValueError("channel has no scored component")
        if len(comps) == 1 and self.normalization == "shift_min":
            return comps[0][0] * shift_min(comps[0][1])[0]
        s = None
        for w, a in comps:
            v = w * minmax(a)[0]
            s = v if s is None else s + v
        return s

    def norm_params(self) -> List[dict]:
        out = []
        for c in range(len(self.weights)):
            d = {}
            for name, a in (("bm25", self.bm25), ("dense", self.dense)):
                if a is not None:
                    _, (lo, hi) = minmax(a[c])
                    d[name] = {"min": lo, "max": hi, "constant": lo == hi}
            out.append(d)
        return out

    def inputs_sha(self) -> str:
        return sha256_obj({"qid": self.qid, "pid": self.pid, "retriever": self.retriever, "chunk_ids": self.chunk_ids,
                           "channels": self.channels, "cw": list(self.component_weights), "norm": self.normalization,
                           "k": self.rrf_k, "meta": self.meta,
                           "mask": None if self.mask is None else self.mask.astype(int).tolist(),
                           "eligible": self.eligible.astype(int).tolist()})


def _order(score: np.ndarray, rows: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Indices (into idx) sorted by (-score, store_row)."""
    return idx[np.lexsort((rows[idx], -score[idx]))]


def nonneg_before_boost(s: np.ndarray) -> np.ndarray:
    """retrieval.negative_scores = shift_by_min: subtract the minimum when a channel vector has negative values."""
    s = np.asarray(s, dtype=np.float64)
    if s.size and float(s.min()) < 0:
        return s - float(s.min())
    return s


def rank_channels(channel_scores: Sequence[np.ndarray], weights: Sequence[float], rows: np.ndarray,
                  eligible: np.ndarray, mask: Optional[np.ndarray], factor: float, rrf_k: int) -> dict:
    """Shared ranking kernel. Returns full ranking over eligible chunks (indices into the candidate arrays)."""
    n = len(rows)
    idx = np.flatnonzero(eligible)
    mult = np.ones(n) if (mask is None or factor == 1.0) else np.where(mask, factor, 1.0)
    ranks = []
    for s in channel_scores:
        adj = nonneg_before_boost(s) * mult
        order = _order(adj, rows, idx)
        r = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        r[order] = np.arange(1, len(order) + 1, dtype=np.int64)
        ranks.append(r)
    fused = np.zeros(n)
    for w, r in zip(weights, ranks):
        fused[idx] += float(w) / (rrf_k + r[idx])
    q = ranks[0]
    final = idx[np.lexsort((rows[idx], q[idx], -fused[idx]))]
    return {"order": final, "fused": fused, "channel_ranks": ranks}


def rank_from_cache(cache: ScoreCache, factor: float) -> dict:
    scores = [cache.channel_score(c) for c in range(cache.n_channels)]
    return rank_channels(scores, cache.weights, cache.store_rows, cache.eligible, cache.mask, factor, cache.rrf_k)


def score_direct(component_fns: Dict[str, Callable[[str], np.ndarray]], channels: Sequence[Channel],
                 component_weights: tuple, normalization: str, rows: np.ndarray, eligible: np.ndarray,
                 mask: Optional[np.ndarray], factor: float, rrf_k: int) -> dict:
    """Live path: compute each channel's components from its query text and boost immediately (no cache)."""
    wb, wd = component_weights
    scores = []
    for ch in channels:
        comps = []
        if wb and "bm25" in component_fns:
            comps.append((wb, component_fns["bm25"](ch.bm25_text)))
        if wd and "dense" in component_fns:
            comps.append((wd, component_fns["dense"](ch.dense_text)))
        if len(comps) == 1 and normalization == "shift_min":
            s = comps[0][0] * shift_min(comps[0][1])[0]
        else:
            s = None
            for w, a in comps:
                v = w * minmax(a)[0]
                s = v if s is None else s + v
        scores.append(s)
    return rank_channels(scores, [c.weight for c in channels], rows, eligible, mask, factor, rrf_k)


def ranking_record(cache: ScoreCache, res: dict, state: str, factor: float, unit_of: Optional[Dict[str, str]] = None,
                   extra: Optional[dict] = None) -> dict:
    ids = [cache.chunk_ids[j] for j in res["order"]]
    rec = {"qid": cache.qid, "pid": cache.pid, "retriever": cache.retriever, "state": state, "factor": factor,
           "chunk_ranking": ids, "fused_scores": [float(res["fused"][j]) for j in res["order"]],
           "n_candidates": int(cache.eligible.sum()), "n_patient_chunks": len(cache.chunk_ids), "full": True,
           "n_channels": cache.n_channels, "mask_active": cache.mask is not None,
           "n_masked": int(cache.mask.sum()) if cache.mask is not None else 0,
           "mask_mixed": bool(cache.mask is not None and 0 < int(cache.mask[cache.eligible].sum()) < int(cache.eligible.sum())),
           "cache_inputs_sha256": cache.inputs_sha()}
    if unit_of is not None:
        rec["chunk_units"] = [unit_of[c] for c in ids]
        rec["unit_ranking"] = list(dict.fromkeys(rec["chunk_units"]))
    rec.update(extra or {})
    return rec


def top_k_entrants(off_units: Sequence, on_units: Sequence, masked_units: set, k: int = 5) -> dict:
    """'Check candidates entering the top five': which units enter / leave the first k when boosting is ON."""
    a, b = list(off_units[:k]), list(on_units[:k])
    enter = [u for u in b if u not in a]
    leave = [u for u in a if u not in b]
    return {"k": k, "changed": set(a) != set(b), "order_changed": a != b, "n_entering": len(enter),
            "n_leaving": len(leave), "entering_masked": sum(u in masked_units for u in enter),
            "entering_unmasked": sum(u not in masked_units for u in enter),
            "leaving_masked": sum(u in masked_units for u in leave)}
