"""Retrieval metrics on the FULL within-patient ranking (units deduplicated at first occurrence).

Recall@5   |G ∩ top5 units| / |G|
Complete@5 1[G ⊆ top5 units]   (all valid questions stay in the denominator, also |G| > 5 -> structurally 0)
MRR        1 / rank of the first gold unit in the full deduplicated ranking (0 for a miss); a truncated ranking is
           labelled MRR@k and never mixed with full MRR
Hit@1      1[first unit is gold]   (DS source note)
DS ranking eligibility: >= 2 distinct eligible notes AND the verified source among them; else excluded from ranking
(reason logged) but kept for QA. Chat partial/unresolved gold sets are excluded from section scoring.
Legacy names: Forge `cov5` == Complete@5, `rec5` == Recall@5 (identical definitions, tested).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence


def dedup_units(chunk_ranking: Sequence[str], unit_of: Dict[str, str]) -> List[str]:
    seen, out = set(), []
    for c in chunk_ranking:
        u = unit_of[c]
        if not isinstance(u, str):
            raise ValueError(f"chunk {c} must map to exactly one unit id (got {u!r})")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def unit_metrics(unit_ranking: Sequence[str], gold: Iterable[str], full: bool = True, k: int = 5) -> dict:
    G = set(gold)
    if not G:
        raise ValueError("empty gold set")
    top = set(unit_ranking[:k])
    rr = 0.0
    for i, u in enumerate(unit_ranking, 1):
        if u in G:
            rr = 1.0 / i
            break
    return {"recall@5": len(G & top) / len(G), "complete@5": float(G <= top),
            "hit@1": float(bool(unit_ranking) and unit_ranking[0] in G), "mrr": rr if full else None,
            f"mrr@{len(unit_ranking)}": None if full else rr, "n_gold": len(G), "structurally_limited": len(G) > k,
            "first_gold_rank": int(round(1 / rr)) if rr else None}


def ds_eligibility(eligible_notes: Iterable[str], source_note: Optional[str]) -> tuple:
    E = sorted(set(eligible_notes))
    if len(E) < 2:
        return False, "single_note_record_excluded_from_ranking"
    if source_note is None or source_note not in E:
        return False, "source_not_verified_among_eligible"
    return True, "ok"


def note_metrics(unit_ranking: Sequence[str], source_note: str, eligible_notes: Iterable[str], full: bool = True):
    ok, why = ds_eligibility(eligible_notes, source_note)
    if not ok:
        return None, why
    E = set(eligible_notes)
    ur = [u for u in unit_ranking if u in E]
    m = unit_metrics(ur, [source_note], full)
    return {"hit@1": m["hit@1"], "mrr": m["mrr"], "n_candidates": len(E)}, "ok"


def random_reference(n_candidates: Sequence[int]) -> dict:
    """Expected random Hit@1 = 1/N, random RR = H_N / N, averaged over questions."""
    if not n_candidates:
        return {"hit@1": None, "mrr": None}
    h = [1 / n for n in n_candidates]
    rr = [sum(1 / i for i in range(1, n + 1)) / n for n in n_candidates]
    return {"hit@1": sum(h) / len(h), "mrr": sum(rr) / len(rr)}


def earliest_note_ranking(notes_with_order: Sequence[tuple]) -> List[str]:
    """Chronological reference: oldest first, ties broken by stable note id. notes_with_order = [(date, id)]."""
    return [nid for _, nid in sorted(notes_with_order, key=lambda x: (str(x[0]), str(x[1])))]


def score_question(dataset: str, q: dict, chunk_ranking: Sequence[str], unit_of: Dict[str, str],
                   full: bool = True) -> dict:
    """Per-question retrieval scores for one ranking; returns {'eligible': bool, 'reason', metrics...}."""
    ur = dedup_units(chunk_ranking, unit_of)
    if not q.get("retrieval_eligible", True):
        return {"eligible": False, "reason": ";".join(q.get("exclusion_reasons") or ["not_retrieval_eligible"])}
    if dataset == "ds":
        m, why = note_metrics(ur, q.get("source_unit"), q.get("eligible_units") or [], full)
        return {"eligible": m is not None, "reason": why, **(m or {})}
    m = unit_metrics(ur, q["gold_units"], full)
    return {"eligible": True, "reason": "ok", **m}
