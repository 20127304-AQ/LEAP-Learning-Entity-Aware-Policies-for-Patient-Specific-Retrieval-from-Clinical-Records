"""Concept step, retrieval-policy arms and channel construction (LEAP and Table 3).

Arms (all on the same question channel; Table 3 matches ordered concepts, slots, depth, weights and fusion):
  original       question channel only
  concept_only   + one channel per concept, query = the raw concept phrase          label intended_concept
  base_policy    + one channel per concept, query = policy from Qwen2.5-3B (no adapter)       label policy
  shared_lora    same with the shared adapter                                                 label policy
  patient_lora   same with the patient's own adapter (LEAP)                              label policy
A policy is valid if it parses as a JSON object and keeps >=1 keyword found verbatim (whitespace/case normalised)
in the patient's record; otherwise the channel FALLS BACK to the raw concept phrase (label policy_fallback_concept).
Concept-only searches are INTENDED raw-phrase searches and are never counted as fallbacks. A question without a
usable concept keeps the question channel alone (logged `no_entity_search`).
Concepts come from ONE shared concept call per question (base model, no adapter) and are reused by every arm.
Duplicate concepts (after normalisation) and empty strings are dropped before slots are assigned (max 5).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .prompts import is_concept_cap, parse_entities, parse_policy_cap
from .scoring import Channel

ARMS = ("original", "concept_only", "base_policy", "shared_lora", "patient_lora")
POLICY_ARMS = ("base_policy", "shared_lora", "patient_lora")


def norm_expr(s: str) -> str:
    """IDENTICAL to the frozen cap.norm_expr / cap_teacher_prompts.norm_expr."""
    s = re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()
    toks = []
    for w in s.split():
        if len(w) > 3 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        toks.append(w)
    return " ".join(toks)


def wnorm(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def concepts_from_output(text: str, max_entities: int = 5) -> dict:
    ents = parse_entities(text, max_entities)
    kept, dropped, seen, dups = [], [], set(), 0
    for n, t in ents:
        if not is_concept_cap(n):
            dropped.append(n)
            continue
        k = norm_expr(n)
        if not k or k in seen:
            dups += 1
            continue
        seen.add(k)
        kept.append((n, t))
    return {"parsed": [{"name": n, "type": t} for n, t in ents], "kept": [{"name": n, "type": t} for n, t in kept],
            "n_dropped_nonconcept": len(dropped), "n_duplicates_dropped": dups}


class RecordIndex:
    """Grounding filter: a keyword is kept iff its normalised form occurs in the patient's normalised record."""

    def __init__(self, record_texts: Sequence[str]):
        self.record = " ".join(wnorm(t) for t in record_texts)

    def ground(self, keywords: Sequence[str]) -> Tuple[List[str], List[str]]:
        keep, drop = [], []
        for k in keywords:
            (keep if wnorm(k) and wnorm(k) in self.record else drop).append(k)
        return keep, drop


def policy_from_output(text: Optional[str], rec: RecordIndex) -> dict:
    parsed = parse_policy_cap(text) if text is not None else None
    kws = parsed["keywords"] if parsed else []
    keep, drop = rec.ground(kws)
    valid = parsed is not None and bool(keep)
    return {"parsed_ok": parsed is not None, "keywords_kept": keep, "n_keywords_dropped": len(drop),
            "search_trajectories": parsed["search_trajectories"] if parsed else [], "valid": valid,
            "ignored_keys": parsed.get("ignored_keys", []) if parsed else []}


def build_channels(arm: str, question_bm25: str, question_dense: str, concepts: Sequence[dict],
                   policies: Optional[Sequence[dict]], w_question: float = 1.0, w_entity_total: float = 1.0,
                   max_entities: int = 5) -> Tuple[List[Channel], dict]:
    """-> (channels, search log). `policies[i]` belongs to concepts[i] (policy arms only)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    chs = [Channel("question", "question", w_question, "question", question_bm25, question_dense)]
    log = {"arm": arm, "n_concepts": len(concepts), "n_intended_concept_searches": 0, "n_policy_searches": 0,
           "n_policy_fallback_concept_searches": 0, "n_empty_searches_dropped": 0, "no_entity_search": False}
    if arm == "original":
        log["n_searches"] = 1
        return chs, log
    ents = list(concepts)[:max_entities]
    if arm in POLICY_ARMS and (policies is None or len(policies) < len(ents)):
        raise ValueError(f"arm {arm} needs one policy per concept")
    planned = []
    for i, c in enumerate(ents):
        name = str(c["name"]).strip()
        if arm == "concept_only":
            q, lab = name, "intended_concept"
        else:
            p = policies[i]
            if p and p.get("valid"):
                q = " ".join(list(p["keywords_kept"]) + [x for x in p.get("search_trajectories", []) if str(x).strip()])
                lab = "policy"
            else:
                q, lab = name, "policy_fallback_concept"
        if not q.strip():
            log["n_empty_searches_dropped"] += 1
            continue
        planned.append((name, q, lab, c.get("type", "other")))
    if not planned:
        log["no_entity_search"] = True
        log["n_searches"] = 1
        return chs, log
    w = w_entity_total / len(planned)
    for i, (name, q, lab, typ) in enumerate(planned, 1):
        chs.append(Channel(f"entity_{i}", "entity", w, lab, q, q, entity=name, meta={"entity_type": typ}))
        key = {"intended_concept": "n_intended_concept_searches", "policy": "n_policy_searches",
               "policy_fallback_concept": "n_policy_fallback_concept_searches"}[lab]
        log[key] += 1
    log["n_searches"] = len(chs)
    log["weights"] = [c.weight for c in chs]
    return chs, log
