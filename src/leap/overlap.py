"""Teacher-question overlap check (runs before any LoRA corpus is built; zero benchmark Q/A text in training).

For every teacher training example source string (entity name, alias, question_expression, keyword,
trajectory) of a patient, compare against EVERY benchmark question (and, if enabled, reference answer) of the SAME
patient (all splits) and, for questions, of any patient (exact matches only):
  containment = |trigrams(expr) ∩ trigrams(question)| / |trigrams(expr)|   (word trigrams after normalisation)
  flagged if containment >= threshold (manifest teacher_overlap.threshold) or the normalised expression equals /
  is contained in a normalised question of >= 6 words.
Expressions shorter than 3 words are flagged only on exact equality with a whole benchmark QUESTION (short medical
phrases legitimately occur in questions, and a short entity equal to a short reference answer is a record fact, not
benchmark text). Answers are compared only for expressions of >= 3 words (exact or trigram containment).
action=exclude removes flagged examples from the corpus; action=flag keeps them but marks them.
Reports contain counts and hashes only (no text).
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

from .common import sha256_text


def norm_words(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(s or "").lower())


def trigrams(words: Sequence[str]) -> set:
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


class OverlapIndex:
    def __init__(self, questions: Iterable[str], answers: Iterable[str] = ()):
        self.q_words = [norm_words(q) for q in questions if str(q or "").strip()]
        self.a_words = [norm_words(a) for a in answers if str(a or "").strip()]
        self.q_tri = [trigrams(w) for w in self.q_words]
        self.a_tri = [trigrams(w) for w in self.a_words]
        self.q_norm = {" ".join(w) for w in self.q_words}
        self.a_norm = {" ".join(w) for w in self.a_words}

    def check(self, text: str, threshold: float, containment: bool = True) -> dict:
        """containment=False: exact-equality rules only (record concept strings: names, aliases, keywords)."""
        w = norm_words(text)
        s = " ".join(w)
        if not w:
            return {"flag": False, "containment": 0.0, "kind": None}
        if s in self.q_norm:
            return {"flag": True, "containment": 1.0, "kind": "exact_question"}
        if s in self.a_norm and len(w) >= 3:
            # short record entities (e.g. a drug name) that equal a short reference answer are facts from the
            # patient record, not benchmark text; answers are matched only for expressions of >= 3 words
            return {"flag": True, "containment": 1.0, "kind": "exact_answer"}
        if len(w) < 3 or not containment:
            return {"flag": False, "containment": 0.0, "kind": None}
        t = trigrams(w)
        best, kind = 0.0, None
        for tri, k in [(x, "question") for x in self.q_tri] + [(x, "answer") for x in self.a_tri]:
            if tri:
                c = len(t & tri) / len(t)
                if c > best:
                    best, kind = c, k
        if len(w) >= 6 and any(f" {s} " in f" {' '.join(q)} " for q in self.q_words):
            return {"flag": True, "containment": 1.0, "kind": "question_substring"}
        return {"flag": best >= threshold, "containment": round(best, 4), "kind": kind if best >= threshold else None}


def audit_examples(examples: Sequence[dict], idx: OverlapIndex, threshold: float, fields=("variant", "completion")) -> dict:
    """examples: LoRA corpus rows. Returns per-example flags + aggregate counts (no text)."""
    flags, n_flag = [], 0
    for ex in examples:
        res = {}
        for f in fields:
            if f == "completion":
                import json
                try:
                    obj = json.loads(ex.get("completion") or "{}")
                except Exception:
                    obj = {}
                parts = list(obj.get("keywords") or []) + list(obj.get("search_trajectories") or [])
                r = max((idx.check(p, threshold) for p in parts), key=lambda r: r["containment"],
                        default={"flag": False, "containment": 0.0, "kind": None})
            else:
                r = idx.check(ex.get(f, ""), threshold)
            res[f] = r
        fl = any(r["flag"] for r in res.values())
        n_flag += fl
        flags.append({"example_sha256": sha256_text(str(ex.get("prompt", "")) + str(ex.get("completion", ""))),
                      "variant_kind": ex.get("variant_kind"), "flag": fl,
                      "max_containment": max(r["containment"] for r in res.values()),
                      "kinds": sorted({r["kind"] for r in res.values() if r["kind"]})})
    return {"n_examples": len(examples), "n_flagged": n_flag, "threshold": threshold, "per_example": flags}
