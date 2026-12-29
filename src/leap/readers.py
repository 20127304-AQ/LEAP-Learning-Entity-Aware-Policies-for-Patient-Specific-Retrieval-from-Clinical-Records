"""Reader answer extraction, MCQ parsing, SQuAD-style Token-F1 (identical normalisation for both readers).

Open answers (manifest readers.answer_line_patterns, default ["final answer"]):
  1. the LAST line matching '<pattern>: <text>' (markdown asterisks allowed) -> <text>          branch final_line
  2. otherwise the full non-empty response (stripped)                                           branch full_text
  3. empty response -> invalid (scored as incorrect, Token-F1 0 unless the reference is empty)   branch empty
Chat MCQ: strict leading letter, else a unique 'answer/option is X' letter; missing, invalid or ambiguous -> None
  (incorrect; counted in the invalid rate). Never repaired by re-asking.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Optional, Sequence


def extract_answer(text: str, patterns: Sequence[str] = ("final answer",)) -> dict:
    t = (text or "").strip()
    if not t:
        return {"answer": "", "branch": "empty", "invalid": True}
    for p in patterns:
        rx = re.compile(r"(?im)^\s*\**\s*" + re.escape(p).replace(r"\ ", r"\s+") + r"\s*\**\s*:\s*\**\s*(.+?)\s*\**\s*$")
        ms = rx.findall(t)
        if ms and ms[-1].strip():
            return {"answer": ms[-1].strip(), "branch": "final_line", "invalid": False}
    return {"answer": t, "branch": "full_text", "invalid": False}


_LET = re.compile(r"^\s*(?:answer\s*[:\-]?\s*|final answer\s*[:\-]?\s*)?\(?([A-Ea-e])\)?(?:[\.\):\s]|$)", re.I)
_LET2 = re.compile(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-E])\)?\b")


def parse_mcq_letter(text: str) -> Optional[str]:
    """Preflight evaluator rule (unchanged): strict-then-lenient; several distinct letters -> None."""
    t = (text or "").strip()
    m = _LET.match(t)
    if m:
        return m.group(1).upper()
    c = {x.upper() for x in _LET2.findall(t)}
    return c.pop() if len(c) == 1 else None


def score_mcq(text: str, correct: str) -> dict:
    L = parse_mcq_letter(text)
    return {"letter": L, "invalid": L is None, "correct": float(L is not None and L == str(correct).strip().upper())}


def normalize_answer(s: str) -> str:
    """SQuAD v1.1 normalisation."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(r)
    return 2 * prec * rec / (prec + rec)
