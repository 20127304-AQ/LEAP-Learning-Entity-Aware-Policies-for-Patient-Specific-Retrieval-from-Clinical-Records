"""Query2doc expansion: cleaning, usability classification and the logged fallback.

clean_generation() is the pilot rule (the frozen Query2doc pilot prompt (internal), unchanged): strip a leading
'Passage:', cut at a generated '\\nQuery:', flag echoes of the instruction / a demonstration / the question.
Classification (preflight classifier + two additions):
  echo_demo | echo_instruction | echo_question_only   (from clean_generation notes)
  meta_refusal       preflight refusal regex (talks about a missing passage / cannot answer)
  empty              nothing left after cleaning
  degenerate_repetition   share of repeated word 4-grams > query2doc.repetition_max_repeated_4gram_frac
  passage_like       otherwise
Unusable classes (manifest query2doc.unusable_if) -> FALLBACK: the expansion is dropped and the system scores the
ORIGINAL query (the question stays in the evaluation); `fallback=True` and the reason are logged and the rate is
reported per run. Relevance (content-word overlap with the question) is reported as a diagnostic only.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .prompts import Q2D_INSTRUCTION

REFUSAL = (r"passage you provided|passage provided|given passage|no passage|not provided|does not (contain|provide|answer|include)|"
           r"there is no (information|passage)|(can't|cannot|unable to) (answer|provide|find|access|determine)|incomplete|"
           r"without (access|the actual|specific|more) |(impossible|not possible) to (provide|determine|answer|know)|"
           r"(we|you|i) would need (to|specific|access|the)|i (don't|do not) have (access|the)|"
           r"(specific|patient's|actual) (medical )?records? (are|is) (not|required|needed)|as an ai")
_RX = re.compile(REFUSAL, re.I)
STOP = set("the a an of in on at to for and or with was were is are be been by from as that this these those what which "
           "who whom when where why how did does do had has have patient patients his her their its it any all there".split())


def clean_generation(text: str, question: str, demos) -> Tuple[str, bool, List[str]]:
    """VERBATIM pilot logic (q2d_prompt.clean_generation)."""
    notes = []
    t = text or ""
    s = t.lstrip()
    if s.lower().startswith("passage:"):
        s = s[len("passage:"):]; notes.append("stripped_leading_Passage:")
    i = s.find("\nQuery:")
    if i >= 0:
        s = s[:i]; notes.append("cut_at_Query:")
    s = s.strip()
    low = " ".join(s.lower().split())
    qn = " ".join(question.lower().split())
    echo = False
    if Q2D_INSTRUCTION.lower() in low:
        echo = True; notes.append("echo_instruction")
    for d in demos:
        if " ".join(d["query"].lower().split()) in low or " ".join(d["passage"].lower().split())[:60] in low:
            echo = True; notes.append("echo_demo"); break
    if low == qn or (low.startswith(qn) and len(low) < len(qn) + 20):
        echo = True; notes.append("echo_question_only")
    return s, echo, notes


def repeated_4gram_frac(text: str) -> float:
    w = re.findall(r"[a-z0-9]+", text.lower())
    grams = [tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    if not grams:
        return 0.0
    c = Counter(grams)
    return sum(v - 1 for v in c.values() if v > 1) / len(grams)


def content_words(s: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]+", s.lower()) if w not in STOP and len(w) > 2}


def relevance(question: str, passage: str) -> float:
    """Fraction of the question's content words that appear in the passage (diagnostic proxy only)."""
    q = content_words(question)
    return len(q & content_words(passage)) / len(q) if q else 0.0


def classify(raw: str, question: str, demos, max_rep: float = 0.5) -> Dict[str, object]:
    d, echo, notes = clean_generation(raw, question, demos)
    if echo:
        cls = next((n for n in ("echo_demo", "echo_instruction", "echo_question_only") if n in notes), "echo_other")
    elif not d.strip():
        cls = "empty"
    elif _RX.search(d):
        cls = "meta_refusal"
    elif repeated_4gram_frac(d) > max_rep:
        cls = "degenerate_repetition"
    else:
        cls = "passage_like"
    return {"pseudo_doc": d, "class": cls, "notes": notes, "repeated_4gram_frac": round(repeated_4gram_frac(d), 4),
            "relevance_question_word_recall": round(relevance(question, d), 4), "n_chars": len(d)}


def expansion_or_fallback(raw: str, question: str, demos, unusable: Sequence[str], max_rep: float = 0.5) -> dict:
    c = classify(raw, question, demos, max_rep)
    fb = c["class"] in set(unusable)
    return {**c, "fallback": fb, "fallback_reason": c["class"] if fb else None,
            "expansion": "" if fb else c["pseudo_doc"]}
