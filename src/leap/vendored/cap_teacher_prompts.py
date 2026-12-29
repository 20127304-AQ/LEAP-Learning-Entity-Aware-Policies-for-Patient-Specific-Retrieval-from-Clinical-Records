# VENDORED COPY — frozen TRACE-CAP teacher prompts (MENTION/MERGE/POLICY; internal provenance; see VENDORED.md).
# The body below these two header lines is byte-identical to the frozen source; do not edit (checked by `trace-cap check vendored`).
"""TRACE-CAP Pilot (frozen 124-patient subset) — CAP Teacher prompts, parsers and code-side validators.

Pure Python (no modal / torch). Used by stage1_teacher_cap.py (Modal) and unit-tested locally.
Stages:  1a MENTIONS (per window of dated visits, line format, with a window-level concept name = window merge)
         1b MERGE    (block merge over window concepts, then patient merge over block entities; synonym groups only)
         1c POLICY   (one call per canonical entity: {keywords, search_trajectories, question_expressions})
Summary: trace_demo MAP_PROMPT / REDUCE_PROMPT (offline/teacher_prompts.py, imported unchanged) when no Teacher summary
exists. No benchmark questions, answers or gold visits are used anywhere.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

LABEL = "TRACE-CAP Pilot (frozen 124-patient subset)"
ENTITY_TYPES = ("diagnosis", "symptom", "medication", "procedure", "finding", "lab")
ASSERTIONS = ("confirmed", "suspected", "negated", "historical")


def render_visit(v: dict) -> str:   # identical to trace_demo offline/teacher_prompts.render_visit
    return f"[Visit {v['visit_order']} | {str(v['visit_datetime'])[:16]}]\n{str(v['text']).strip()}"


def fill(t: str, **kw) -> str:
    for k, v in kw.items():
        t = t.replace(f"@@{k}@@", str(v))
    return t


# ============================================================================ 1a mentions
MENTION_PROMPT = (
    "You are reading part of ONE patient's longitudinal electronic health record: visits @@A@@-@@B@@ (of @@N@@ in "
    "total), in chronological order. Each note starts with a header [Visit <number> | <visit date and time>].\n\n"
    "@@NOTES@@\n\n"
    "Task: list EVERY clinical mention in EVERY visit above: diagnoses, symptoms, medications, procedures (including "
    "imaging and tests performed), clinical findings (exam or imaging findings) and labs (lab tests and values). Do not "
    "skip visits and do not limit the number of mentions.\n"
    "Write ONE line per mention, in exactly this format (no JSON, no bullets, no extra text):\n"
    "V<visit number> | <assertion> | <type> | <concept> | <mention text>\n"
    "- <assertion>: confirmed, suspected, negated (explicitly absent / ruled out) or historical (past history).\n"
    "- <type>: diagnosis, symptom, medication, procedure, finding or lab.\n"
    "- <mention text>: the wording copied EXACTLY from that visit's note (keep abbreviations and spelling); leave out "
    "dose, route, frequency and laterality.\n"
    "- <concept>: a short standard clinical name for what the mention means (expand abbreviations only when the "
    "context makes the meaning clear; use the same concept name for every mention of the same thing in these "
    "visits; brand and generic drug names get the same concept).\n"
    "- List the same concept with the same assertion only once per visit.\n"
    "Example lines:\n"
    "V12 | confirmed | diagnosis | hypertension | HTN\n"
    "V12 | negated | diagnosis | deep vein thrombosis | no evidence of DVT\n"
    "V13 | confirmed | medication | metoprolol | Lopressor"
)

_LINE = re.compile(r"^\s*[-*]?\s*V\s*(\d+)\s*\|\s*([A-Za-z]+)\s*\|\s*([A-Za-z]+)\s*\|\s*([^|]+?)\s*\|\s*(.+?)\s*$")


def parse_mentions(text: str, lo: int, hi: int) -> Tuple[List[dict], dict]:
    """Line parser (robust to a truncated last line). Keeps mentions with a visit index inside [lo, hi]."""
    t = text.split("</think>")[-1] if "</think>" in (text or "") else (text or "")
    out, st = [], {"lines": 0, "bad_format": 0, "visit_out_of_window": 0, "bad_assertion": 0}
    for line in t.splitlines():
        if not line.strip():
            continue
        st["lines"] += 1
        m = _LINE.match(line)
        if not m:
            st["bad_format"] += 1
            continue
        vo, asr, typ, concept, mt = int(m.group(1)), m.group(2).lower(), m.group(3).lower(), m.group(4), m.group(5)
        mt = mt.strip().strip('"').strip()
        concept = concept.strip().strip('"').strip()
        if not (lo <= vo <= hi):
            st["visit_out_of_window"] += 1
            continue
        if asr not in ASSERTIONS:
            asr = {"positive": "confirmed", "present": "confirmed", "absent": "negated", "negative": "negated",
                   "possible": "suspected", "probable": "suspected", "past": "historical", "history": "historical"}.get(asr)
            if asr is None:
                st["bad_assertion"] += 1
                continue
        if typ not in ENTITY_TYPES:
            typ = {"medications": "medication", "drug": "medication", "test": "lab", "imaging": "procedure",
                   "sign": "finding", "exam": "finding", "problem": "diagnosis", "condition": "diagnosis"}.get(typ, "finding")
        if not mt or not concept or len(mt) > 160 or len(concept) > 120:
            st["bad_format"] += 1
            continue
        out.append({"visit_order": vo, "assertion": asr, "type": typ, "concept": concept, "mention_text": mt})
    return out, st


# ============================================================================ 1b merges
MERGE_PROMPT = (
    "Below is a numbered list of clinical concepts extracted from ONE patient's record (@@SCOPE@@). Each item shows "
    "its name, its type and example wordings from the notes.\n\n@@ITEMS@@\n\n"
    "Task: find the items that mean EXACTLY the same clinical concept and group them: synonyms, abbreviations and their "
    "expansions, spelling variants, brand vs generic drug names. Rules:\n"
    "- Keep related but distinct concepts SEPARATE (e.g. a test is not the same as the disease it looks for: venous "
    "duplex is NOT deep vein thrombosis; a symptom is not its diagnosis; a drug class is not a specific drug).\n"
    "- Do not merge an ambiguous abbreviation (e.g. MS, PE, RA) with an expansion unless its example wordings make the "
    "meaning clear.\n"
    "- Dose, route and laterality differences are NOT different concepts (merge them).\n"
    "Respond with ONLY a JSON list of the groups that have 2 or more items, each {\"name\": \"<standard clinical "
    "name>\", \"members\": [<item numbers>]}. Items you do not list stay on their own. If nothing should be merged, "
    "respond with []."
)


def render_merge_items(items: List[dict]) -> str:
    lines = []
    for i, it in enumerate(items, 1):
        ex = "; ".join(it["surface"][:4])
        lines.append(f"{i}. {it['name']} [{it['type']}] — {ex}")
    return "\n".join(lines)


def parse_merge(text: str, n: int) -> Optional[List[dict]]:
    obj = parse_json(text)
    if isinstance(obj, dict):
        obj = obj.get("groups", [obj])
    if not isinstance(obj, list):
        return None
    used, groups = set(), []
    for g in obj:
        if not isinstance(g, dict):
            continue
        mem = []
        for x in g.get("members", []) or []:
            try:
                k = int(str(x).strip())
            except Exception:
                continue
            if 1 <= k <= n and k not in used and k not in mem:
                mem.append(k)
        if len(mem) >= 2:
            used.update(mem)
            groups.append({"name": str(g.get("name") or "").strip()[:120], "members": mem})
    return groups


# ============================================================================ 1c policies
POLICY_PROMPT = (
    "You design evidence-retrieval policies for a hybrid keyword (BM25) + dense search engine over ONE patient's "
    "clinical notes (@@N@@ visits).\n\nPatient summary:\n@@SUMMARY@@\n\n"
    "=== Target entity ===\n"
    "Entity: @@ENTITY@@ (@@TYPE@@)\n"
    "Wordings used in this patient's notes: @@ALIASES@@\n"
    "Assertions recorded: @@ASSERTIONS@@ (in @@NVIS@@ visits)\n"
    "Source notes where this entity is documented (excerpts):\n\n@@NOTES@@\n\n"
    "Write ONE retrieval policy that finds the notes documenting this entity for this patient. Field rules:\n"
    "- keywords: 3-8 short search terms that appear VERBATIM in the source notes above (copy the record's wording, "
    "abbreviations and spellings; recorded negation or uncertainty wording such as 'no evidence of DVT' is allowed).\n"
    "- search_trajectories: 1-3 short search phrases that combine terms from the notes (e.g. 'chest pain troponin "
    "ECG'). NO dates, NO visit numbers and NO time words (recent, first, last, prior, follow-up, ...).\n"
    "- question_expressions: every common expression that is an EXACT clinical equivalent of this entity, as a "
    "clinician or a patient might name it in a question (short noun phrases: abbreviations, expansions, lay terms, "
    "brand/generic names). No broader or narrower terms, no modifiers, no assertions (no 'history of', 'no'), no "
    "dates. This list may be empty.\n"
    "Respond with ONLY a JSON object: {\"keywords\": [...], \"search_trajectories\": [...], "
    "\"question_expressions\": [...]}"
)

# ---------------------------------------------------------------------------- shared parsing / normalisation
def parse_json(text: str):
    t = (text or "")
    if "</think>" in t:
        t = t.split("</think>")[-1]
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    cands = [t]
    if "{" in t:
        cands.append(t[t.find("{"): t.rfind("}") + 1])
    if "[" in t:
        cands.append(t[t.find("["): t.rfind("]") + 1])
    for c in cands:
        if not c:
            continue
        try:
            return json.loads(c)
        except Exception:
            pass
    return None


def _strs(v) -> List[str]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()]


def norm_expr(s: str) -> str:
    """Normalisation for expression matching / dedupe: lowercase, punctuation -> space, simple plurals."""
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


MONTHS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
DATE_RE = re.compile(r"\b(19|20)\d\d\b|\b\d{1,4}[/-]\d{1,2}([/-]\d{1,4})?\b|\b" + MONTHS + r"\b\.?\s*\d|\bvisits?\s*#?\d+|\bv\d+\b",
                     re.I)
TEMPORAL_WORDS = {"recent", "recently", "latest", "last", "first", "initial", "initially", "prior", "previous",
                  "previously", "subsequent", "subsequently", "later", "earlier", "before", "after", "during", "since",
                  "until", "timeline", "chronological", "chronology", "date", "dates", "dated", "day", "days", "week",
                  "weeks", "month", "months", "year", "years", "annual", "today", "yesterday", "trend", "trends",
                  "trending", "worsening", "improving", "serial", "follow", "followup", "current", "currently",
                  "ongoing", "time", "times", "now", "earliest", "most", "once", "twice"}
GENERIC_WORDS = {"note", "notes", "visit", "visits", "record", "records", "documentation", "documented", "document",
                 "search", "find", "mention", "mentions", "report", "reports", "patient", "patients", "entry",
                 "entries", "history", "information", "details", "results", "result", "related", "regarding", "about",
                 "with", "from", "for", "and", "the", "any", "all", "of", "in", "on", "to", "or"}


def has_temporal(s: str) -> bool:
    if DATE_RE.search(s or ""):
        return True
    return any(w in TEMPORAL_WORDS for w in re.findall(r"[a-z]+", (s or "").lower()))


def grounded(term: str, corpus_lower: str) -> bool:
    t = " ".join(str(term or "").lower().split())
    return bool(t) and t in corpus_lower


def traj_grounded(traj: str, kws_ok: List[str], corpus_lower: str) -> bool:
    tl = traj.lower()
    if any(k.lower() in tl for k in kws_ok):
        return True
    for w in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", tl):
        if w in GENERIC_WORDS or w in TEMPORAL_WORDS:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", corpus_lower):
            return True
    return False


ASSERTION_WORDS = re.compile(r"\b(no|not|without|negative|denies|denied|suspected|possible|probable|rule out|r/o|"
                             r"history of|h/o|hx of|ruled out)\b", re.I)


def validate_policy(obj, entity_corpus_lower: str, n_query_tokens=None, max_q_tokens: int = 64) -> Tuple[Optional[dict], dict]:
    """Code-side rules (DESIGN §1c). Returns (policy | None, info). policy None iff no grounded keyword remains."""
    info = {"json_ok": isinstance(obj, dict)}
    if not isinstance(obj, dict):
        return None, {**info, "reason": "not_json_object"}
    kws = list(dict.fromkeys(_strs(obj.get("keywords"))))
    trs = list(dict.fromkeys(_strs(obj.get("search_trajectories"))))
    qex = _strs(obj.get("question_expressions"))
    kw_ok = [k for k in kws if grounded(k, entity_corpus_lower)]
    tr_ok = [t for t in trs if not has_temporal(t) and traj_grounded(t, kw_ok, entity_corpus_lower)]
    info.update(n_keywords_raw=len(kws), n_keywords_kept=len(kw_ok), n_traj_raw=len(trs), n_traj_kept=len(tr_ok),
                n_qexpr_raw=len(qex), extra_keys=sorted(set(obj) - {"keywords", "search_trajectories",
                                                                     "question_expressions"}))
    if not kw_ok:
        return None, {**info, "reason": "no_grounded_keyword"}
    dropped_for_len = 0
    if n_query_tokens is not None:
        while tr_ok and n_query_tokens(" ".join(kw_ok + tr_ok)) > max_q_tokens:
            tr_ok = tr_ok[:-1]; dropped_for_len += 1
        while len(kw_ok) > 1 and n_query_tokens(" ".join(kw_ok)) > max_q_tokens:
            kw_ok = kw_ok[:-1]; dropped_for_len += 1
    info["dropped_for_64_tokens"] = dropped_for_len
    # question_expressions: shape filter here; cross-entity filtering happens per patient (finalise_expressions)
    qx, seen = [], set()
    for e in qex:
        n = norm_expr(e)
        if not n or n in seen or len(n.split()) > 8 or has_temporal(e) or ASSERTION_WORDS.search(e):
            continue
        seen.add(n); qx.append(e.strip())
    info["n_qexpr_shape_ok"] = len(qx)
    return {"keywords": kw_ok, "search_trajectories": tr_ok, "question_expressions_raw": qx}, info


def finalise_expressions(entities: List[dict], policies: Dict[str, dict]) -> Dict[str, List[str]]:
    """Per patient: drop expressions equal to the entity's own name/alias; drop any expression whose normalised form
    matches a name, alias or (proposed) expression of ANOTHER entity of the same patient."""
    own = {e["canonical_entity_id"]: {norm_expr(e["canonical_name"])} | {norm_expr(a) for a in e["aliases"]}
           for e in entities}
    prop = {eid: {norm_expr(x) for x in (p.get("question_expressions_raw") or [])} for eid, p in policies.items()}
    owner: Dict[str, set] = {}
    for eid, s in own.items():
        for n in s:
            owner.setdefault(n, set()).add(eid)
    for eid, s in prop.items():
        for n in s:
            owner.setdefault(n, set()).add(eid)
    out = {}
    for eid, p in policies.items():
        keep, seen = [], set()
        for x in p.get("question_expressions_raw") or []:
            n = norm_expr(x)
            if n in seen or n in own.get(eid, set()) or (owner.get(n, set()) - {eid}):
                continue
            seen.add(n); keep.append(x)
        out[eid] = keep
    return out
