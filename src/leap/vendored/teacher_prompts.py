# VENDORED COPY — frozen TRACE demo teacher prompts (MAP/REDUCE summary prompts; internal provenance; see VENDORED.md).
# The body below these two header lines is byte-identical to the frozen source; do not edit (checked by `trace-cap check vendored`).
"""TRACE Demo Backend Build (Internal-829, 3 patients) — teacher (DeepSeek-R1-Distill-Qwen-32B) prompts + validators.

Map-reduce over the patient's own records. No synthetic questions are generated anywhere.
  map    : window of dated visits      -> {window_summary, key_events, entities}
  reduce : all window JSONs            -> {background, main_problems, key_hospital_course, recent_status, key_dates, entities}
  policy : summary + entity source visits -> {entity, entity_type, aliases, keywords, search_trajectories, temporal_ranges}
Dates: the teacher is told to use the VISIT dates in the [Visit k | YYYY-MM-DD hh:mm] headers (the store's date axis),
not dates written inside note bodies (which can be shifted relative to visit_datetime in this dataset).
Pure Python (pydantic only); no modal imports.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

LABEL = "TRACE Demo Backend Build (Internal-829, 3 patients)"
ENTITY_TYPES = ("diagnosis", "medication", "procedure", "lab", "symptom", "event", "other")
ANCHOR_TYPES = ("date", "range", "relative", "admission")


def render_visit(v: dict) -> str:
    return f"[Visit {v['visit_order']} | {str(v['visit_datetime'])[:16]}]\n{str(v['text']).strip()}"


MAP_PROMPT = (
    "You are reading part of ONE patient's longitudinal electronic health record. The notes below are visits "
    "@@A@@-@@B@@ (of @@N@@ in total), in chronological order. Each note starts with a header "
    "[Visit <number> | <visit date and time>].\n\n@@NOTES@@\n\n"
    "Task: extract, using ONLY information written in these notes:\n"
    "1. window_summary: 80-200 words summarising what happened to the patient in these visits.\n"
    "2. key_events: up to 12 important dated events, each {\"date\": \"YYYY-MM-DD\", \"event\": \"...\"}.\n"
    "3. entities: up to 30 clinically important entities documented in these notes (diagnoses, medications, "
    "procedures/imaging, lab tests, symptoms, clinical events). Each entity: {\"name\": short canonical name as "
    "worded in the notes, \"type\": one of diagnosis|medication|procedure|lab|symptom|event|other, "
    "\"first_date\": \"YYYY-MM-DD\", \"last_date\": \"YYYY-MM-DD\", \"evidence_visit_orders\": [visit numbers where it "
    "is documented]}.\n"
    "IMPORTANT: every date must be taken from the [Visit | date] headers (the visit date), NOT from dates written "
    "inside the note text. Do not invent anything.\n"
    "Respond with ONLY a JSON object: {\"window_summary\": \"...\", \"key_events\": [...], \"entities\": [...]}"
)

REDUCE_PROMPT = (
    "You are building a patient profile from partial extractions of ONE patient's longitudinal EHR "
    "(@@N@@ visits, visit dates @@D0@@ to @@D1@@). The partial extractions below come from consecutive windows of "
    "the record, in chronological order:\n\n@@WINDOWS@@\n\n"
    "Produce ONE JSON object with these keys:\n"
    "- \"background\": 1-3 sentences (demographics/comorbidities/context, only if documented).\n"
    "- \"main_problems\": list of 3-8 short bullet strings.\n"
    "- \"key_hospital_course\": 120-300 words, chronological narrative citing visit dates (YYYY-MM-DD).\n"
    "- \"recent_status\": 1-4 sentences about the latest documented status.\n"
    "- \"key_dates\": 5-15 items {\"date\": \"YYYY-MM-DD\", \"event\": \"...\"}, chronological.\n"
    "- \"entities\": a DEDUPLICATED list of 15-40 clinically important entities for this patient (merge synonyms and "
    "spelling variants into one canonical name; union their visit numbers). Each: {\"name\", \"type\" (one of "
    "diagnosis|medication|procedure|lab|symptom|event|other), \"first_date\", \"last_date\", "
    "\"evidence_visit_orders\": [visit numbers]}.\n"
    "LENGTH REQUIREMENTS (summaries shorter than 300 words are REJECTED): background 40-80 words; main_problems 4-8 "
    "items, each a full sentence of 12-30 words that includes the relevant visit date(s); key_hospital_course 200-350 "
    "words; recent_status 40-80 words. The whole summary (background + main_problems + key_hospital_course + "
    "recent_status) must total 300-600 words.\n"
    "Use only facts present in the extractions; all dates are visit dates. Write the JSON compactly on as few lines as "
    "possible (no indentation). Respond with ONLY the JSON object."
)

POLICY_PROMPT = (
    "You design evidence-retrieval policies for a hybrid keyword (BM25) + dense search engine over ONE patient's "
    "clinical notes (@@N@@ visits, visit dates @@D0@@ to @@D1@@).\n\n"
    "Patient summary:\n@@SUMMARY@@\n\n"
    "Target entity: @@ENTITY@@ (type: @@TYPE@@), documented between @@F@@ and @@L@@.\n"
    "Source notes where this entity is documented:\n\n@@NOTES@@\n\n"
    "Write ONE retrieval policy that would find the notes documenting this entity for this patient. Field rules:\n"
    "- aliases: 2-3 natural-language variants a clinician might use for this entity in a question (abbreviations, lay "
    "or alternative clinical names).\n"
    "- keywords: 3-8 short search terms that appear VERBATIM in the source notes above (copy the record's wording, "
    "abbreviations and spellings).\n"
    "- search_trajectories: 1-3 short retrieval steps (e.g. 'ED triage note on 2019-05-04 for chest pain onset', "
    "'serial troponin results later that day').\n"
    "- temporal_ranges: 1-3 anchors, each {\"type\": \"date\"|\"range\"|\"relative\"|\"admission\", \"start\": "
    "\"YYYY-MM-DD\" or null, \"end\": \"YYYY-MM-DD\" or null, \"label\": short description}. Use VISIT dates from the "
    "[Visit | date] headers, inside @@D0@@..@@D1@@. 'date' = one day (end null or equal to start); 'range' = start..end; "
    "'relative'/'admission' = an episode or relative period (give its start/end dates if known).\n"
    "Respond with ONLY a JSON object: {\"entity\": \"@@ENTITY_JSON@@\", \"entity_type\": \"@@TYPE@@\", \"aliases\": [...], "
    "\"keywords\": [...], \"search_trajectories\": [...], \"temporal_ranges\": [...]}"
)


def fill(t: str, **kw) -> str:
    for k, v in kw.items():
        t = t.replace(f"@@{k}@@", str(v))
    return t


# ----------------------------------------------------------------------------- parsing
def strip_think(text: str) -> str:
    return text.split("</think>")[-1] if "</think>" in (text or "") else (text or "")


def parse_json(text: str):
    """Same extraction logic as trace_core.parsing.parse_policy_json (after </think>, fences stripped)."""
    t = strip_think(text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    for cand in (t, t[t.find("{"): t.rfind("}") + 1] if "{" in t else "",
                 t[t.find("["): t.rfind("]") + 1] if "[" in t else ""):
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            pass
    return None


def _date(s) -> Optional[_dt.date]:
    if s is None:
        return None
    try:
        return _dt.date.fromisoformat(str(s).strip()[:10])
    except Exception:
        return None


def _strs(v):
    return [str(x).strip() for x in (v or []) if isinstance(x, (str, int, float)) and str(x).strip()]


# ----------------------------------------------------------------------------- schemas
class Event(BaseModel):
    date: str
    event: str


class Ent(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    type: str = "other"
    first_date: Optional[str] = None
    last_date: Optional[str] = None
    evidence_visit_orders: List[int] = []

    @field_validator("type")
    @classmethod
    def _t(cls, v):
        v = str(v).strip().lower()
        return v if v in ENTITY_TYPES else "other"

    @field_validator("evidence_visit_orders", mode="before")
    @classmethod
    def _v(cls, v):
        out = []
        for x in v or []:
            try:
                out.append(int(str(x).strip()))
            except Exception:
                pass
        return out


class WindowOut(BaseModel):
    window_summary: str = Field(min_length=20)
    key_events: List[Event] = []
    entities: List[Ent] = Field(min_length=1)


class ReduceOut(BaseModel):
    background: str
    main_problems: List[str] = Field(min_length=1)
    key_hospital_course: str = Field(min_length=50)
    recent_status: str
    key_dates: List[Event] = Field(min_length=1)
    entities: List[Ent] = Field(min_length=10)

    @field_validator("main_problems", mode="before")
    @classmethod
    def _mp(cls, v):
        return _strs(v if isinstance(v, list) else [v])


class Anchor(BaseModel):
    type: Literal["date", "range", "relative", "admission"]
    start: Optional[str] = None
    end: Optional[str] = None
    label: str = ""


class PolicyOut(BaseModel):
    entity: str
    entity_type: str = "other"
    aliases: List[str] = []
    keywords: List[str] = Field(min_length=1)
    search_trajectories: List[str] = Field(min_length=1)
    temporal_ranges: List[Anchor] = []

    @field_validator("aliases", "keywords", "search_trajectories", mode="before")
    @classmethod
    def _s(cls, v):
        return _strs(v if isinstance(v, list) else [v])


def render_summary(r: dict) -> str:
    """Patient summary text with the four required headings + a dated key-dates list."""
    mp = "\n".join(f"- {x}" for x in r["main_problems"])
    kd = "\n".join(f"- {e['date']}: {e['event']}" for e in r["key_dates"])
    return (f"Background:\n{r['background'].strip()}\n\nMain problems:\n{mp}\n\n"
            f"Key hospital course:\n{r['key_hospital_course'].strip()}\n\nRecent status:\n{r['recent_status'].strip()}\n\n"
            f"Key dates:\n{kd}")


def summary_word_count(r: dict) -> int:
    body = " ".join([r["background"], " ".join(r["main_problems"]), r["key_hospital_course"], r["recent_status"]])
    return len(body.split())


def anchor_valid(a: dict, d0: _dt.date, d1: _dt.date) -> bool:
    s, e = _date(a.get("start")), _date(a.get("end"))
    if a.get("start") not in (None, "", "null") and s is None:
        return False
    if a.get("end") not in (None, "", "null") and e is None:
        return False
    for x in (s, e):
        if x is not None and not (d0 <= x <= d1):
            return False
    t = a.get("type")
    if t == "date":
        return s is not None and (e is None or e == s)
    if t == "range":
        return s is not None and e is not None and s <= e
    if t in ("relative", "admission"):
        if s and e and s > e:
            return False
        return bool(str(a.get("label", "")).strip()) or s is not None
    return False


def keyword_grounded(kw: str, corpus_lower: str) -> bool:
    return kw.lower() in corpus_lower


def validate_policy(obj, d0, d1, corpus_lower: str, strict: bool = True):
    """Returns (policy_dict | None, info). strict: all anchors valid, 1-3 anchors, >=1 grounded keyword.
    non-strict (salvage after retry): invalid anchors dropped, keywords non-empty."""
    if not isinstance(obj, dict):
        return None, {"reason": "not_json_object"}
    try:
        p = PolicyOut(**obj).model_dump()
    except Exception as e:
        return None, {"reason": f"schema: {str(e)[:120]}"}
    p["keywords"] = list(dict.fromkeys(p["keywords"]))[:8]
    p["aliases"] = [a for a in dict.fromkeys(p["aliases"]) if a.lower() != p["entity"].lower()][:3]
    p["search_trajectories"] = p["search_trajectories"][:3]
    anchors = [a for a in p["temporal_ranges"]]
    good = [a for a in anchors if anchor_valid(a, d0, d1)]
    n_ground = sum(keyword_grounded(k, corpus_lower) for k in p["keywords"])
    info = {"n_anchors": len(anchors), "n_anchors_valid": len(good), "n_keywords": len(p["keywords"]),
            "n_keywords_grounded": n_ground, "n_aliases": len(p["aliases"])}
    if strict:
        if len(good) != len(anchors) or not (1 <= len(anchors) <= 3) or n_ground < 1 or not p["keywords"]:
            info["reason"] = "strict_fail"
            return None, info
    else:
        if not p["keywords"]:
            info["reason"] = "no_keywords"
            return None, info
    p["temporal_ranges"] = good[:3]
    for a in p["temporal_ranges"]:
        for k in ("start", "end"):
            a[k] = str(_date(a[k])) if _date(a.get(k)) else None
    return p, info
