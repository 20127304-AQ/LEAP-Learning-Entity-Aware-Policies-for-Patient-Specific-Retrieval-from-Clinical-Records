# VENDORED COPY — frozen TRACE-Lite module (internal provenance; see src/tracecap/vendored/VENDORED.md).
# The body below these two header lines is byte-identical to the frozen source; do not edit (checked by `trace-cap check vendored`).
"""TRACE-Lite S1-B: temporal resolver -- maps policy `temporal_ranges` strings to patient-specific constraints.

Resolution is done against the patient's OWN link rows (MIMIC dates are shifted per patient, so absolute
dates/years are matched against that patient's shifted dates). Constraint kinds:
  docs     -> explicit set of doc_ids (absolute dates, months, years, relative windows, ordinal visits/admissions)
  phase    -> admission | hospital_course | discharge  (matched against traj_phases)
  section  -> canonical section tags (matched against traj_sections)
  unresolved -> fall back to the OLD substring boost
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                          "september", "october", "november", "december"])}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9
NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "twelve": 12, "a": 1, "an": 1}
ORD = {"first": 1, "1st": 1, "initial": 1, "index": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
       "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
UNIT_WORDS = r"(admissions?|visits?|hospitali[sz]ations?|stays?|encounters?|presentations?|episodes?|" \
             r"discharge summar(?:y|ies)|notes?|records?|readmissions?|hospital visits?)"
YEAR = r"(1[89]\d\d|2[0-2]\d\d)"


@dataclass
class Constraint:
    term: str
    kind: str                    # docs | phase | section | unresolved
    doc_ids: Tuple[str, ...] = ()
    phases: Tuple[str, ...] = ()
    sections: Tuple[str, ...] = ()
    how: str = ""

    def to_dict(self):
        return {"term": self.term, "kind": self.kind, "n_docs": len(self.doc_ids), "phases": list(self.phases),
                "sections": list(self.sections), "how": self.how}


def _docs(pl: pd.DataFrame) -> pd.DataFrame:
    d = pl.drop_duplicates("doc_id")[["doc_id", "date", "doc_position", "admission_id", "admission_position"]].copy()
    d["d"] = pd.to_datetime(d["date"], errors="coerce")
    return d.sort_values("doc_position")


def _date_from_match(y, m, d):
    try:
        return pd.Timestamp(year=int(y), month=int(m), day=int(d))
    except Exception:
        return None


def _parse_dates(t: str, flavour: str) -> List[pd.Timestamp]:
    out = []
    for m in re.finditer(r"\b" + YEAR + r"-(\d{1,2})-(\d{1,2})\b", t):
        out.append(_date_from_match(m.group(1), m.group(2), m.group(3)))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/" + YEAR + r"\b", t):
        a, b = int(m.group(1)), int(m.group(2))
        dd, mm = (a, b) if flavour == "internal" else (b, a)     # Internal-829 = AU dd/mm/yyyy
        out.append(_date_from_match(m.group(3), mm, dd))
    mon = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
    for m in re.finditer(r"\b" + mon + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+" + YEAR + r"\b", t):
        out.append(_date_from_match(m.group(3), MONTHS[m.group(1)], m.group(2)))
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + mon + r",?\s+" + YEAR + r"\b", t):
        out.append(_date_from_match(m.group(3), MONTHS[m.group(2)], m.group(1)))
    for m in re.finditer(r"\b" + mon + r"\s+(\d{1,2})\s*[-–]\s*(\d{1,2}),?\s+" + YEAR + r"\b", t):
        out.append(_date_from_match(m.group(4), MONTHS[m.group(1)], m.group(2)))
        out.append(_date_from_match(m.group(4), MONTHS[m.group(1)], m.group(3)))
    return [x for x in out if x is not None]


def _month_year(t: str) -> List[Tuple[int, int]]:
    mon = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
    out = [(int(m.group(2)), MONTHS[m.group(1)]) for m in re.finditer(r"\b" + mon + r",?\s+" + YEAR + r"\b", t)]
    out += [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r"\b" + YEAR + r"-(\d{1,2})\b(?!-)", t)
            if 1 <= int(m.group(2)) <= 12]
    return out


def resolve_term(term: str, pl: pd.DataFrame, flavour: str = "mimic") -> Constraint:
    """pl = the patient's link rows. Returns ONE constraint for one temporal_ranges string."""
    raw = str(term)
    t = raw.lower().strip()
    docs = _docs(pl)
    if not t:
        return Constraint(raw, "unresolved", how="empty")
    # ---- absolute: before/after/between dates
    dates = _parse_dates(t, flavour)
    if dates:
        if (re.search(r"\b(between|from)\b", t) or re.search(r"\d\s*(to|-|–|until)\s*\d", t)) and len(dates) >= 2:
            lo, hi = min(dates), max(dates)
            sel = docs[(docs.d >= lo) & (docs.d <= hi)]
            how = f"between {lo.date()} and {hi.date()}"
        elif re.search(r"\b(before|prior to|until|preceding|pre)\b", t):
            sel = docs[docs.d < dates[0]]
            how = f"before {dates[0].date()}"
        elif re.search(r"\b(after|since|following|post|subsequent to)\b", t):
            sel = docs[docs.d > dates[0]]
            how = f"after {dates[0].date()}"
        else:
            d0 = dates[0]
            if flavour == "internal":
                sel = docs[docs.d == d0]
                how = f"same day {d0.date()}"
                if sel.empty:
                    delta = (docs.d - d0).abs()
                    if len(delta) and delta.min() <= pd.Timedelta(days=3):
                        sel = docs[delta == delta.min()]
                        how = f"nearest day to {d0.date()} (<=3d)"
            else:   # MIMIC DS charttime ~ discharge day: the admission that starts on d0 is the next DS on/after d0
                win = docs[(docs.d >= d0 - pd.Timedelta(days=1)) & (docs.d <= d0 + pd.Timedelta(days=60))]
                if not win.empty:
                    sel = win.sort_values("d").head(1)
                    how = f"first note on/after {d0.date()} (<=60d)"
                else:
                    delta = (docs.d - d0).abs()
                    sel = docs[delta == delta.min()] if len(delta) and delta.min() <= pd.Timedelta(days=365) else docs.iloc[0:0]
                    how = f"nearest note to {d0.date()} (<=365d)"
        if not sel.empty:
            return Constraint(raw, "docs", tuple(sel.doc_id), how=how)
        return Constraint(raw, "unresolved", how=f"date(s) {', '.join(str(x.date()) for x in dates)} not in patient record")
    my = _month_year(t)
    if my:
        y, m = my[0]
        sel = docs[(docs.d.dt.year == y) & (docs.d.dt.month == m)]
        if sel.empty and flavour != "internal":   # DS date may fall in the next month
            nxt = pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(1) + pd.Timedelta(days=31)
            sel = docs[(docs.d >= pd.Timestamp(year=y, month=m, day=1)) & (docs.d <= nxt)].head(1)
        return Constraint(raw, "docs", tuple(sel.doc_id), how=f"month {y}-{m:02d}") if not sel.empty else \
            Constraint(raw, "unresolved", how=f"month {y}-{m:02d} not in record")
    ym = re.search(r"\b" + YEAR + r"\b", t)
    if ym:
        y = int(ym.group(1))
        if re.search(r"\b(before|prior to|until)\b", t):
            sel, how = docs[docs.d.dt.year < y], f"before year {y}"
        elif re.search(r"\b(after|since)\b", t):
            sel, how = docs[docs.d.dt.year > y], f"after year {y}"
        else:
            sel, how = docs[docs.d.dt.year == y], f"year {y}"
        return Constraint(raw, "docs", tuple(sel.doc_id), how=how) if not sel.empty else \
            Constraint(raw, "unresolved", how=f"{how} not in record")
    # ---- relative windows anchored on the patient's last record
    m = re.search(r"\b(last|past|previous|prior|recent|preceding)\s+(\d+|" + "|".join(NUMWORDS) + r")?\s*"
                  r"(days?|weeks?|months?|years?)\b", t)
    if m and docs.d.notna().any():
        n = m.group(2)
        n = 1 if n is None else (int(n) if n.isdigit() else NUMWORDS[n])
        unit = m.group(3).rstrip("s")
        days = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}[unit] * n
        end = docs.d.max()
        sel = docs[docs.d >= end - pd.Timedelta(days=days)]
        return Constraint(raw, "docs", tuple(sel.doc_id), how=f"last {n} {unit}(s) before {end.date()}")
    # ---- ordinal visits / admissions (unit: admission group)
    adm = docs.drop_duplicates("admission_id").sort_values("admission_position")
    n_adm = len(adm)
    om = re.search(r"\b(first|1st|initial|index|second|2nd|third|3rd|fourth|4th|fifth|5th)\b(?:\s+\w+){0,2}?\s+" + UNIT_WORDS, t) \
        or re.search(r"\b(first|initial|index)\b$", t)
    if om:
        k = ORD[om.group(1)]
        if k <= n_adm:
            aid = adm.iloc[k - 1].admission_id
            return Constraint(raw, "docs", tuple(docs[docs.admission_id == aid].doc_id), how=f"admission #{k}")
        return Constraint(raw, "unresolved", how=f"admission #{k} > n={n_adm}")
    if re.search(r"\b(most recent|latest|last|final|current|this|recent|present)\b(?:\s+\w+){0,2}?\s+" + UNIT_WORDS, t) \
            or t in ("most recent", "latest", "current", "recent", "recently", "currently", "last"):
        aid = adm.iloc[-1].admission_id
        return Constraint(raw, "docs", tuple(docs[docs.admission_id == aid].doc_id), how="last admission")
    if re.search(r"\bpenultimate\b", t) and n_adm >= 2:
        aid = adm.iloc[-2].admission_id
        return Constraint(raw, "docs", tuple(docs[docs.admission_id == aid].doc_id), how="penultimate admission")
    if re.search(r"\b(prior|previous|earlier|preceding|past)\b(?:\s+\w+){0,2}?\s+" + UNIT_WORDS, t):
        if n_adm >= 2:
            last = adm.iloc[-1].admission_id
            return Constraint(raw, "docs", tuple(docs[docs.admission_id != last].doc_id), how="all but last admission")
        return Constraint(raw, "unresolved", how="no prior admission")
    if re.search(r"\b(subsequent|later|follow-?up|repeat)\b\s+" + UNIT_WORDS + r"|\breadmission", t):
        if n_adm >= 2:
            first = adm.iloc[0].admission_id
            return Constraint(raw, "docs", tuple(docs[docs.admission_id != first].doc_id), how="all but first admission")
        return Constraint(raw, "unresolved", how="no subsequent admission")
    # ---- phases (checked after ordinals so 'first admission' is not read as the admission phase)
    if re.search(r"\b(during|throughout|over)\b.*\b(hospital|course|stay|hospitali[sz]ation|admission|inpatient)\b|"
                 r"\bhospital course\b|\binpatient\b|\bin[- ]hospital\b|\bwhile admitted\b|\bduring (the )?stay\b", t):
        return Constraint(raw, "phase", phases=("hospital_course",), how="phase hospital_course")
    if re.search(r"\b(post[- ]?discharge|after discharge|follow[- ]?up|outpatient)\b", t):
        return Constraint(raw, "section", sections=("followup", "discharge_instructions"), how="followup/discharge instructions")
    if re.search(r"\b(at|on|upon|before|prior to)?\s*discharge\b", t):
        return Constraint(raw, "phase", phases=("discharge",), how="phase discharge")
    if re.search(r"\b(on|at|upon)\s+(admission|presentation|arrival)\b|^admission$|\bpresenting\b|\bpresentation\b|"
                 r"\bin the (ed|emergency department)\b|\btriage\b|\bon arrival\b|\bpre-?admission\b|\bprior to admission\b", t):
        return Constraint(raw, "phase", phases=("admission",), how="phase admission")
    if re.search(r"\b(past medical history|medical history|pmh|past history|surgical history|history of)\b|^history$|\bchronic\b", t):
        return Constraint(raw, "section", sections=("pmh",), how="section pmh")
    if re.search(r"\bchief complaint\b", t):
        return Constraint(raw, "section", sections=("chief_complaint",), how="section chief_complaint")
    if re.search(r"\b(history of present illness|hpi)\b", t):
        return Constraint(raw, "section", sections=("hpi",), how="section hpi")
    return Constraint(raw, "unresolved", how="no rule")


def resolve(terms: Sequence[str], pl: pd.DataFrame, flavour: str = "mimic") -> List[Constraint]:
    return [resolve_term(t, pl, flavour) for t in (terms or []) if str(t).strip()]


def constraint_mask(constraints: Sequence[Constraint], pl: pd.DataFrame) -> Optional[np.ndarray]:
    """Union of resolved constraints over the patient's rows (aligned to pl). None if nothing resolved."""
    res = [c for c in constraints if c.kind != "unresolved"]
    if not res:
        return None
    m = np.zeros(len(pl), dtype=bool)
    secs = pl["traj_sections"].fillna("").str.split("|")
    phs = pl["traj_phases"].fillna("").str.split("|")
    for c in res:
        if c.kind == "docs":
            m |= pl["doc_id"].isin(set(c.doc_ids)).to_numpy()
        elif c.kind == "phase":
            m |= phs.apply(lambda s: bool(set(s) & set(c.phases))).to_numpy()
        elif c.kind == "section":
            m |= secs.apply(lambda s: bool(set(s) & set(c.sections))).to_numpy()
    return m


_Q_TEMPORAL = [
    r"\b" + YEAR + r"-\d{1,2}-\d{1,2}\b",
    r"\b\d{1,2}/\d{1,2}/" + YEAR + r"\b",
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:\d{1,2},?\s+)?" + YEAR + r"\b",
    r"\b(?:first|1st|initial|index|second|2nd|third|3rd|fourth|4th|most recent|latest|last|final|prior|previous|"
    r"subsequent|penultimate)\s+(?:\w+\s+){0,2}?" + UNIT_WORDS,
    r"\b(?:on|at|upon)\s+(?:admission|discharge|presentation|arrival)\b",
    r"\bduring (?:the |his |her |their )?(?:hospital (?:course|stay)|hospitali[sz]ation|stay)\b",
    r"\b(?:last|past|previous)\s+(?:\d+|one|two|three|six|twelve)\s+(?:days?|weeks?|months?|years?)\b",
]


def extract_question_temporal(question: str) -> List[str]:
    """Regex-only temporal phrase extraction from a QUESTION (no LLM) -- used for question-as-query runs so
    feature B has temporal_ranges to work with. Order-preserving, deduplicated."""
    out = []
    for p in _Q_TEMPORAL:
        for m in re.finditer(p, str(question or ""), re.I):
            s = m.group(0).strip()
            if s.lower() not in [x.lower() for x in out]:
                out.append(s)
    return out


# ======================================================================================================================
# [TRACE-CAP Preflight Feasibility Tests — GAP G1] PATCHED COPY (the frozen/shared package is NOT modified).
# Known bug: _Q_TEMPORAL pattern 1 captured only the bare ISO date, so "before/after/since/between <date>" reached
# resolve_term() without its operator and resolved to "same day". Fix = widen the QUESTION extractor only:
# operator phrases (between/from D and D; before/after/since/prior to/until/following/from D) are captured first and
# bare-date matches lying inside an operator span are suppressed. resolve_term() is UNCHANGED (so 'since' = strictly
# after, 'until' = strictly before, 'from D' alone falls through to 'same day' — documented, not changed here).
_DATE_ALT = (r"(?:" + YEAR + r"-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/" + YEAR +
             r"|(?:january|february|march|april|may|june|july|august|september|october|november|december|"
             r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+" + YEAR +
             r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:january|february|march|april|may|june|july|august|september|october|"
             r"november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?,?\s+" + YEAR + r")")
_Q_OPERATOR = [
    r"\b(?:between|from)\s+" + _DATE_ALT + r"\s+(?:and|to|until|through|-|–)\s+" + _DATE_ALT,
    r"\b(?:before|after|since|prior\s+to|until|following|from)\s+(?:the\s+)?(?:visit\s+on\s+|date\s+of\s+)?" + _DATE_ALT,
    # v2: up to 6 intervening words (no sentence punctuation), e.g. "after the admission on <date>"
    r"\b(?:before|after|since|prior\s+to|until|following)\s+(?:[^\s?.;,]+\s+){1,6}?(?:on\s+|of\s+|dated\s+)?" + _DATE_ALT,
]
_extract_question_temporal_original = extract_question_temporal


def extract_question_temporal(question: str) -> List[str]:   # noqa: F811  (patched)
    q = str(question or "")
    out, spans = [], []
    for p in _Q_OPERATOR:
        for m in re.finditer(p, q, re.I):
            if any(a <= m.start() < b for a, b in spans):
                continue
            spans.append((m.start(), m.end()))
            s = m.group(0).strip()
            if s.lower() not in [x.lower() for x in out]:
                out.append(s)
    for p in _Q_TEMPORAL:
        for m in re.finditer(p, q, re.I):
            if any(a <= m.start() < b for a, b in spans):
                continue
            s = m.group(0).strip()
            if s.lower() not in [x.lower() for x in out]:
                out.append(s)
    return out
