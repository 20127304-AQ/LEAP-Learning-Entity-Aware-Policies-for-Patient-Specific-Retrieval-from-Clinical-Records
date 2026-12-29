"""Question-derived temporal mask (the ONLY input to temporal boosting).

* Source text: the CURRENT question only (Chat: no history, no options; never generated text). The public entry point
  `question_mask()` takes the question string and the patient's link table — policies, pseudo-documents and reader
  outputs have no path into the parser.
* Term extraction: the preflight operator-v2 extractor (vendored, unmodified): operator phrases
  (between/from D and D; before/after/since/prior to/until/following/from D; operator + up to 6 words + date) are
  captured with their date, bare dates otherwise.
* Dataset date format is passed explicitly (`dmy` = EHRForge dd/mm/yyyy, `mdy` = MIMIC US mm/dd/yyyy). The frozen
  executor hard-coded the Forge rule for every dataset; this module never does.
* Boundary rules (manifest `temporal.boundary_rules`):
    legacy_preflight  vendored resolver unchanged: before/until/prior to = strictly before; after/since = strictly
                      after; between = inclusive; a lone "from D" = same day.
    explicit_v1       before/prior to/preceding = d < start(D)        after/following/post = d > end(D)
                      since/from/starting/as of = d >= start(D)       until/till/through/up to/by = d <= end(D)
                      between/from D1 to D2 = start(D1) <= d <= end(D2) (inclusive)
                      bare D = same-period match (day: dataset bare-date rule below; month/year: whole period)
  Precision: start/end of a date are its day, month (1st..last day) or year (Jan 1..Dec 31). Document dates are
  compared at day level (time of day ignored). Bare day dates keep the frozen dataset rules: Forge same day, else the
  nearest document within 3 days; MIMIC first note on/after D within 60 days, else the nearest within 365 days.
  Ambiguous slash dates are read in the dataset order; if invalid in that order but valid swapped, they are swapped
  and the resolution is flagged `slash_swapped`.
* Missing document dates never match (scores unchanged). Unresolvable terms leave the mask inactive.
Non-date terms (ordinal admissions, relative windows, phases, sections) use the vendored resolver in both modes.
"""
from __future__ import annotations

import calendar
import datetime as _dt
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .vendored import temporal as V

FLAVOUR = {"dmy": "internal", "mdy": "mimic"}
_MON = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                        "dec"])}


def normalise_question_dates(q: str) -> str:
    """Verbatim from the frozen executor: '14-Dec-2018' / '14 Dec 2018' -> '2018-12-14'."""
    def rep(m):
        d, mon, y = int(m.group(1)), m.group(2).lower()[:3], int(m.group(3))
        if mon not in _MON:
            return m.group(0)
        try:
            return _dt.date(y, _MON[mon], d).isoformat()
        except ValueError:
            return m.group(0)
    return re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)?[-\s]([A-Za-z]{3,9})\.?[-\s,]+((?:19|20)\d\d)\b", rep, str(q or ""))


def question_terms(question: str, date_format: Optional[str] = None, boundary_rules: str = "legacy_preflight") -> List[str]:
    """legacy_preflight: vendored operator-v2 extractor unchanged. explicit_v1: operator-aware date terms from this
    module (operator kept for month/year dates, 'between/from D1 and/to D2' kept as one term, bare years only after a
    temporal preposition and never before a dose unit) + the vendored NON-date terms (ordinals, relative windows...)."""
    qn = normalise_question_dates(question)
    vend = V.extract_question_temporal(qn)
    if boundary_rules != "explicit_v1" or date_format is None:
        return vend
    return explicit_date_terms(qn, date_format) + [t for t in vend if not parse_dates(t, date_format)]


_STRONG_OPS = r"before|prior to|preceding|after|following|subsequent to|since|from|starting|until|till|between"
_WEAK_OPS = r"by|through|up to|post|as of|on or after|on or before"
_YEAR_PREP = re.compile(r"\b(in|during|since|before|after|until|till|from|between|and|to|through|by|year|early|late|mid)\W*$")
_UNIT_NEXT = re.compile(r"^\s*(mg|mcg|ug|g|kg|ml|l|units?|iu|cc|meq|mmol|%|tablets?|doses?)\b")


def explicit_date_terms(qn: str, date_format: str) -> List[str]:
    t = qn.lower()
    ds = []
    for d in parse_dates(t, date_format):
        if d["precision"] == "year":
            pre, post = t[max(0, d["pos"] - 20):d["pos"]], t[d["end_pos"]:d["end_pos"] + 12]
            if not _YEAR_PREP.search(pre) or _UNIT_NEXT.match(post):
                continue
        ds.append(d)
    terms, i = [], 0
    while i < len(ds):
        d = ds[i]
        prev_end = ds[i - 1]["end_pos"] if i > 0 else 0
        pre = t[max(prev_end, d["pos"] - 120):d["pos"]]
        if i + 1 < len(ds):
            mid = t[d["end_pos"]:ds[i + 1]["pos"]]
            # "between/from [the ...] D1 [...] and/to [the ...] D2" within one clause -> one inclusive window
            opener = re.search(r"\b(between|from)\b(?:\W+[a-z0-9'’-]+){0,10}?\W*$", pre)
            joined = re.search(r"\b(and|to|until|through|till)\b|[-–]", mid)
            short = len(re.findall(r"[a-z0-9'’-]+", mid)) <= 10 and not re.search(r"[?.;]", mid)
            if (opener and joined and short) or re.fullmatch(r"\s*(-|–|to|through)\s*", mid):
                terms.append("between " + t[d["pos"]:d["end_pos"]] + " and " + t[ds[i + 1]["pos"]:ds[i + 1]["end_pos"]])
                i += 2
                continue
        op = None
        clause = re.split(r"[?.;]", pre)[-1]
        m = re.search(r"\b(" + _STRONG_OPS + r")\b(?:\W+[a-z0-9'’-]+){0,14}?\W*$", clause)
        if m:
            op = m.group(1)
        m2 = re.search(r"\b(" + _WEAK_OPS + r")\W*$", clause)
        if m2 and (op is None or m2.start() > m.start()):
            op = m2.group(1)
        if op == "between":
            op = None                                   # 'between' with a single date: treat as a bare date
        terms.append(((op + " ") if op else "") + t[d["pos"]:d["end_pos"]])
        i += 1
    return terms


# ------------------------------------------------------------------ explicit_v1 date parsing with precision
_MONTHS = dict(V.MONTHS)
_MON_ALT = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_Y = r"(1[89]\d\d|2[0-2]\d\d)"


def _day(y, m, d) -> Optional[_dt.date]:
    try:
        return _dt.date(int(y), int(m), int(d))
    except Exception:
        return None


def parse_dates(t: str, date_format: str) -> List[dict]:
    """-> [{start, end, precision, pos, flags}] ordered by position; overlapping matches keep the first/longest."""
    t = t.lower()
    found: List[dict] = []

    def add(pos, end_pos, start, end, prec, flags=()):
        if start is None or end is None:
            return
        if any(not (end_pos <= f["pos"] or pos >= f["end_pos"]) for f in found):
            return
        found.append({"pos": pos, "end_pos": end_pos, "start": start, "end": end, "precision": prec, "flags": list(flags)})

    for m in re.finditer(r"\b" + _Y + r"-(\d{1,2})-(\d{1,2})\b", t):
        d = _day(m.group(1), m.group(2), m.group(3)); add(m.start(), m.end(), d, d, "day")
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/" + _Y + r"\b", t):
        a, b = int(m.group(1)), int(m.group(2))
        dd, mm = (a, b) if date_format == "dmy" else (b, a)
        d, fl = _day(m.group(3), mm, dd), []
        if d is None:
            d, fl = _day(m.group(3), dd, mm), ["slash_swapped"]
        add(m.start(), m.end(), d, d, "day", fl)
    for m in re.finditer(r"\b" + _MON_ALT + r"\s+(\d{1,2})\s*[-–]\s*(\d{1,2}),?\s+" + _Y + r"\b", t):
        mo = _MONTHS[m.group(1)]
        add(m.start(), m.end(), _day(m.group(4), mo, m.group(2)), _day(m.group(4), mo, m.group(3)), "day", ["day_range"])
    for m in re.finditer(r"\b" + _MON_ALT + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+" + _Y + r"\b", t):
        d = _day(m.group(3), _MONTHS[m.group(1)], m.group(2)); add(m.start(), m.end(), d, d, "day")
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + _MON_ALT + r",?\s+" + _Y + r"\b", t):
        d = _day(m.group(3), _MONTHS[m.group(2)], m.group(1)); add(m.start(), m.end(), d, d, "day")
    for m in re.finditer(r"\b" + _MON_ALT + r",?\s+" + _Y + r"\b", t):
        y, mo = int(m.group(2)), _MONTHS[m.group(1)]
        add(m.start(), m.end(), _dt.date(y, mo, 1), _dt.date(y, mo, calendar.monthrange(y, mo)[1]), "month")
    for m in re.finditer(r"\b" + _Y + r"-(\d{1,2})\b(?!-)", t):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            add(m.start(), m.end(), _dt.date(y, mo, 1), _dt.date(y, mo, calendar.monthrange(y, mo)[1]), "month")
    for m in re.finditer(r"\b" + _Y + r"\b", t):
        y = int(m.group(1))
        add(m.start(), m.end(), _dt.date(y, 1, 1), _dt.date(y, 12, 31), "year")
    return sorted(found, key=lambda f: f["pos"])


def operator_of(term: str, n_dates: int) -> str:
    t = term.lower()
    if n_dates >= 2 and (re.search(r"\b(between|from)\b", t) or re.search(r"\d\s*(to|-|–|until|through)\s*\d", t)):
        return "between"
    if re.search(r"\b(before|prior to|preceding|pre)\b", t):
        return "before"
    if re.search(r"\b(until|till|up to|through|by)\b", t):
        return "until"
    if re.search(r"\b(after|following|post|subsequent to)\b", t):
        return "after"
    if re.search(r"\b(since|from|starting|as of)\b", t):
        return "since"
    return "at"


def _resolve_explicit(term: str, pl, date_format: str):
    """explicit_v1 for terms containing a date; None -> not a date term (delegate to the vendored resolver)."""
    import pandas as pd
    dates = parse_dates(term, date_format)
    if not dates:
        return None
    docs = V._docs(pl)
    dd = docs["d"].dt.normalize()
    op = operator_of(term, len(dates))
    first, last = dates[0], dates[-1]
    ts = lambda d: pd.Timestamp(d)
    flags = sorted({f for x in dates for f in x["flags"]})
    if op == "between":
        lo, hi = min(x["start"] for x in dates), max(x["end"] for x in dates)
        sel, how = docs[(dd >= ts(lo)) & (dd <= ts(hi))], f"between {lo} and {hi} inclusive"
    elif op == "before":
        sel, how = docs[dd < ts(first["start"])], f"before {first['start']} exclusive ({first['precision']})"
    elif op == "until":
        sel, how = docs[dd <= ts(first["end"])], f"until {first['end']} inclusive ({first['precision']})"
    elif op == "after":
        sel, how = docs[dd > ts(first["end"])], f"after {first['end']} exclusive ({first['precision']})"
    elif op == "since":
        sel, how = docs[dd >= ts(first["start"])], f"since {first['start']} inclusive ({first['precision']})"
    else:
        if first["precision"] == "day" and first["start"] == first["end"]:
            iso_term = term[:first["pos"]] + first["start"].isoformat() + term[first["end_pos"]:]
            c = V.resolve_term(iso_term, pl, FLAVOUR[date_format])      # frozen dataset-specific bare-date rule
            if flags:
                c.how += f" [{','.join(flags)}]"
            return c
        lo, hi = first["start"], first["end"]
        sel, how = docs[(dd >= ts(lo)) & (dd <= ts(hi))], f"within {lo}..{hi} ({first['precision']})"
        if sel.empty and date_format == "mdy" and first["precision"] == "month":
            nxt = ts(hi) + pd.Timedelta(days=31)                       # frozen MIMIC next-month rule
            sel, how = docs[(dd >= ts(lo)) & (dd <= nxt)].head(1), how + " (+ first note within 31 d after)"
    if flags:
        how += f" [{','.join(flags)}]"
    if not sel.empty:
        return V.Constraint(term, "docs", tuple(sel.doc_id), how=how)
    return V.Constraint(term, "unresolved", how=how + ": no document in range")


def resolve_terms(terms: Sequence[str], pl, date_format: str, boundary_rules: str):
    if date_format not in FLAVOUR:
        raise ValueError(f"date_format must be one of {sorted(FLAVOUR)}, got {date_format!r}")
    out = []
    for t in terms or []:
        if not str(t).strip():
            continue
        c = _resolve_explicit(t, pl, date_format) if boundary_rules == "explicit_v1" else None
        out.append(c if c is not None else V.resolve_term(t, pl, FLAVOUR[date_format]))
    return out


def question_mask(question: str, chunk_ids: Sequence[str], links, date_format: str,
                  boundary_rules: str = "explicit_v1") -> Tuple[Optional[np.ndarray], dict]:
    """-> (boolean mask over chunk_ids or None if inactive, info). info has no clinical text except the terms,
    which are fragments of the question; callers must not export info['terms'] in shared reports."""
    terms = question_terms(question, date_format, boundary_rules)
    info = {"n_terms": len(terms), "terms": terms, "resolutions": [], "active": False, "n_masked": 0,
            "n_candidates": len(chunk_ids), "mixed": False, "all_covering": False}
    if not terms or links is None or len(links) == 0:
        return None, info
    cons = resolve_terms(terms, links, date_format, boundary_rules)
    info["resolutions"] = [{"kind": c.kind, "how": c.how, "n_docs": len(c.doc_ids)} for c in cons]
    m = V.constraint_mask(cons, links)
    if m is None:
        return None, info
    hit = set(links["chunk_id"][m])
    mask = np.array([c in hit for c in chunk_ids], dtype=bool)
    if not mask.any():
        return None, info
    n = int(mask.sum())
    info.update(active=True, n_masked=n, mixed=0 < n < len(chunk_ids), all_covering=n == len(chunk_ids))
    return mask, info
