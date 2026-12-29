# VENDORED COPY — frozen TRACE-Lite module (internal provenance; see src/tracecap/vendored/VENDORED.md).
# The body below these two header lines is byte-identical to the frozen source; do not edit (checked by `trace-cap check vendored`).
"""TRACE-Lite CLINICAL TRAJECTORY annotation vocabulary (HEURISTIC, header/regex based).

Everything here is heuristic labelling, NOT deterministic structure. It is kept apart from the
STRUCTURAL link layer (links.py). Canonical section tags are shared by MIMIC discharge summaries
(EHRNoteQA, EHR-DS-QA) and Internal-829 visit documents so that executable search_trajectories
(trajectory.py) can target them on all three stores.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

SECTIONS = ("header", "allergies", "chief_complaint", "procedures", "hpi", "pmh", "social_history",
            "family_history", "physical_exam", "results", "labs", "imaging", "hospital_course",
            "admission_medications", "discharge_medications", "discharge_disposition", "discharge_diagnosis",
            "discharge_condition", "discharge_instructions", "followup", "plan", "assessment", "vitals",
            "progress_note", "allied_health", "nursing_assessment", "ed_triage", "medications", "unknown")

PHASE_OF_SECTION = {
    "header": "admission", "allergies": "admission", "chief_complaint": "admission", "hpi": "admission",
    "pmh": "admission", "social_history": "admission", "family_history": "admission",
    "physical_exam": "admission", "admission_medications": "admission", "ed_triage": "admission",
    "results": "hospital_course", "labs": "hospital_course", "imaging": "hospital_course",
    "procedures": "hospital_course", "hospital_course": "hospital_course", "plan": "hospital_course",
    "assessment": "hospital_course", "vitals": "hospital_course", "progress_note": "hospital_course",
    "allied_health": "hospital_course", "nursing_assessment": "hospital_course", "medications": "hospital_course",
    "discharge_medications": "discharge", "discharge_disposition": "discharge", "discharge_diagnosis": "discharge",
    "discharge_condition": "discharge", "discharge_instructions": "discharge", "followup": "discharge",
    "unknown": "unknown",
}

# ---------------------------------------------------------------- MIMIC discharge summaries
# top-level headers only (line start, then ':'); sub-headers (e.g. exam sub-systems) do not reset the section
MIMIC_HEADERS: List[Tuple[str, str]] = [
    ("header", r"Name|Admission Date|Date of Birth|Service|Attending"),
    ("allergies", r"Allergies"),
    ("chief_complaint", r"Chief Complaint"),
    ("procedures", r"Major Surgical (?:or|and) Invasive Procedures?|Procedures?"),
    ("hpi", r"History of (?:the )?Present(?:ing)? Illness|HPI"),
    ("pmh", r"Past Medical History|PMH|Past Surgical History|PSH|Past Medical/Surgical History"),
    ("social_history", r"Social History"),
    ("family_history", r"Family History"),
    ("physical_exam", r"Physical Exam(?:ination)?|(?:ADMISSION|DISCHARGE|Admission|Discharge) (?:PHYSICAL )?(?:EXAM|Exam)"),
    ("results", r"Pertinent Results|Labs?|Laboratory Data|Imaging|Studies"),
    ("hospital_course", r"Brief Hospital Course|Hospital Course|Summary of Hospital Course"),
    ("admission_medications", r"Medications on Admission|Admission Medications|Home Medications"),
    ("discharge_medications", r"Discharge Medications"),
    ("discharge_disposition", r"Discharge Disposition|Facility"),
    ("discharge_diagnosis", r"Discharge Diagnos[ie]s|Final Diagnos[ie]s|Primary Diagnos[ie]s"),
    ("discharge_condition", r"Discharge Condition"),
    ("discharge_instructions", r"Discharge Instructions"),
    ("followup", r"Follow[- ]?up Instructions|Followup Instructions"),
]
_MIMIC_RE = re.compile(r"(?m)^[ \t]*(?:" + "|".join(f"(?P<s{i}>{p})" for i, (_, p) in enumerate(MIMIC_HEADERS))
                       + r")[ \t]*:")

# ---------------------------------------------------------------- Internal-829 inline headers
INTERNAL_HEADERS: List[Tuple[str, str]] = [
    ("hpi", r"HOPC|HPI|History of Present(?:ing)? (?:Illness|Complaint)|Presenting Complaint|PC"),
    ("pmh", r"PMHx|PMH|Phx|PHx|Past Medical History|PSHx|Past History|Background"),
    ("social_history", r"SHx|Social History|SOCIAL"),
    ("family_history", r"FHx|Family History"),
    ("allergies", r"Allergies|ADRs?"),
    ("medications", r"Medications|Meds|Current Medications|Regular Medications"),
    ("physical_exam", r"O/E|On Examination|Examination|Objective|Exam"),
    ("imaging", r"FINDINGS|Findings|CONCLUSION|Conclusion|TECHNIQUE|Technique|CLINICAL NOTES"),
    ("labs", r"Ix|Investigations|Bloods|Results"),
    ("assessment", r"Impression|Imp|Assessment|Problem List|Issues|Diagnosis"),
    ("plan", r"Plan|PLAN|Mx|Management|Recommendations"),
    ("discharge_medications", r"Discharge Medications|Medications on Discharge"),
    ("discharge_diagnosis", r"Discharge Diagnosis|Principal Diagnosis"),
    ("discharge_disposition", r"Destination on Discharge|Discharge Destination"),
    ("discharge_instructions", r"On Discharge|Discharge Plan|Discharge Instructions"),
    ("followup", r"Follow[- ]?up|F/U"),
]
_INT_RE = re.compile(r"(?<![A-Za-z])(?:" + "|".join(f"(?P<s{i}>{p})" for i, (_, p) in enumerate(INTERNAL_HEADERS))
                     + r")\s*:")

# Internal-829 document kind from the start of the visit text (heuristic)
INTERNAL_DOC_KINDS: List[Tuple[str, str]] = [
    ("discharge", r"^\s*(discharge summary|discharge referral|discharge letter|inpatient discharge|discharge checklist|"
                  r"patient discharge|discharge information|discharge planning|.{0,30}discharge summary)"),
    ("vitals", r"^\s*(observations|vitals|vital signs)"),
    ("imaging", r"^\s*(report pending: images|electrocardiogram|ecg\b|[A-Z0-9 ,()/&\-+]{0,60}clinical notes|"
                r"(ct|cta|ctpa|mri?|mra|xr|x-ray|us|ultrasound|echo|echocardiogram|doppler|nm|pet|fluoro|chest|"
                r"abdo|abdomen|pelvis|brain|spine|cxr|duplex|mammo|mobile chest)\b.{0,60}(clinical notes|clinical history|"
                r"technique|findings|report|contrast|view))"),
    ("labs", r"^\s*(ref\.range|histopathology|cytology|screen for|[A-Z0-9 ,()/&\-+.]{0,40}(serum|plasma|blood|urine|"
             r"coagulation|biochemistry|culture|protein|function|troponin|gas|iron|examination|haematology|hematology|"
             r"covid|virus|swab|vitamin|lipid|electrolytes|glucose|hba1c|ferritin|b12|folate|antibod|pcr|sars|hormone|"
             r"antigen|clostridium|marker|methicillin|vancomycin))"),
    ("ed_triage", r"^\s*(triage|ambulance|ed |emergency|arrival|ed handover|ed patient|ed short stay|presenting complaint|"
                  r"pre-arrival|injury surveillance)"),
    ("admission_note", r"^\s*(clinical synopsis admission|admission|history of present|senior clinician|"
                       r"medical admission|admitting|medication history)"),
    ("progress_note", r"^\s*(progress note|medical care planning|ward round|wr\b|medical review|clinical review|consult|"
                      r"review|team and staff present|escalation of treatment|interdisciplinary|surgical care planning|"
                      r"patient was seen|reason for consultation|impression and plan|referral received|case conference)"),
    ("allied_health", r"^\s*(physiotherapy|occupational therapy|social work|dietetic|speech|allied health|"
                      r"pharmacy|pharmacist|psychology|neuropsychology|podiatry|patient attended physi|ot initial|"
                      r"home assessment|diversional therapy)"),
    ("nursing_assessment", r"^\s*(falls risk|pressure risk|risk screen|risk assessment|patient assessment|"
                           r"patient handling|valuables|belongings|height, weight|clinical care of category|"
                           r"nursing|ed patient belongings|no alert found|4at|no vte|vte risk|risk factors|risk of|"
                           r"behaviour care|safety - risk|btf|refresh all|acd|advance care)"),
]
_DOC_KIND_RE = [(k, re.compile(p, re.I | re.S)) for k, p in INTERNAL_DOC_KINDS]
DOC_KIND_SECTION = {"discharge": "discharge_instructions", "vitals": "vitals", "imaging": "imaging",
                    "labs": "labs", "ed_triage": "ed_triage", "admission_note": "hpi",
                    "progress_note": "progress_note", "allied_health": "allied_health",
                    "nursing_assessment": "nursing_assessment"}
DOC_KIND_PHASE = {"discharge": "discharge", "ed_triage": "admission", "admission_note": "admission"}

# content tags inside a chunk (MIMIC "Pertinent Results" holds labs AND imaging)
LAB_CONTENT = re.compile(r"\b\d{1,2}:\d{2}[AP]M\s+BLOOD\b|\b(WBC|Hgb|Hct|Plt|Creat|BUN|Glucose|Na|K|Cl|HCO3)-\s*\d", re.I)
IMAGING_CONTENT = re.compile(r"\b(CT|CTA|MRI|MRA|CXR|X-?ray|ultrasound|US|echo(cardiogram)?|TTE|TEE|radiograph|"
                             r"IMPRESSION|FINDINGS)\b[ :]", re.I)


def find_headers(text: str, flavour: str) -> List[Tuple[int, str]]:
    """[(char_pos, canonical_section)] in document order."""
    rx, names = (_MIMIC_RE, MIMIC_HEADERS) if flavour == "mimic" else (_INT_RE, INTERNAL_HEADERS)
    out = []
    for m in rx.finditer(text or ""):
        for i, (name, _) in enumerate(names):
            if m.group(f"s{i}") is not None:
                out.append((m.start(), name))
                break
    return out


def internal_doc_kind(text: str) -> str:
    head = (text or "")[:160]
    for k, rx in _DOC_KIND_RE:
        if rx.search(head):
            return k
    return "other"


def content_tags(text: str) -> List[str]:
    t = []
    if LAB_CONTENT.search(text or ""):
        t.append("labs")
    if IMAGING_CONTENT.search(text or ""):
        t.append("imaging")
    return t


def annotate_document(doc_text: Optional[str], chunks: Sequence[dict], flavour: str) -> List[dict]:
    """Section/phase tags for the chunks of ONE document (note or visit), chunks sorted by chunk_index.

    section_at_start = last header strictly before the chunk start (carry-over for mid-section chunks);
    sections = {section_at_start} U headers inside the chunk U content tags (labs/imaging) U doc-kind section.
    If doc_text is None, header positions are reconstructed from chunk texts + start_char.
    """
    if doc_text is not None:
        heads = find_headers(doc_text, flavour)
    else:
        seen, heads = set(), []
        for c in chunks:
            for pos, name in find_headers(c.get("text", ""), flavour):
                ap = int(c.get("start_char", 0)) + pos
                if ap not in seen:
                    seen.add(ap)
                    heads.append((ap, name))
        heads.sort()
    kind = internal_doc_kind(doc_text if doc_text is not None else (chunks[0].get("text", "") if chunks else "")) \
        if flavour == "internal" else "discharge_summary"
    out = []
    for c in chunks:
        s, e = int(c.get("start_char", 0)), int(c.get("end_char", 0))
        before = [n for p, n in heads if p < s]
        inside = [n for p, n in heads if s <= p < e]
        at_start = before[-1] if before else (inside[0] if inside and flavour == "mimic" and
                                               any(p == s for p, _ in heads) else None)
        if at_start is None:
            at_start = DOC_KIND_SECTION.get(kind, "unknown") if flavour == "internal" else "header" \
                if int(c.get("chunk_index", 0)) == 0 else "unknown"
        secs = [at_start] + inside
        if flavour == "internal" and kind in DOC_KIND_SECTION:
            secs.append(DOC_KIND_SECTION[kind])
        ctags = content_tags(c.get("text", ""))
        if flavour == "mimic":
            # labs/imaging content only counts inside results / hospital course / exam context
            if {"results", "hospital_course", "physical_exam"} & set(secs):
                secs += ctags
        else:
            secs += ctags
        secs = list(dict.fromkeys(x for x in secs if x))
        phase_start = DOC_KIND_PHASE.get(kind) if flavour == "internal" and kind in DOC_KIND_PHASE \
            else PHASE_OF_SECTION.get(at_start, "unknown")
        phases = list(dict.fromkeys([phase_start] + [PHASE_OF_SECTION.get(x, "unknown") for x in secs]
                                    + ([DOC_KIND_PHASE[kind]] if kind in DOC_KIND_PHASE else [])))
        phases = [p for p in phases if p != "unknown"] or ["unknown"]
        out.append({"section_at_start": at_start, "sections": secs, "phase_at_start": phase_start,
                    "phases": phases, "doc_kind": kind})
    return out
