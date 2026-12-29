"""Data import + validation (CPU; run under Slurm on UIT, never on the login node).

Authorized legacy inputs (exported by the user under the DUA; see README_UIT.md step 2):
  <legacy>/forge/benchmark.csv                                   Forge questions/answers (10,742 rows)
  <legacy>/chat/questions.csv                                    EHRNote-ChatQA questions (16,072 turns)
  <legacy>/ds/ehr_ds_qa.jsonl                                    EHR-DS-QA questions (506 rows)
  <legacy>/manifests/{internal829_gold_visits.json, internal829_questions.csv, chatqa_questions_gold.json,
                      dsqa_eval_primary_478_correct.json, dsqa_notes.json}
  <datasets>/forge/bundle/<pid>/, <datasets>/chat/bundle/<pid>/, <datasets>/ds/bundle/<pid>/   processed bundles
Outputs (canonical, used by every stage):
  <datasets>/<dataset>/questions.jsonl   one record per question (schema: docs/FORMATS.md)
  <datasets>/<dataset>/splits.json       Forge: frozen dev/test from the shipped manifest; Chat/DS: OPEN (all 'all')
  <datasets>/<dataset>/IMPORT.json       counts, exclusions, input hashes
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from .common import MissingInputError, TraceCapError, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .config import RESOURCES

OPTION_KEYS = ("A", "B", "C", "D", "E")
PRIVATE_MANIFESTS = ("forge_split.json", "prompt_selection_patients.json", "patients_forge.csv", "patients_chat.csv",
                     "patients_ds.csv")


def manifest() -> dict:
    """Public expected counts + SHA256 of the authorized source files (no patient or question IDs)."""
    return read_json(os.path.join(RESOURCES, "expected_counts.json"))


def manifests_dir(settings=None) -> str:
    """Private manifests (patient IDs, splits, prompt-selection patients) live OUTSIDE the package.
    Resolution: $LEAP_MANIFESTS (legacy $TRACECAP_MANIFESTS), else machine profile `paths.manifests` (default
    <data_root>/manifests; the profile placeholder ${TRACECAP_DATA_ROOT} is filled from LEAP_DATA_ROOT)."""
    from . import envcompat
    env = envcompat.getenv("MANIFESTS")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if settings is not None:
        return settings.path("manifests")
    root = envcompat.getenv("DATA_ROOT")
    if not root:
        raise MissingInputError("private manifests: set LEAP_MANIFESTS or LEAP_DATA_ROOT (legacy TRACECAP_* accepted; see DATASET_SETUP.md)")
    return os.path.join(os.path.abspath(os.path.expanduser(root)), "manifests")


def private_manifest_path(name: str, settings=None) -> str:
    p = os.path.join(manifests_dir(settings), name)
    if not os.path.exists(p):
        raise MissingInputError(
            f"private manifest '{name}' not found at {p}. Real-data commands need the private manifests "
            f"(patient IDs, splits) from the forge_core/chat_core/ds_core archives; install them with "
            f"`leap data install-archive` or set LEAP_MANIFESTS (DATASET_SETUP.md, step 3). "
            f"Synthetic runs create synthetic manifests with `leap synthetic make`.")
    return p


def prompt_selection(settings=None) -> dict:
    return read_json(private_manifest_path("prompt_selection_patients.json", settings))


def _need(p: str) -> str:
    if not os.path.exists(p):
        raise MissingInputError(f"missing input: {p}")
    return p


def _check_hash(p: str, expected: Optional[str], report: dict) -> None:
    h = sha256_file(p)
    report.setdefault("input_sha256", {})[os.path.basename(p)] = h
    if expected and h != expected:
        report.setdefault("hash_mismatch", []).append(os.path.basename(p))


# ------------------------------------------------------------------ Forge
def import_forge(legacy: str, datasets: str, settings=None) -> dict:
    src = manifest()["datasets"]["forge"]["legacy_sources"]
    rep = {"dataset": "forge"}
    bpath = _need(os.path.join(legacy, "forge", "benchmark.csv"))
    gpath = _need(os.path.join(legacy, "manifests", "internal829_gold_visits.json"))
    _check_hash(bpath, src["benchmark.csv"], rep)
    _check_hash(gpath, src["manifests/internal829_gold_visits.json"], rep)
    rows = list(csv.DictReader(open(bpath, encoding="utf-8")))
    qsha = {}
    mq = os.path.join(legacy, "manifests", "internal829_questions.csv")
    if os.path.exists(mq):
        qsha = {r["qid"]: r["question_sha256"] for r in csv.DictReader(open(mq))}
    split = read_json(private_manifest_path("forge_split.json", settings))
    sp = {p: "dev" for p in split["dev"]}
    sp.update({p: "test" for p in split["test"]})
    psel = set(prompt_selection(settings)["pids"])
    out, sha_bad = [], 0
    for g in read_json(gpath):
        r = rows[int(g["row"])]
        if str(r["person_id"]) != str(g["pid"]):
            raise TraceCapError(f"row {g['row']}: benchmark person_id != gold pid")
        if g["qid"] in qsha and sha256_text(r["question"]) != qsha[g["qid"]]:
            sha_bad += 1
        gold = [str(int(v)) for v in g["gold_visit_orders"]]
        out.append({"qid": g["qid"], "pid": str(g["pid"]), "dataset": "forge", "split": sp.get(str(g["pid"])),
                    "question": r["question"], "history": [], "reference_answer": r["answer"], "unit_type": "visit",
                    "gold_units": gold, "n_gold_units": len(gold), "reasoning_type": r.get("reasoning_type"),
                    "is_temporal": r.get("is_temporal"), "retrieval_eligible": bool(gold), "qa_eligible": True,
                    "gold_evidence_eligible": bool(gold), "exclusion_reasons": [] if gold else ["no_gold_visit"],
                    "prompt_selection_patient": str(g["pid"]) in psel, "cutoff": None})
    write_jsonl(os.path.join(datasets, "forge", "questions.jsonl"), out)
    write_json(os.path.join(datasets, "forge", "splits.json"), {"dev": split["dev"], "test": split["test"], "frozen": True,
                                                                  "prompt_selection_patients": sorted(psel)})
    c = Counter(q["split"] for q in out)
    rep.update({"n_questions": len(out), "by_split": dict(c), "n_gold_gt5": sum(q["n_gold_units"] > 5 for q in out),
                "n_question_sha_mismatch": sha_bad, "n_prompt_selection_questions": sum(q["prompt_selection_patient"] for q in out)})
    write_json(os.path.join(datasets, "forge", "IMPORT.json"), rep)
    return rep


# ------------------------------------------------------------------ Chat
def import_chat(legacy: str, datasets: str, rebuild_sections: bool = False, tokenizer=None) -> dict:
    """Needs section-bounded bundles (index chat-sections) for gold mapping; segmentation alone if they are absent."""
    from .indexing import map_chat_gold, segment
    rep = {"dataset": "chat"}
    src = manifest()["datasets"]["chat"]["legacy_sources"]
    qpath = _need(os.path.join(legacy, "chat", "questions.csv"))
    gpath = _need(os.path.join(legacy, "manifests", "chatqa_questions_gold.json"))
    _check_hash(qpath, src["raw/questions.csv"], rep)
    _check_hash(gpath, src["manifests/chatqa_questions_gold.json"], rep)
    turns = defaultdict(list)
    for r in csv.DictReader(open(qpath, encoding="utf-8")):
        if r["turn_type"] == "content":
            turns[str(r["subject_id"])].append(r)
    gold = {g["qid"]: g for g in read_json(gpath)}
    out, status = [], Counter()
    for pid in sorted(turns):
        tl = read_jsonl(_need(os.path.join(datasets, "chat", "bundle", pid, "timeline.jsonl")))
        texts = {str(r["note_id"]): str(r["text"]) for r in tl}
        upath = os.path.join(datasets, "chat", "bundle_sections", pid, "units.json")
        if os.path.exists(upath):
            units = read_json(upath)
        else:
            units = []
            for r in sorted(tl, key=lambda r: int(r["visit_order"])):
                for u in segment(str(r["text"])):
                    units.append({"unit": [str(r["note_id"]), u["label"], u["occ"]], "start": u["start"], "end": u["end"]})
        hist: List[str] = []
        for r in sorted(turns[pid], key=lambda r: int(r["turn_index"])):
            qid = f"chatqa_{pid}_t{int(r['turn_index'])}"
            g = gold.get(qid)
            if g is None or g["status"] not in ("paired_single", "paired_multi"):
                m = {"status": "unresolved", "gold_units": [], "n_items": 0}
            else:
                m = map_chat_gold(units, texts, g["gold"])
            status[m["status"]] += 1
            ok = m["status"] in ("single", "multi")
            out.append({"qid": qid, "pid": pid, "dataset": "chat", "split": "all", "question": r["question"],
                        "history": list(hist), "options": {k: r[f"option_{k.lower()}"] for k in OPTION_KEYS},
                        "correct_option": r["correct_answer"].strip().upper(), "unit_type": "section",
                        "gold_units": m["gold_units"], "gold_status": m["status"], "retrieval_eligible": ok,
                        "qa_eligible": True, "gold_evidence_eligible": ok,
                        "exclusion_reasons": [] if ok else [f"chat_gold_{m['status']}"], "cutoff": None})
            hist.append(r["question"])          # earlier CONTENT questions only (never source turns or answers)
    write_jsonl(os.path.join(datasets, "chat", "questions.jsonl"), out)
    write_json(os.path.join(datasets, "chat", "splits.json"), {"all": sorted(turns), "frozen": False,
                                                                 "note": "OPEN: no dev/test split defined (splits.chat)"})
    exp = manifest()["datasets"]["chat"]["expected_gold_status"]
    rep.update({"n_questions": len(out), "gold_status": dict(status), "expected_gold_status": exp,
                "gold_status_matches_expected": all(status.get(k, 0) == v for k, v in exp.items()),
                "units_source": "section bundles" if os.path.isdir(os.path.join(datasets, "chat", "bundle_sections")) else "segmentation"})
    write_json(os.path.join(datasets, "chat", "IMPORT.json"), rep)
    return rep


# ------------------------------------------------------------------ DS
def import_ds(legacy: str, datasets: str) -> dict:
    rep = {"dataset": "ds"}
    src = manifest()["datasets"]["ds"]["legacy_sources"]
    jp = _need(os.path.join(legacy, "ds", "ehr_ds_qa.jsonl"))
    ep = _need(os.path.join(legacy, "manifests", "dsqa_eval_primary_478_correct.json"))
    npth = _need(os.path.join(legacy, "manifests", "dsqa_notes.json"))
    for p, k in ((jp, "ehr_ds_qa.jsonl"), (ep, "manifests/dsqa_eval_primary_478_correct.json"), (npth, "manifests/dsqa_notes.json")):
        _check_hash(p, src[k], rep)
    text = {r["qid"]: r for r in read_jsonl(jp)}
    notes = defaultdict(list)
    for n in read_json(npth):
        notes[str(n["subject_id"])].append(str(int(n["visit_order"])))
    out = []
    for e in read_json(ep):
        r = text[e["qid"]]
        if sha256_text(r["question"]) != e["question_sha256"]:
            raise TraceCapError(f"{e['qid']}: question hash mismatch")
        pid = str(e["pid"])
        elig = sorted(set(notes[pid]), key=int)
        src_u = None if e.get("gold_visit_order") is None else str(int(e["gold_visit_order"]))
        reasons = []
        if len(elig) < 2:
            reasons.append("single_note_record_excluded_from_ranking")
        if src_u is None or src_u not in elig:
            reasons.append("no_verified_source_note")
        out.append({"qid": e["qid"], "pid": pid, "dataset": "ds", "split": "all", "question": r["question"], "history": [],
                    "reference_answer": r["reference_answer"], "unit_type": "note", "gold_units": [src_u] if src_u else [],
                    "source_unit": src_u, "eligible_units": elig, "retrieval_eligible": not reasons, "qa_eligible": True,
                    "gold_evidence_eligible": src_u is not None, "exclusion_reasons": reasons, "cutoff": None})
    write_jsonl(os.path.join(datasets, "ds", "questions.jsonl"), out)
    write_json(os.path.join(datasets, "ds", "splits.json"), {"all": sorted({q["pid"] for q in out}), "frozen": False,
                                                               "note": "OPEN: no dev/test split defined (splits.ds)"})
    m = manifest()["datasets"]["ds"]
    rep.update({"n_questions": len(out), "n_retrieval_eligible": sum(q["retrieval_eligible"] for q in out),
                "n_retrieval_patients": len({q["pid"] for q in out if q["retrieval_eligible"]}),
                "expected_retrieval_eligible": m["n_retrieval_eligible"]})
    write_json(os.path.join(datasets, "ds", "IMPORT.json"), rep)
    return rep


# ------------------------------------------------------------------ validation
def validate(datasets: str, dataset: str, check_hashes: bool = True, pids: Optional[List[str]] = None, settings=None) -> dict:
    """Checks processed bundles against the shipped per-patient checksums + canonical question files.
    Returns a report; problems are listed, never silently fixed."""
    from .data import BUNDLE_DIR, PatientBundle
    rep = {"dataset": dataset, "problems": []}
    pat = {r["pid"]: r for r in csv.DictReader(open(private_manifest_path(f"patients_{dataset}.csv", settings)))}
    bdir = os.path.join(datasets, dataset, "bundle")
    present = sorted(os.listdir(bdir)) if os.path.isdir(bdir) else []
    todo = [p for p in (pids or present)]
    rep["n_patients_expected"] = len(pat)
    rep["n_patients_present"] = len(present)
    nbad = 0
    for p in todo:
        if p not in pat:
            rep["problems"].append(f"unknown patient {p}")
            continue
        cp = os.path.join(bdir, p, "chunks.jsonl")
        if not os.path.exists(cp):
            rep["problems"].append(f"{p}: chunks.jsonl missing")
            continue
        if check_hashes and sha256_file(cp) != pat[p]["chunks_sha256"]:
            nbad += 1
            rep["problems"].append(f"{p}: chunks.jsonl checksum differs")
    rep["n_checked"] = len(todo)
    rep["n_checksum_mismatch"] = nbad
    qp = os.path.join(datasets, dataset, "questions.jsonl")
    if os.path.exists(qp):
        qs = read_jsonl(qp)
        rep["n_questions"] = len(qs)
        rep["n_retrieval_eligible"] = sum(q.get("retrieval_eligible", True) for q in qs)
        dup = [k for k, v in Counter(q["qid"] for q in qs).items() if v > 1]
        if dup:
            rep["problems"].append(f"{len(dup)} duplicate qids")
    else:
        rep["problems"].append("questions.jsonl missing (run `leap data import`)")
    if dataset == "chat":
        sdir = os.path.join(datasets, "chat", BUNDLE_DIR["chat"])
        n = len(os.listdir(sdir)) if os.path.isdir(sdir) else 0
        rep["n_section_bundles"] = n
        if n < len(present):
            rep["problems"].append(f"section-bounded bundles: {n}/{len(present)} (run `leap index chat-sections`)")
    rep["ok"] = not rep["problems"]
    return rep


def check_ready(datasets: str, dataset: str, pids: Optional[List[str]] = None, teacher_root: Optional[str] = None) -> dict:
    """Per patient: bundle files, emb rows == chunks, BM25 loads with the right doc count, links rows == chunks,
    questions present, teacher outputs present (Forge). Without pids: dataset-level counts vs expected_counts.json."""
    from .data import BUNDLE_DIR, PatientBundle, list_patients
    qp = os.path.join(datasets, dataset, "questions.jsonl")
    qs = read_jsonl(qp) if os.path.exists(qp) else []
    qpid = Counter(str(q["pid"]) for q in qs)
    all_p = list_patients(datasets, dataset)
    sel = list(pids) if pids else all_p
    rep = {"dataset": dataset, "bundle_dir": BUNDLE_DIR[dataset], "n_patients_checked": len(sel), "patients_not_ready": {}}
    for p in sel:
        issues = []
        try:
            b = PatientBundle(datasets, dataset, p)
            n = len(b.chunks)
            try:
                if b.embeddings("medcpt").shape[0] != n:
                    issues.append("emb rows != chunks")
            except Exception as e:  # noqa: BLE001
                issues.append(f"medcpt embeddings: {type(e).__name__}")
            try:
                if len(b.bm25_scores("medication")) != n:
                    issues.append("bm25 doc count != chunks")
            except Exception as e:  # noqa: BLE001
                issues.append(f"bm25: {type(e).__name__}")
            L = b.links
            if L is None or len(L) != n:
                issues.append("links rows != chunks")
        except Exception as e:  # noqa: BLE001
            issues.append(f"bundle: {type(e).__name__}: {str(e)[:80]}")
        if not qpid.get(str(p)):
            issues.append("no questions (run `leap data import`)")
        if dataset == "forge" and teacher_root is not None:
            td = os.path.join(teacher_root, dataset, str(p))
            if not all(os.path.exists(os.path.join(td, f)) for f in ("summary.json", "entities.jsonl", "policies.jsonl", "expressions.jsonl")):
                issues.append("teacher outputs missing (needed for LEAP training)")
        if issues:
            rep["patients_not_ready"][str(p)] = issues
    rep["n_ready"] = len(sel) - len(rep["patients_not_ready"])
    if not pids:
        exp = manifest()["datasets"][dataset]
        want_p = exp.get("n_patients")
        rep["dataset_level"] = {"n_patients_present": len(all_p), "n_patients_expected": want_p,
                                "n_questions": len(qs), "n_retrieval_eligible": sum(bool(q.get("retrieval_eligible", True)) for q in qs),
                                "patient_count_matches_expected": len(all_p) == want_p}
    rep["ready"] = not rep["patients_not_ready"] and bool(qs) and (bool(pids) or rep["dataset_level"]["patient_count_matches_expected"])
    return rep
