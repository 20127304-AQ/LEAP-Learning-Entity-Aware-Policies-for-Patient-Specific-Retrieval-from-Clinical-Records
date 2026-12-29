"""Synthetic fixtures (NO real patient data): a complete prepared-data tree for forge / chat / ds.

Built-in edge cases: a Forge question with |G| = 6 (> 5), a Forge chunk with a missing date, temporal questions with
before/after/between/since/until/from and an inactive-mask question, a Chat note with a REPEATED heading (two
'Physical Exam' sections -> occ 0 and 1), Chat partial gold, a DS patient with a single note (excluded from
ranking, kept for QA), teacher outputs (summary / entities / policies / expressions) incl. one expression that
copies a benchmark question (overlap check must flag it). Dense embeddings use the synthetic hash encoder.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from .common import ensure_dir, write_json, write_jsonl
from .encoders import SyntheticHashEncoder

DRUGS = ["aspirin", "metformin", "lisinopril", "warfarin", "insulin", "furosemide", "atorvastatin", "amoxicillin"]
PROBLEMS = ["hypertension", "diabetes", "pneumonia", "atrial fibrillation", "renal failure", "anemia", "cellulitis"]


def _visit_text(i: int, pid: str) -> str:
    d, p = DRUGS[i % len(DRUGS)], PROBLEMS[i % len(PROBLEMS)]
    return (f"Visit {i + 1}. Assessment: {p} reviewed. Plan: continue {d} 10 mg daily. Creatinine "
            f"{1.0 + 0.1 * i:.1f} mg/dL. Blood pressure stable. Follow-up arranged for {p}.")


def _build_bundle(d: str, pid: str, docs: List[dict], dataset: str, enc: SyntheticHashEncoder, sectioned=False):
    """docs: [{visit_order, date, text, note_id?, sections?: [(label, text)]}] -> bundle files."""
    import bm25s
    from .vendored.links import build_links
    ensure_dir(d)
    chunks, tl = [], []
    for doc in docs:
        vo = doc["visit_order"]
        tl.append({"pid": pid, "visit_order": vo, "date": doc["date"], "datetime": (doc["date"] + " 00:00:00") if doc["date"] else None,
                   "note_id": doc.get("note_id"), "text": doc["text"]})
        if sectioned:
            occ: Dict[str, int] = {}
            for si, (lab, txt) in enumerate(doc["sections"]):
                o = occ.get(lab, 0); occ[lab] = o + 1
                chunks.append({"chunk_id": f"{pid}_v{vo}_s{si}_chunk0", "pid": pid, "visit_order": vo, "date": doc["date"],
                               "datetime": doc["date"] + " 00:00:00", "note_id": doc["note_id"], "unit": [doc["note_id"], lab, o],
                               "chunk_index": si, "num_tokens": len(txt.split()), "text": txt})
        else:
            words = doc["text"].split()
            for k in range(0, max(1, len(words)), 20):
                chunks.append({"chunk_id": f"{pid}_v{vo}_chunk{k // 20}", "pid": pid, "visit_order": vo,
                               "date": doc["date"], "datetime": (doc["date"] + " 00:00:00") if doc["date"] else None,
                               "note_id": doc.get("note_id"), "chunk_index": k // 20,
                               "num_tokens": len(words[k:k + 20]), "text": " ".join(words[k:k + 20])})
    write_jsonl(os.path.join(d, "chunks.jsonl"), chunks)
    with open(os.path.join(d, "SYNTHETIC"), "w") as f:
        f.write("synthetic fixture: emb.npy holds synthetic_hash vectors (NOT MedCPT)\n")
    write_jsonl(os.path.join(d, "timeline.jsonl"), tl)
    E = enc([c["text"] for c in chunks]).astype(np.float16)
    np.save(os.path.join(d, "emb.npy"), E)
    np.save(os.path.join(d, "emb_nv_embed.npy"), E)     # synthetic stand-in so the nv_embed retriever path runs
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([c["text"] for c in chunks], stopwords="en", show_progress=False), show_progress=False)
    bm.save(os.path.join(d, "bm25_index"))
    # links: the vendored builder expects raw-store fields
    if dataset == "forge":
        raw = [{**c, "person_id": pid, "visit_datetime": c["datetime"]} for c in chunks]
        L = build_links(raw, "internal829")
    else:
        raw = [{**c, "subject_id": pid, "charttime": c["datetime"], "hadm_id": 1000 + int(c["visit_order"]),
                "note_seq": int(c["visit_order"]), "note_id": c.get("note_id") or f"{pid}-DS-{c['visit_order']}"} for c in chunks]
        L = build_links(raw, "mimic")
    L.to_parquet(os.path.join(d, "links.parquet"), index=False)
    return chunks


def _teacher(root: str, dataset: str, pid: str) -> None:
    tdir = ensure_dir(os.path.join(root, "teacher", dataset, pid))
    write_json(os.path.join(tdir, "summary.json"), {"summary_text": f"Synthetic patient {pid}: hypertension and diabetes; "
                                                                      f"aspirin, metformin and lisinopril."})
    ents = [{"canonical_entity_id": f"e{j}", "canonical_name": n, "aliases": [n.upper()], "type": "medication",
             "occurrences": [{"visit_order": 1}]} for j, n in enumerate(["aspirin", "metformin", "lisinopril", "creatinine"])]
    write_jsonl(os.path.join(tdir, "entities.jsonl"), ents)
    write_jsonl(os.path.join(tdir, "policies.jsonl"), [{"canonical_entity_id": e["canonical_entity_id"],
                                                         "keywords": [e["canonical_name"], "mg"],
                                                         "search_trajectories": [f"{e['canonical_name']} dose"]} for e in ents])
    write_jsonl(os.path.join(tdir, "expressions.jsonl"), [
        {"canonical_entity_id": "e0", "question_expressions": ["aspirin dose", "What dose of aspirin was continued after"]},
        {"canonical_entity_id": "e1", "question_expressions": ["metformin therapy"]}])
    write_json(os.path.join(tdir, "done.json"), {"synthetic": True})


def build(root: str) -> dict:
    """Create <root>/datasets/{forge,chat,ds}, <root>/teacher/forge and return a summary."""
    enc = SyntheticHashEncoder()
    ds_root = ensure_dir(os.path.join(root, "datasets"))
    # ------------------------------------------------------------------ Forge (3 patients)
    fq = []
    dates = ["2019-01-05", "2019-02-10", "2019-03-15", "2019-04-20", "2019-05-25", "2019-06-30", "2019-07-04", "2019-08-08"]
    for pi, pid in enumerate(["900001", "900002", "900003"]):
        docs = [{"visit_order": i + 1, "date": dates[i] if not (pid == "900002" and i == 3) else "",
                 "text": _visit_text(i + pi, pid)} for i in range(8)]
        _build_bundle(os.path.join(ds_root, "forge", "bundle", pid), pid, docs, "forge", enc)
        split = "dev" if pid != "900003" else "test"
        qs = [("What dose of aspirin was continued after 2019-03-15?", ["4", "5"]),
              ("Was metformin continued between 10/02/2019 and 20/04/2019?", ["2", "3", "4"]),
              ("How did the creatinine change across all visits?", ["1", "2", "3", "4", "5", "6"]),   # |G| = 6
              ("Which antihypertensive was prescribed?", ["3"])]
        for k, (text, gold) in enumerate(qs):
            fq.append({"qid": f"syn_forge_{pid}_{k}", "pid": pid, "dataset": "forge", "split": split, "question": text,
                       "history": [], "reference_answer": "aspirin 10 mg daily", "gold_units": gold,
                       "unit_type": "visit", "retrieval_eligible": True, "qa_eligible": True,
                       "gold_evidence_eligible": True, "exclusion_reasons": []})
        _teacher(root, "forge", pid)
    write_jsonl(os.path.join(ds_root, "forge", "questions.jsonl"), fq)
    write_json(os.path.join(ds_root, "forge", "splits.json"), {"dev": ["900001", "900002"], "test": ["900003"], "frozen": True,
                                                               "synthetic": True})
    # ------------------------------------------------------------------ Chat (2 patients, section-bounded)
    cq = []
    for pid in ["910001", "910002"]:
        docs = []
        for n in range(3):
            nid = f"{pid}-DS-{n + 1}"
            secs = [("chief complaint", f"Chief Complaint: {PROBLEMS[n]} shortness of breath"),
                    ("physical exam", f"Physical Exam: lungs clear note {n}"),
                    ("discharge medications", f"Discharge Medications: {DRUGS[n]} 20 mg daily"),
                    ("physical exam", f"Physical Exam: repeat exam at discharge edema resolved {n}")]   # repeated heading
            docs.append({"visit_order": n + 1, "date": f"2150-0{n + 1}-1{n}", "note_id": nid,
                         "text": "\n".join(t for _, t in secs), "sections": secs})
        _build_bundle(os.path.join(ds_root, "chat", "bundle_sections", pid), pid, docs, "chat", enc, sectioned=True)
        _teacher(root, "chat", pid)
        hist = []
        items = [("Which medication was listed at discharge on the first admission?", [f"{pid}-DS-1|discharge medications|0"], True),
                 ("What did the repeat physical exam at discharge show after 02/11/2150?", [f"{pid}-DS-2|physical exam|1"], True),
                 ("What was the chief complaint?", [f"{pid}-DS-3|chief complaint|0"], False)]            # partial gold
        for k, (text, gold, ok) in enumerate(items):
            cq.append({"qid": f"syn_chat_{pid}_t{k + 1}", "pid": pid, "dataset": "chat", "split": "dev", "question": text,
                       "history": list(hist), "options": {"A": "metformin", "B": "aspirin", "C": "warfarin", "D": "insulin", "E": "none"},
                       "correct_option": "B", "gold_units": gold, "unit_type": "section", "gold_status": "valid_single_section" if ok else "partially_mapped",
                       "retrieval_eligible": ok, "qa_eligible": True, "gold_evidence_eligible": ok,
                       "exclusion_reasons": [] if ok else ["chat_gold_partially_mapped"]})
            hist.append(text)
    write_jsonl(os.path.join(ds_root, "chat", "questions.jsonl"), cq)
    write_json(os.path.join(ds_root, "chat", "splits.json"), {"dev": ["910001", "910002"], "test": [], "frozen": False, "synthetic": True})
    # ------------------------------------------------------------------ DS (2 patients: one multi-note, one single-note)
    dq = []
    for pid, n_notes in (("920001", 3), ("920002", 1)):
        docs = [{"visit_order": i + 1, "date": f"2160-0{i + 1}-0{i + 2}", "note_id": f"{pid}-DS-{i + 1}",
                 "text": _visit_text(i + 2, pid) + " Discharge diagnosis listed. Discharge instructions given."} for i in range(n_notes)]
        _build_bundle(os.path.join(ds_root, "ds", "bundle", pid), pid, docs, "ds", enc)
        _teacher(root, "ds", pid)
        elig = [str(i + 1) for i in range(n_notes)]
        dq.append({"qid": f"syn_ds_{pid}_0", "pid": pid, "dataset": "ds", "split": "dev",
                   "question": "Which medication was continued at discharge?", "history": [], "reference_answer": "lisinopril",
                   "unit_type": "note", "gold_units": [elig[-1]], "source_unit": elig[-1], "eligible_units": elig,
                   "retrieval_eligible": n_notes >= 2, "qa_eligible": True, "gold_evidence_eligible": True,
                   "exclusion_reasons": [] if n_notes >= 2 else ["single_note_record_excluded_from_ranking"]})
    write_jsonl(os.path.join(ds_root, "ds", "questions.jsonl"), dq)
    write_json(os.path.join(ds_root, "ds", "splits.json"), {"dev": ["920001", "920002"], "test": [], "frozen": False, "synthetic": True})
    _manifests(root, ds_root)
    return {"forge_questions": len(fq), "chat_questions": len(cq), "ds_questions": len(dq), "root": root}


def _manifests(root: str, ds_root: str) -> None:
    """SYNTHETIC private-manifest equivalents (same file names/schemas as the real private manifests)."""
    import csv
    from .common import sha256_file
    md = ensure_dir(os.path.join(root, "manifests"))
    write_json(os.path.join(md, "forge_split.json"), {"dataset": "forge", "frozen": True, "synthetic": True,
                                                       "dev": ["900001", "900002"], "test": ["900003"]})
    write_json(os.path.join(md, "prompt_selection_patients.json"), {"dataset": "forge", "synthetic": True,
                                                                     "pids": ["900002"], "qids": ["syn_forge_900002_0"]})
    for ds, bdir in (("forge", "bundle"), ("chat", "bundle_sections"), ("ds", "bundle")):
        rows = []
        for pid in sorted(os.listdir(os.path.join(ds_root, ds, bdir))):
            cp = os.path.join(ds_root, ds, bdir, pid, "chunks.jsonl")
            rows.append({"pid": pid, "n_chunks": sum(1 for _ in open(cp)), "chunks_sha256": sha256_file(cp)})
        with open(os.path.join(md, f"patients_{ds}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pid", "n_chunks", "chunks_sha256"])
            w.writeheader()
            w.writerows(rows)


def adapters(S) -> dict:
    """Metadata-only patient adapters for SYNTHETIC bundles (lets the patient_lora arm run on fixtures without a GPU;
    the stub generator never loads weights). Refuses real bundles."""
    from .adapters import adapter_dir, write_meta
    from .common import TraceCapError
    from .data import PatientBundle, load_questions
    from .lora import recipe_sha, teacher_sha
    made = 0
    for ds in ("forge", "chat", "ds"):
        try:
            qs = load_questions(S.path("datasets"), ds)
        except Exception:
            continue
        for pid, split in sorted({(q["pid"], q.get("split") or "dev") for q in qs}):
            b = PatientBundle(S.path("datasets"), ds, pid)
            if not b.synthetic:
                raise TraceCapError(f"{ds}/{pid} is not a synthetic bundle; refusing to write stub adapters")
            d = adapter_dir(S.path("adapters"), ds, split, pid)
            if os.path.exists(os.path.join(d, "tracecap_adapter.json")):
                continue
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
                f.write(f"SYNTHETIC stub adapter {ds}/{pid}".encode())
            write_meta(d, {"scope": "patient", "pid": pid, "dataset": ds, "split": split, "snapshot_sha256": b.snapshot_sha,
                           "teacher_sha256": teacher_sha(os.path.join(S.path("teacher"), ds, pid)),
                           "recipe_sha256": recipe_sha(S), "base_revision": S.model("policy_base").get("revision"),
                           "synthetic": True})
            made += 1
    return {"n_written": made}
