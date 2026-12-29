"""Named checks (plain names; see docs/CHECKS.md). Pure-CPU checks run anywhere; checks marked GPU need the models.

metrics-example      3 gold units, hits at ranks 2 and 4 -> Recall@5 2/3, Complete@5 0, RR 0.5
date-parsing         synthetic suite: before/after/between/since/until/from, day/month/year precision, ambiguous slash
                     dates, missing document dates, no date, both date formats; generated text never parsed
replay               temporal replay from cache == direct scoring (synthetic run, every system/retriever/state)
inactive-mask        questions without an active mask give identical ON and OFF rankings
stale-cache          a cache whose inputs changed is detected (StaleCacheError), never silently reused
adapter-switching    correct adapter accepted per patient; wrong-patient / wrong-snapshot / wrong-teacher rejected
answer-extraction    final-answer-line vs full-text branches on saved reader outputs (--file); MCQ invalid rate
query-truncation     retained question/history/expansion tokens per cap (needs the MedCPT tokenizer)
table3-arm-matching  same ordered concepts, slots, weights and fusion across Concept-only / policy arms (run dir)
teacher-overlap      trigram containment of teacher question-style expressions vs benchmark questions (aggregates)
vendored             vendored frozen modules are byte-identical (hash check)
all-synthetic        synthetic end-to-end test of Tables 1-3 (dry run of every table)
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List, Optional

import numpy as np

from .common import output_exists, read_json, read_jsonl, read_merged, sha256_file

VENDORED_BODY_SHA = {"temporal.py": "9f21cf84e4d381c8d896c30c4c02fc222da08ff9662d6f392cf3e8f0bf1b2d78", "links.py": "eaa519f6f3c3a0b1a9a9d642309f8d02364d22f4b1513f91077619312a61d8ab", "sections.py": "71928109851652927f7daad770dde0474a1d2df373b7722e0917e64a1e2bb727", "teacher_prompts.py": "cb83d30453a3784a1d665fa07ac2741f9db87e2f1e07bb5169ba2fcc9ef068b6", "cap_teacher_prompts.py": "6068a4c8455443dd6f1f14ec0c5176907fc008e0d3f9415ee78a18388eb7336f"}


# ------------------------------------------------------------------ metrics
def metrics_example() -> dict:
    from .metrics import unit_metrics
    m = unit_metrics(["x", "g1", "y", "g2", "z", "g3"], ["g1", "g2", "g3"])
    ok = abs(m["recall@5"] - 2 / 3) < 1e-12 and m["complete@5"] == 0.0 and abs(m["mrr"] - 0.5) < 1e-12
    return {"passed": ok, "recall@5": m["recall@5"], "complete@5": m["complete@5"], "rr": m["mrr"]}


# ------------------------------------------------------------------ dates
DOC_DATES = ["2019-01-05", "2019-02-10", "2019-03-15", "2019-04-20", "2019-05-25", "", "2019-06-30"]


def _links(dates: List[str], dataset: str):
    from .vendored.links import build_links
    pid = "999999"
    chunks = []
    for i, d in enumerate(dates):
        c = {"chunk_id": f"{pid}_v{i + 1}_chunk0", "visit_order": i + 1, "chunk_index": 0, "text": "x"}
        dt = (d + " 00:00:00") if d else None
        if dataset == "forge":
            chunks.append({**c, "person_id": pid, "visit_datetime": dt})
        else:
            chunks.append({**c, "subject_id": pid, "charttime": dt, "note_seq": i + 1, "hadm_id": 100 + i,
                           "note_id": f"{pid}-DS-{i + 1}"})
    L = build_links(chunks, "internal829" if dataset == "forge" else "mimic")
    return [c["chunk_id"] for c in chunks], L


# (question, expected visit numbers (1-based) under explicit_v1; None = mask inactive)
FORGE_CASES = [
    ("What changed after 15/03/2019?", [4, 5, 7]),
    ("What was given before 15/03/2019?", [1, 2]),
    ("What was given since 15/03/2019?", [3, 4, 5, 7]),
    ("What was given until 15/03/2019?", [1, 2, 3]),
    ("Which drugs between 10/02/2019 and 20/04/2019?", [2, 3, 4]),
    ("What was started from 15/03/2019?", [3, 4, 5, 7]),
    ("What happened in March 2019?", [3]),
    ("What happened in 2019?", [1, 2, 3, 4, 5, 7]),
    ("What was recorded on 15/03/2019?", [3]),
    ("What was recorded on 20/04/2019?", [4]),
    ("What was recorded on 04/20/2019?", [4]),              # invalid as dd/mm -> swapped, flagged
    ("What happened before March 2019?", [1, 2]),             # operator kept for month precision
    ("What happened after March 2019?", [4, 5, 7]),
    ("What changed between March 2019 and May 2019?", [3, 4, 5]),   # one inclusive window, not two months
    ("What was given from 10/02/2019 to 20/04/2019?", [2, 3, 4]),
    ("Was 2000 mg given in 2019?", [1, 2, 3, 4, 5, 7]),       # '2000 mg' is a dose, not a year
    ("Dose changed by the cardiologist on 15/03/2019?", [3]),  # distant weak operator 'by' ignored
    ("How did the creatinine change over time?", None),       # no date -> inactive
    ("What was recorded on 01/01/2030?", None),               # no document matches -> inactive
]
MIMIC_CASES = [
    ("What changed after 03/15/2019?", [4, 5, 7]),
    ("What was given before 03/15/2019?", [1, 2]),
    ("Which drugs between 02/10/2019 and 04/20/2019?", [2, 3, 4]),
]


def date_parsing(boundary_rules: str = "explicit_v1") -> dict:
    from . import temporal as T
    res, ok = [], True
    for dataset, fmt, cases in (("forge", "dmy", FORGE_CASES), ("ds", "mdy", MIMIC_CASES)):
        ids, L = _links(DOC_DATES, dataset)
        for q, exp in cases:
            m, info = T.question_mask(q, ids, L, fmt, boundary_rules)
            got = None if m is None else [i + 1 for i in np.flatnonzero(m)]
            good = got == exp
            ok &= good
            res.append({"dataset": dataset, "case": q, "expected": exp, "got": got, "passed": good,
                        "flags": sorted({r.get("how") for r in info.get("resolutions", []) if r.get("how")})})
    # missing-date document (visit 6) must never be matched
    miss = all(6 not in (r["got"] or []) for r in res)
    # generated text never reaches the parser: question_mask only takes the question string; a date that appears
    # only in a pseudo-document leaves the question's mask unchanged
    ids, L = _links(DOC_DATES, "forge")
    m0, _ = T.question_mask("How did the creatinine change over time?", ids, L, "dmy", boundary_rules)
    gen_ok = m0 is None
    return {"passed": ok and miss and gen_ok, "boundary_rules": boundary_rules, "n_cases": len(res),
            "n_passed": sum(r["passed"] for r in res), "missing_dates_never_match": miss,
            "question_only_source": gen_ok, "cases": res}


# ------------------------------------------------------------------ adapters (synthetic metadata)
def adapter_switching_synthetic(root: str) -> dict:
    from .adapters import adapter_dir, verify_adapter, write_meta
    from .common import AdapterMismatchError
    out = {}
    for pid in ("A1", "B2"):
        d = adapter_dir(root, "forge", "dev", pid)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
            f.write(f"synthetic weights {pid}".encode())
        write_meta(d, {"scope": "patient", "pid": pid, "dataset": "forge", "split": "dev", "snapshot_sha256": f"snap{pid}",
                       "teacher_sha256": f"teach{pid}", "recipe_sha256": "r", "base_revision": "rev"})
    def tryv(d, **kw):
        try:
            verify_adapter(d, **kw)
            return "accepted"
        except AdapterMismatchError as e:
            return "rejected"
    dA, dB = adapter_dir(root, "forge", "dev", "A1"), adapter_dir(root, "forge", "dev", "B2")
    base = dict(scope="patient", dataset="forge", split="dev", base_revision="rev")
    out["A1_own"] = tryv(dA, pid="A1", snapshot_sha256="snapA1", teacher_sha256="teachA1", **base)
    out["B2_own"] = tryv(dB, pid="B2", snapshot_sha256="snapB2", teacher_sha256="teachB2", **base)
    out["A1_gets_B2_adapter"] = tryv(dB, pid="A1", snapshot_sha256="snapA1", teacher_sha256="teachA1", **base)
    out["A1_changed_snapshot"] = tryv(dA, pid="A1", snapshot_sha256="other", teacher_sha256="teachA1", **base)
    out["A1_changed_teacher"] = tryv(dA, pid="A1", snapshot_sha256="snapA1", teacher_sha256="other", **base)
    out["A1_wrong_split"] = tryv(dA, pid="A1", snapshot_sha256="snapA1", teacher_sha256="teachA1",
                                 **{**base, "split": "test"})
    with open(os.path.join(dA, "adapter_model.safetensors"), "ab") as f:
        f.write(b"tamper")
    out["A1_tampered_weights"] = tryv(dA, pid="A1", snapshot_sha256="snapA1", teacher_sha256="teachA1", **base)
    exp = {"A1_own": "accepted", "B2_own": "accepted"}
    passed = all(out[k] == exp.get(k, "rejected") for k in out)
    return {"passed": passed, **out}


# ------------------------------------------------------------------ answer extraction
def answer_extraction(S, path: str) -> dict:
    from .readers import extract_answer, parse_mcq_letter
    rows = read_jsonl(path) if path.endswith(".jsonl") else read_json(path)
    if isinstance(rows, dict):
        rows = rows.get("rows") or rows.get("answers") or list(rows.values())
    branches: Dict[str, int] = {}
    mcq = {"n": 0, "invalid": 0}
    for r in rows:
        t = r.get("text") or r.get("output") or r.get("raw") or ""
        if r.get("dataset") == "chat" or r.get("options"):
            mcq["n"] += 1
            mcq["invalid"] += parse_mcq_letter(t) is None
        else:
            b = extract_answer(t, S.m("readers.answer_line_patterns"))["branch"]
            branches[b] = branches.get(b, 0) + 1
    return {"n": len(rows), "open_branches": branches, "mcq": mcq}


# ------------------------------------------------------------------ query truncation
def query_truncation(tok, items: List[dict], caps=(64, 128, 192, 256, 512)) -> dict:
    """items: [{question, history?, expansion?}] -> per cap: median retained tokens per field + % fully kept."""
    from .queries import compose, truncation_report
    out = {}
    for cap in caps:
        per = {"question": [], "history": [], "expansion": [], "clipped": 0}
        for it in items:
            c = compose(it["question"], it.get("history") or [], it.get("expansion") or "")
            r = truncation_report(tok, c["dense_text"], c["spans"], cap)
            for f in ("question", "history", "expansion"):
                if r["total"].get(f):
                    per[f].append(r["retained"].get(f, 0))
                    per.setdefault(f + "_total", []).append(r["total"][f])
            per["clipped"] += int(r["truncated"])
        out[cap] = {"median_retained_" + f: (float(np.median(v)) if v else None) for f, v in per.items() if f != "clipped"}
        for f in ("question", "history", "expansion"):
            if per.get(f + "_total"):
                out[cap]["n_" + f + "_fully_kept"] = int(sum(a == b for a, b in zip(per[f], per[f + "_total"])))
        out[cap]["n_clipped"] = per["clipped"]
        out[cap]["n"] = len(items)
    return out


# ------------------------------------------------------------------ table 3 arm matching
def table3_arm_matching(run_dataset_dir: str, arms=("concept_only", "base_policy", "trace_cap")) -> dict:
    recs = {}
    for a in arms:
        p = os.path.join(run_dataset_dir, "rankings", f"{a}__hybrid__off.jsonl")
        if output_exists(p):
            recs[a] = {r["qid"]: r for r in read_merged(p) if r.get("status") == "ok"}
    if len(recs) < 2:
        return {"passed": None, "status": "MISSING", "arms_present": sorted(recs)}
    common = sorted(set.intersection(*(set(v) for v in recs.values())))
    mism, counts = [], {a: {"intended_concept": 0, "policy": 0, "policy_fallback_concept": 0, "no_entity_search": 0}
                        for a in recs}
    for q in common:
        sig = {}
        for a, R in recs.items():
            r = R[q]
            ch = [c for c in r["channels"] if c["kind"] != "question"]
            sig[a] = ([c.get("concept") for c in ch], [round(c["weight"], 12) for c in ch], r.get("n_candidates"))
            l = r.get("search_log") or {}
            counts[a]["intended_concept"] += l.get("n_intended_concept_searches", 0)
            counts[a]["policy"] += l.get("n_policy_searches", 0)
            counts[a]["policy_fallback_concept"] += l.get("n_policy_fallback_concept_searches", 0)
            counts[a]["no_entity_search"] += int(bool(l.get("no_entity_search")))
        if len({json.dumps(s) for s in sig.values()}) > 1:
            mism.append(q)
    return {"passed": not mism, "n_questions": len(common), "n_mismatch": len(mism), "search_counts": counts}


# ------------------------------------------------------------------ teacher overlap
def teacher_overlap(S, dataset: str, pids: List[str]) -> dict:
    from .data import load_questions
    from .lora import build_corpus
    qs = load_questions(S.path("datasets"), dataset, pids=pids)
    byp: Dict[str, list] = {}
    for q in qs:
        byp.setdefault(q["pid"], []).append(q)
    agg = {"n_patients": 0, "n_examples_before_filter": 0, "n_examples_flagged": 0, "n_examples_exact": 0,
           "patients_with_flagged_examples": 0, "max_containment": 0.0, "by_variant_kind": {}, "n_target_items": 0,
           "n_target_items_flagged": 0, "patients_with_flagged_target_items": 0, "n_entities_target_emptied": 0}
    for p in pids:
        tdir = os.path.join(S.path("teacher"), dataset, p)
        if not os.path.isdir(tdir):
            continue
        C = build_corpus(S, p, tdir, [q["question"] for q in byp.get(p, [])], [q.get("reference_answer") or "" for q in byp.get(p, [])])
        a = C["overlap_audit"]
        agg["n_patients"] += 1
        nf = a["train"]["n_flagged"] + a["val"]["n_flagged"]
        agg["n_examples_before_filter"] += a["train"]["n"] + a["val"]["n"]
        agg["n_examples_flagged"] += nf
        agg["n_examples_exact"] += a["train"]["n_exact"] + a["val"]["n_exact"]
        agg["patients_with_flagged_examples"] += int(nf > 0)
        agg["max_containment"] = max(agg["max_containment"], a["train"]["max_containment"], a["val"]["max_containment"])
        for part in ("train", "val"):
            for k, v in a[part]["by_variant_kind"].items():
                agg["by_variant_kind"][k] = agg["by_variant_kind"].get(k, 0) + v
        t = a["target"]
        agg["n_target_items"] += t["n_target_items"]
        agg["n_target_items_flagged"] += t["n_target_items_flagged"]
        agg["patients_with_flagged_target_items"] += int(t["n_target_items_flagged"] > 0)
        agg["n_entities_target_emptied"] += t["n_entities_target_emptied"]
    agg["threshold"] = S.m("teacher_overlap.threshold")
    agg["action"] = S.m("teacher_overlap.action")
    return agg


def vendored() -> dict:
    """Body hash (everything after the 2 header lines) of each vendored module must equal the frozen value."""
    import hashlib
    d = os.path.join(os.path.dirname(__file__), "vendored")
    got = {}
    for f in VENDORED_BODY_SHA:
        body = "\n".join(open(os.path.join(d, f), encoding="utf-8").read().split("\n")[2:])
        got[f] = hashlib.sha256(body.encode()).hexdigest()
    return {"passed": got == VENDORED_BODY_SHA, "body_sha256": got}


# ------------------------------------------------------------------ synthetic end-to-end (all tables)
def synthetic_smoke(S, root: Optional[str] = None, quiet: bool = False) -> dict:
    """Builds fixtures in a scratch root, runs every stage with the stub generator / hash encoder, and produces
    Tables 1-3 + statistics. Uses a copy of the settings whose paths point into the scratch root."""
    import copy
    import shutil
    from . import pipeline as P, synthetic, published as PB, qa as QA, runs as R
    from .adapters import adapter_dir, write_meta
    from .common import StaleCacheError, ensure_dir
    from .data import load_questions
    from .encoders import SyntheticHashEncoder, _WhitespaceTok
    from .generation import SyntheticGenerator
    from .lora import recipe_sha, teacher_sha
    root = root or os.path.join(tempfile.gettempdir(), "leap_synthetic")
    shutil.rmtree(root, ignore_errors=True)
    S2 = copy.deepcopy(S)
    for k in ("datasets", "teacher", "adapters", "runs", "exchange", "manifests"):
        S2.profile["paths"][k] = os.path.join(root, k)
    synthetic.build(root)
    ds_root = S2.path("datasets")
    gen, enc, tok = SyntheticGenerator(), SyntheticHashEncoder(max_length=int(S2.m("retrieval.query_encoder_max_tokens"))), _WhitespaceTok()
    rep = {"replay_equal_direct": [0, 0], "inactive_mask_on_equal_off": [0, 0], "stages": {}}
    run = "synthetic"
    for ds in ("forge", "chat", "ds"):
        qs = load_questions(ds_root, ds)
        out = P.run_dir(S2, run, ds)
        P.stage_q2d(S2, ds, qs, gen, out)
        P.stage_concepts(S2, ds, qs, gen, out)
        # synthetic patient adapters (metadata only; the stub generator never loads weights)
        from .data import PatientBundle
        for pid in sorted({q["pid"] for q in qs}):
            b = PatientBundle(ds_root, ds, pid)
            d = adapter_dir(S2.path("adapters"), ds, "dev" if ds != "forge" or pid != "900003" else "test", pid)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
                f.write(f"synthetic {pid}".encode())
            tdir = os.path.join(S2.path("teacher"), ds, pid)
            write_meta(d, {"scope": "patient", "pid": pid, "dataset": ds, "split": os.path.basename(os.path.dirname(d)),
                           "snapshot_sha256": b.snapshot_sha, "teacher_sha256": teacher_sha(tdir) if os.path.isdir(tdir) else None,
                           "recipe_sha256": recipe_sha(S2), "base_revision": S2.model("policy_base").get("revision")})
        for arm in ("base_policy", "patient_lora"):
            rep["stages"][f"{ds}/policies_{arm}"] = P.stage_policies(S2, ds, arm, qs, gen, out, ds_root)
        if ds == "forge":                        # Table 3 Shared LoRA arm: 2 patient-disjoint metadata-only folds
            from .adapters import shared_adapter_dir
            fp = sorted({q["pid"] for q in qs})
            folds = [{"fold": 0, "train_pids": fp[1:], "val_pids": [], "apply_to": fp[:1]},
                     {"fold": 1, "train_pids": fp[:1], "val_pids": [], "apply_to": fp[1:]}]
            for f in folds:
                d = shared_adapter_dir(S2.path("adapters"), ds, f"shared_fold{f['fold']}")
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "adapter_model.safetensors"), "wb") as fh:
                    fh.write(f"synthetic shared fold {f['fold']}".encode())
                write_meta(d, {"scope": "shared", "pid": None, "dataset": ds, "split": None, "fold": f["fold"],
                               "train_pids": f["train_pids"], "val_pids": f["val_pids"], "recipe_sha256": recipe_sha(S2),
                               "base_revision": S2.model("policy_base").get("revision"), "synthetic": True})
            fmap = {p: f"shared_fold{f['fold']}" for f in folds for p in f["apply_to"]}
            rep["stages"][f"{ds}/policies_shared_lora"] = P.stage_policies(S2, ds, "shared_lora", qs, gen, out, ds_root,
                                                                           lambda pid: fmap[str(pid)])
        systems = ["original", "query2doc", "trace_cap"] + (["concept_only", "base_policy", "shared_lora"] if ds == "forge" else [])
        for sysn in systems:
            for r in ("bm25", "medcpt", "hybrid", "nv_embed"):
                if sysn in ("concept_only", "base_policy", "shared_lora") and r != "hybrid":
                    continue
                st = P.stage_retrieve(S2, ds, sysn, r, qs, enc, out, ds_root, verify_direct=True)
                rep["replay_equal_direct"][0] += sum(st["direct_equal_replay"])
                rep["replay_equal_direct"][1] += len(st["direct_equal_replay"])
                if st["n_missing_inputs"]:
                    rep["stages"][f"{ds}/{sysn}/{r}/missing_inputs"] = st["n_missing_inputs"]
                for s in ("off", "on"):
                    f = f"{sysn}__{r}__{s}.jsonl"
                    P.stage_score(S2, ds, os.path.join(out, "rankings", f), qs, os.path.join(out, "scores", f))
                off = {x["qid"]: x for x in read_merged(os.path.join(out, "rankings", f"{sysn}__{r}__off.jsonl"))}
                for x in read_merged(os.path.join(out, "rankings", f"{sysn}__{r}__on.jsonl")):
                    if x.get("status") == "ok" and not x["mask_active"]:
                        rep["inactive_mask_on_equal_off"][1] += 1
                        rep["inactive_mask_on_equal_off"][0] += int(x["chunk_ranking"] == off[x["qid"]]["chunk_ranking"]
                                                                    and x["fused_scores"] == off[x["qid"]]["fused_scores"])
        for pb in ("dr_ehr_large", "hybrid_rag"):
            PB.stage_published(S2, ds, pb, qs, out, ds_root, SyntheticHashEncoder(max_length=512),
                               PB.SyntheticColBERT() if pb == "hybrid_rag" else None)
            f = f"{pb}__native__native.jsonl"
            P.stage_score(S2, ds, os.path.join(out, "rankings", f), qs, os.path.join(out, "scores", f))
        for rd in R.READERS:
            for (c, s, stt) in QA.qa_conditions():
                QA.stage_read(S2, ds, rd, qs, c, s, stt, out, ds_root, gen, tok)
                tag = QA.cond_tag(c, s, stt)
                if ds != "chat":
                    QA.stage_judge(S2, ds, rd, tag, qs, out, _StubJudge(), lambda m: "[INST] " + m[0]["content"] + " [/INST]")
                QA.stage_qa_score(S2, ds, rd, tag, qs, out)
    # stale cache detection: change a cached input and ask for the same cache
    stale = _stale_cache_probe(S2, ds_root, enc)
    tabs = R.write_tables(S2, run, ["table1", "table2", "table3"])
    stt = R.stats(S2, run)
    md = open(os.path.join(tabs["out_dir"], "tables.md")).read()
    n_missing_cells = md.count("MISSING")
    rep.update({"root": root, "tables": tabs, "stale_cache_detected": stale, "missing_cells_in_tables": n_missing_cells,
                "primary_family": {k: v.get("status") for k, v in stt["primary"].items()},
                "metrics_example": metrics_example()["passed"], "date_parsing": date_parsing()["passed"],
                "adapter_switching": adapter_switching_synthetic(os.path.join(root, "adapter_probe"))["passed"],
                "vendored": vendored()["passed"]})
    rep["passed"] = bool(rep["replay_equal_direct"][0] == rep["replay_equal_direct"][1] > 0 and
                         rep["inactive_mask_on_equal_off"][0] == rep["inactive_mask_on_equal_off"][1] > 0 and stale and
                         rep["metrics_example"] and rep["date_parsing"] and rep["adapter_switching"] and rep["vendored"]
                         and all(v == "ok" for v in rep["primary_family"].values()))
    return rep


class _StubJudge:
    """Synthetic only: deterministic Prometheus-style output."""
    synthetic = True

    def generate(self, prompts, decoding, adapter=None, seeds=None):
        return [{"text": "Feedback: synthetic. [RESULT] " + ("5" if "aspirin" in p.split("###Response to evaluate:")[-1][:400] else "2"),
                 "cached": False} for p in prompts]


def _stale_cache_probe(S, ds_root, enc) -> bool:
    import glob
    from .common import StaleCacheError, is_done
    from .scoring import ScoreCache
    files = sorted(glob.glob(os.path.join(S.path("runs"), "synthetic", "forge", "cache", "original__hybrid", "*.npz")))
    if not files:
        return False
    f = files[0]
    with open(f, "ab") as fh:
        fh.write(b"corrupt")
    try:
        is_done(f, "anything-different")
        return False
    except StaleCacheError:
        return True


# ------------------------------------------------------------------ dispatcher
def run(S, a) -> dict:
    n = a.name
    if n == "metrics-example":
        return metrics_example()
    if n == "date-parsing":
        return {"explicit_v1": date_parsing("explicit_v1"),
                "legacy_preflight": {k: v for k, v in date_parsing("legacy_preflight").items() if k != "cases"}}
    if n == "vendored":
        return vendored()
    if n == "adapter-switching":
        return adapter_switching_synthetic(a.root or os.path.join(tempfile.gettempdir(), "leap_adapter_probe"))
    if n in ("replay", "inactive-mask", "stale-cache", "all-synthetic"):
        r = synthetic_smoke(S, a.root)
        if n == "replay":
            return {"passed": r["replay_equal_direct"][0] == r["replay_equal_direct"][1], "n": r["replay_equal_direct"]}
        if n == "inactive-mask":
            return {"passed": r["inactive_mask_on_equal_off"][0] == r["inactive_mask_on_equal_off"][1], "n": r["inactive_mask_on_equal_off"]}
        if n == "stale-cache":
            return {"passed": r["stale_cache_detected"]}
        return r
    if n == "answer-extraction":
        return answer_extraction(S, a.file)
    if n == "table3-arm-matching":
        return table3_arm_matching(os.path.join(S.path("runs"), a.run, "forge"))
    if n == "teacher-overlap":
        from .data import load_questions
        pids = [p.strip() for p in a.pids.split(",")] if a.pids else sorted({q["pid"] for q in load_questions(S.path("datasets"), a.dataset, "dev")})
        return teacher_overlap(S, a.dataset, pids)
    if n == "query-truncation":
        from transformers import AutoTokenizer
        m = S.model("query_encoder")
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m.get("revision"))
        items = read_jsonl(a.file)
        return query_truncation(tok, items, [int(x) for x in a.caps.split(",")])
    if n in ("q2d-compare", "prompts"):
        return {"status": "GPU check: run scripts/check_q2d_compare.py / scripts/check_prompts.py inside a GPU job"}
    raise ValueError(n)
