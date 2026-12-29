"""Run matrix, plan / dry-run, Tables 1-3 (Markdown + CSV) and paired patient-level statistics.

Table 1 (per dataset): {original, query2doc, trace_cap} x {bm25, medcpt, hybrid, nv_embed} x {off, on} = 24 paired
  conditions + dr_ehr_large + hybrid_rag (native) = 26 ranking conditions; 78 over three datasets. Actual scoring passes:
  12 cached scoring passes (ON is a CPU replay of the cache) + 2 native passes = 14 per dataset (42 total).
Table 2 (per dataset): 2 readers x (3 systems x 2 states + no retrieval + gold evidence) = 16 QA conditions; 48 total.
Table 3 (Forge, Hybrid, OFF): original, concept_only, base_policy, shared_lora (conditional), trace_cap (patient LoRA).
A condition whose outputs are absent is reported as MISSING (never as zero).
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .common import ensure_dir, output_exists, read_merged, write_json
from .data import load_questions
from .stats import bootstrap_ci, holm, signflip_test

SYS3 = ("original", "query2doc", "trace_cap")
RET4 = ("bm25", "medcpt", "hybrid", "nv_embed")
STATES = ("off", "on")
PUB = ("dr_ehr_large", "hybrid_rag")
T3 = ("original", "concept_only", "base_policy", "shared_lora", "trace_cap")
READERS = ("reader_7b", "reader_32b")
METRICS = {"forge": ("recall@5", "complete@5", "mrr"), "chat": ("recall@5", "complete@5", "mrr"), "ds": ("hit@1", "mrr")}
LABELS = {"original": "", "query2doc": "Query2doc + ", "trace_cap": "LEAP + "}
RLAB = {"bm25": "BM25", "medcpt": "MedCPT", "hybrid": "Hybrid", "nv_embed": "NV-Embed-v2"}


def table1_conditions(dataset: str) -> List[dict]:
    out = [{"table": 1, "dataset": dataset, "system": p, "retriever": "native", "state": "native",
            "file": f"{p}__native__native.jsonl", "scoring_pass": p} for p in PUB]
    for r in RET4:
        for s in SYS3:
            for st in STATES:
                out.append({"table": 1, "dataset": dataset, "system": s, "retriever": r, "state": st,
                            "file": f"{s}__{r}__{st}.jsonl", "scoring_pass": f"{s}__{r}"})
    return out


def table2_conditions(dataset: str) -> List[dict]:
    from .qa import cond_tag, qa_conditions
    return [{"table": 2, "dataset": dataset, "reader": rd, "cond": c, "system": s, "state": st, "tag": cond_tag(c, s, st)}
            for rd in READERS for (c, s, st) in qa_conditions()]


def table3_conditions() -> List[dict]:
    return [{"table": 3, "dataset": "forge", "system": s, "retriever": "hybrid", "state": "off",
             "file": f"{s}__hybrid__off.jsonl", "scoring_pass": f"{s}__hybrid"} for s in T3]


def counts() -> dict:
    t1 = [c for d in ("forge", "chat", "ds") for c in table1_conditions(d)]
    t2 = [c for d in ("forge", "chat", "ds") for c in table2_conditions(d)]
    return {"table1_ranking_conditions": len(t1), "table1_scoring_passes": len({(c["dataset"], c["scoring_pass"]) for c in t1}),
            "table1_cpu_replays": sum(c["state"] == "on" for c in t1), "table2_qa_conditions": len(t2),
            "table3_rows": len(table3_conditions()),
            "table3_new_scoring_passes": len({c["scoring_pass"] for c in table3_conditions()} - {"original__hybrid", "trace_cap__hybrid"})}


# ------------------------------------------------------------------ loading
def _scores(path: str) -> Optional[Dict[str, dict]]:
    if not output_exists(path):
        return None
    return {r["qid"]: r for r in read_merged(path)}


def _agg(rows: Optional[Dict[str, dict]], metric: str) -> dict:
    if rows is None:
        return {"value": None, "status": "MISSING"}
    ok = [r for r in rows.values() if r.get("status") == "ok" and r.get(metric) is not None]
    miss = sum(1 for r in rows.values() if str(r.get("status", "")).startswith("MISSING"))
    if not ok:
        return {"value": None, "status": "MISSING", "n_missing": miss}
    return {"value": float(np.mean([r[metric] for r in ok])), "n": len(ok), "n_patients": len({r["pid"] for r in ok}),
            "n_missing": miss, "status": "INCOMPLETE" if miss else "ok"}


def score_path(S, run: str, dataset: str, file: str) -> str:
    return os.path.join(S.path("runs"), run, dataset, "scores", file)


def qa_path(S, run: str, dataset: str, reader: str, tag: str) -> str:
    return os.path.join(S.path("runs"), run, dataset, "qa", reader, f"{tag}.scored.jsonl")


def _fmt(a: dict, pct: bool = False) -> str:
    if a["value"] is None:
        return "MISSING"
    v = a["value"] * (100 if pct else 1)
    s = f"{v:.1f}" if pct else f"{v:.3f}"
    return s + ("*" if a.get("status") == "INCOMPLETE" else "")


# ------------------------------------------------------------------ tables
def table1(S, run: str, datasets: Sequence[str] = ("forge", "chat", "ds")) -> dict:
    long, md_rows = [], []
    cols = [(d, m) for d in datasets for m in METRICS[d]]
    rows = [("DR.EHR-large", "dr_ehr_large", "native"), ("Hybrid RAG", "hybrid_rag", "native")]
    rows += [(f"{LABELS[s]}{RLAB[r]}", s, r) for r in RET4 for s in SYS3]
    for lab, s, r in rows:
        cells = []
        for d, m in cols:
            if r == "native":
                a = _agg(_scores(score_path(S, run, d, f"{s}__native__native.jsonl")), m)
                cells.append(_fmt(a))
                long.append({"table": 1, "dataset": d, "system": s, "retriever": r, "state": "native", "metric": m, **a})
            else:
                on = _agg(_scores(score_path(S, run, d, f"{s}__{r}__on.jsonl")), m)
                off = _agg(_scores(score_path(S, run, d, f"{s}__{r}__off.jsonl")), m)
                cells.append(f"{_fmt(on)} ({_fmt(off)})")
                for st, a in (("on", on), ("off", off)):
                    long.append({"table": 1, "dataset": d, "system": s, "retriever": r, "state": st, "metric": m, **a})
        md_rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    hdr = "| Retrieval system | " + " | ".join(f"{d.capitalize()} {m.upper().replace('RECALL@5', 'R@5').replace('COMPLETE@5', 'C@5').replace('HIT@1', 'H@1')}" for d, m in cols) + " |"
    md = "\n".join([hdr, "|" + "---|" * (len(cols) + 1)] + md_rows)
    return {"markdown": md, "long": long}


def table2(S, run: str, datasets: Sequence[str] = ("forge", "chat", "ds")) -> dict:
    long, md = [], ["| Reader | Retriever | Method | " + " | ".join(
        {"forge": "Forge Correct %", "chat": "Chat Acc. %", "ds": "DS Correct %"}[d] for d in datasets) + " |",
        "|---|---|---|" + "---|" * len(datasets)]
    names = {"none": "No retrieval", "gold": "Gold evidence", "original": "Original", "query2doc": "Query2doc",
             "trace_cap": "LEAP"}
    for rd in READERS:
        for key in ("none", "original", "query2doc", "trace_cap", "gold"):
            cells = []
            for d in datasets:
                if key in ("none", "gold"):
                    a = _agg(_scores(qa_path(S, run, d, rd, key)), "correct")
                    cells.append(_fmt(a, True))
                    long.append({"table": 2, "dataset": d, "reader": rd, "method": key, "state": None, "metric": "correct", **a})
                else:
                    on = _agg(_scores(qa_path(S, run, d, rd, f"{key}__hybrid__on")), "correct")
                    off = _agg(_scores(qa_path(S, run, d, rd, f"{key}__hybrid__off")), "correct")
                    cells.append(f"{_fmt(on, True)} ({_fmt(off, True)})")
                    for st, a in (("on", on), ("off", off)):
                        long.append({"table": 2, "dataset": d, "reader": rd, "method": key, "state": st, "metric": "correct", **a})
            md.append(f"| {rd.split('_')[1].upper()} | {'—' if key in ('none', 'gold') else 'Hybrid'} | {names[key]} | " + " | ".join(cells) + " |")
    return {"markdown": "\n".join(md), "long": long}


def table3(S, run: str) -> dict:
    names = {"original": "Original", "concept_only": "Concept-only", "base_policy": "Base policy",
             "shared_lora": "Shared LoRA, conditional", "trace_cap": "Patient-specific LoRA"}
    md, long = ["| Method | R@5 | C@5 | MRR | searches/question | policy fallbacks |", "|---|---|---|---|---|---|"], []
    rows = [s for s in T3 if not (s == "shared_lora" and S.m("tables.table3_include_shared_lora", "conditional") == "no")]
    for s in rows:
        sc = _scores(score_path(S, run, "forge", f"{s}__hybrid__off.jsonl"))
        aggs = [_agg(sc, m) for m in METRICS["forge"]]
        rk = os.path.join(S.path("runs"), run, "forge", "rankings", f"{s}__hybrid__off.jsonl")
        n_s = n_fb = None
        if output_exists(rk):
            logs = [r.get("search_log") or {} for r in read_merged(rk) if r.get("status") == "ok"]
            if logs:
                n_s = np.mean([1 + l.get("n_intended_concept_searches", 0) + l.get("n_policy_searches", 0) +
                               l.get("n_policy_fallback_concept_searches", 0) for l in logs])
                n_fb = int(sum(l.get("n_policy_fallback_concept_searches", 0) for l in logs))
        md.append(f"| {names[s]} | " + " | ".join(_fmt(a) for a in aggs) +
                  f" | {'MISSING' if n_s is None else f'{n_s:.2f}'} | {'MISSING' if n_fb is None else n_fb} |")
        for m, a in zip(METRICS["forge"], aggs):
            long.append({"table": 3, "dataset": "forge", "system": s, "retriever": "hybrid", "state": "off", "metric": m, **a})
    return {"markdown": "\n".join(md), "long": long}


# ------------------------------------------------------------------ statistics
def _paired(S, a_path: str, b_path: str, metric: str, reps: int, seed: int) -> dict:
    A, B = _scores(a_path), _scores(b_path)
    if A is None or B is None:
        return {"status": "MISSING"}
    common = sorted(q for q in A if A[q].get("status") == "ok" and B.get(q, {}).get("status") == "ok"
                    and A[q].get(metric) is not None and B[q].get(metric) is not None)
    if not common:
        return {"status": "MISSING"}
    pids = [A[q]["pid"] for q in common]
    d = [float(A[q][metric]) - float(B[q][metric]) for q in common]
    ci = bootstrap_ci(pids, d, reps=reps, seed=seed)
    p = signflip_test(pids, d, reps=int(S.m("evaluation.randomization.reps")), seed=int(S.m("evaluation.randomization.seed")))
    n_excl = len(set(A) | set(B)) - len(common)
    return {"status": "ok", "n_questions": len(common), "n_patients": len(set(pids)), "mean_diff": float(np.mean(d)),
            "ci95": [ci["ci_low"], ci["ci_high"]], "p": p["p_two_sided"],
            "n_not_paired": n_excl}


def contrast_paths(S, run: str, spec: str):
    """spec 'forge/hybrid/off/trace_cap-vs-original/recall@5' or 'forge/hybrid/trace_cap/on-vs-off/recall@5'
    or 'forge/hybrid/trace_cap/on-vs-off/correct@reader_7b'."""
    parts = spec.split("/")
    d, r = parts[0], parts[1]
    if "-vs-" in parts[3] and parts[2] in STATES:
        st, (a, b), m = parts[2], parts[3].split("-vs-"), parts[4]
        return score_path(S, run, d, f"{a}__{r}__{st}.jsonl"), score_path(S, run, d, f"{b}__{r}__{st}.jsonl"), m
    s, (a, b), m = parts[2], parts[3].split("-vs-"), parts[4]
    if m.startswith("correct@"):
        rd = m.split("@", 1)[1]
        return qa_path(S, run, d, rd, f"{s}__{r}__{a}"), qa_path(S, run, d, rd, f"{s}__{r}__{b}"), "correct"
    return score_path(S, run, d, f"{s}__{r}__{a}.jsonl"), score_path(S, run, d, f"{s}__{r}__{b}.jsonl"), m


def stats(S, run: str, families: Optional[Dict[str, List[str]]] = None) -> dict:
    fam = families or S.m("evaluation.families")
    reps, seed = int(S.m("evaluation.bootstrap.reps")), int(S.m("evaluation.bootstrap.seed"))
    out = {}
    for name, specs in fam.items():
        res = {}
        for sp in specs:
            a, b, m = contrast_paths(S, run, sp)
            res[sp] = _paired(S, a, b, m, reps, seed)
        pv = {k: v["p"] for k, v in res.items() if v.get("status") == "ok"}
        adj = holm(pv, float(S.m("evaluation.holm_alpha"))) if pv else {}
        for k in res:
            if k in adj:
                res[k]["holm"] = adj[k]
            elif res[k].get("status") != "ok":
                res[k]["holm"] = "MISSING (family incomplete)"
        out[name] = res
    return out


def write_tables(S, run: str, which: Sequence[str], out_dir: Optional[str] = None) -> dict:
    from . import LABEL
    od = ensure_dir(out_dir or os.path.join(S.path("runs"), run, "tables"))
    res, md = {}, [f"# {LABEL} — run `{run}`", "", "Cells: ON (OFF). MISSING = not run; * = some questions missing.", ""]
    fns = {"table1": lambda: table1(S, run), "table2": lambda: table2(S, run), "table3": lambda: table3(S, run)}
    for w in which:
        t = fns[w]()
        res[w] = t
        md += [f"## {w.replace('table', 'Table ')}", "", t["markdown"], ""]
        with open(os.path.join(od, f"{w}.csv"), "w", newline="") as f:
            keys = sorted({k for r in t["long"] for k in r})
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(t["long"])
    with open(os.path.join(od, "tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    return {"out_dir": od, "files": sorted(os.listdir(od))}


DEFAULT_SPLIT = {"forge": "dev", "chat": "all", "ds": "all"}
T1_ENCODER = {"medcpt": "medcpt", "hybrid": "medcpt", "nv_embed": "nv_embed"}


def _count_files(S, dataset: str, rel: str) -> str:
    """'n/m' = patients of the dataset whose bundle has <rel> (m = patients with chunks.jsonl)."""
    from .data import BUNDLE_DIR, list_patients
    try:
        root = S.path("datasets")
    except Exception:  # noqa: BLE001
        return "0/0"
    pids = list_patients(root, dataset)
    d = os.path.join(root, dataset, BUNDLE_DIR[dataset])
    n = sum(os.path.exists(os.path.join(d, p, rel)) for p in pids)
    return f"{n}/{len(pids)}"


def _dir_count(path: str, marker: str) -> int:
    if not os.path.isdir(path):
        return 0
    return sum(os.path.exists(os.path.join(path, p, marker)) for p in os.listdir(path))


def _dep(name: str, present, command: Optional[str] = None) -> dict:
    ok = present if isinstance(present, bool) else (str(present).split("/")[0] not in ("0", "") and
                                                    str(present).split("/")[0] == str(present).split("/")[-1])
    return {"name": name, "present": present, "ok": bool(ok), **({"command": command} if command else {})}


def plan(S, run: str, datasets: Sequence[str], tables: Sequence[str], split: Optional[str] = None) -> dict:
    """Every logical condition of Tables 1-3 (78 ranking + 48 QA conditions over three datasets + the 5 Forge Table 3
    rows) with: the exact commands that produce it (in order), its dependencies with present/MISSING status, its
    output file and whether that output is present. Generated from the same condition lists as `tables`."""
    from .common import output_exists as _oe
    rows = []
    runs_root = S.path("runs")
    try:
        exch = S.path("exchange")
    except Exception:  # noqa: BLE001
        exch = "$LEAP_DATA_ROOT/exchange"
    for d in datasets:
        sp = split or DEFAULT_SPLIT[d]
        base = os.path.join(runs_root, run, d)
        sel = f"--run {run} --dataset {d} --split {sp}"
        data_ok = os.path.exists(os.path.join(S.path("datasets"), d, "questions.jsonl"))
        data_dep = _dep("data installed (questions.jsonl + bundles)", data_ok,
                        f"leap data setup --dataset {d} --archive {d}_core.tar.gz")
        bundle_dep = ([_dep("Chat section-bounded bundles", _count_files(S, d, "chunks.jsonl"),
                            "leap index chat-sections --dataset chat")] if d == "chat" else [])
        bm25_dep = _dep("BM25 indexes", _count_files(S, d, "bm25_index/params.index.json"),
                        f"leap index build --dataset {d} --retriever bm25")
        emb_dep = {"medcpt": _dep("MedCPT passage embeddings (emb.npy)", _count_files(S, d, "emb.npy"),
                                  (f"leap index chat-sections --dataset chat" if d == "chat"
                                   else f"leap index build --dataset {d} --retriever medcpt")),
                   "nv_embed": _dep("NV-Embed-v2 passage embeddings", _count_files(S, d, "emb_nv_embed.npy"),
                                    f"leap index embed --dataset {d} --encoder nv_embed"),
                   "dr_ehr": _dep("DR.EHR-large passage embeddings", _count_files(S, d, "emb_dr_ehr.npy"),
                                  f"leap index embed --dataset {d} --encoder dr_ehr"),
                   "qwen3": _dep("Qwen3-Embedding-8B passage embeddings", _count_files(S, d, "emb_qwen3.npy"),
                                 f"leap index embed --dataset {d} --encoder qwen3")}
        q2d_cmd = f"leap q2d {sel}"
        q2d_dep = _dep("Query2doc expansions", _oe(os.path.join(base, "q2d", "expansions.jsonl")), q2d_cmd)
        teach_n = _dir_count(os.path.join(S.path("teacher"), d), "TEACHER_META.json")
        teacher_dep = _dep("verified teacher outputs (patients)", teach_n > 0,
                           f"leap teacher generate --dataset {d} --split {sp} --export")
        adapters_n = _dir_count(os.path.join(S.path("adapters"), d, sp), "tracecap_adapter.json")
        lora_dep = _dep("patient LoRA adapters (patients)", adapters_n > 0, f"leap lora train --dataset {d} --split {sp}")
        conc_dep = _dep("concepts", _oe(os.path.join(base, "policy", "concepts.jsonl")), f"leap concepts {sel}")

        def pol_dep(arm, extra=""):
            return _dep(f"policies ({arm})", _oe(os.path.join(base, "policy", f"policies_{arm}.jsonl")),
                        f"leap policies {sel} --arm {arm}{extra}")
        folds = os.path.join(runs_root, f"folds_{d}_{sp}.json")
        sys_deps = {"original": [], "query2doc": [q2d_dep],
                    "trace_cap": [teacher_dep, lora_dep, conc_dep, pol_dep("patient_lora")],
                    "concept_only": [teacher_dep, conc_dep],
                    "base_policy": [teacher_dep, conc_dep, pol_dep("base_policy")],
                    "shared_lora": [teacher_dep, _dep("shared LoRA folds", os.path.exists(folds),
                                                      f"leap lora folds --dataset {d} --split {sp} --out {folds}"),
                                    *[_dep(f"shared LoRA adapter fold {k}",
                                           os.path.exists(os.path.join(S.path("adapters"), d, "shared", f"shared_fold{k}",
                                                                       "tracecap_adapter.json")),
                                           f"leap lora train-shared --dataset {d} --split {sp} --folds {folds} --fold {k}")
                                      for k in range(int(S.m("lora.shared.folds")))],
                                    conc_dep, pol_dep("shared_lora", f" --folds {folds}")]}
        if "table1" in tables:
            for c in table1_conditions(d):
                out = score_path(S, run, d, c["file"])
                if c["retriever"] == "native":
                    deps = [data_dep] + bundle_dep + [emb_dep["dr_ehr"]] if c["system"] == "dr_ehr_large" else \
                        [data_dep] + bundle_dep + [bm25_dep, emb_dep["qwen3"]]
                    cmds = [f"leap published {sel} --system {c['system']} --score"]
                else:
                    deps = [data_dep] + bundle_dep + ([bm25_dep] if c["retriever"] in ("bm25", "hybrid") else [])
                    if c["retriever"] in T1_ENCODER:
                        deps.append(emb_dep[T1_ENCODER[c["retriever"]]])
                    deps += sys_deps[c["system"]]
                    cmds = [x["command"] for x in sys_deps[c["system"]] if not x["ok"] and x.get("command")]
                    cmds.append(f"leap retrieve {sel} --system {c['system']} --retriever {c['retriever']} "
                                f"--temporal both --score")
                rows.append({**c, "id": f"T1/{d}/{c['system']}/{c['retriever']}/{c['state']}", "split": sp,
                             "output": out, "present": _oe(out), "depends_on": deps, "commands": cmds,
                             "command": cmds[-1], "environment": _env_t1(c)})
        if "table2" in tables:
            for c in table2_conditions(d):
                out = qa_path(S, run, d, c["reader"], c["tag"])
                deps = [data_dep] + bundle_dep
                if c["cond"] == "retrieved":
                    rk = os.path.join(base, "rankings", f"{c['system']}__hybrid__{c['state']}.jsonl")
                    deps.append(_dep(f"Hybrid ranking {c['system']} {c['state']}", _oe(rk),
                                     f"leap retrieve {sel} --system {c['system']} --retriever hybrid --temporal both --score"))
                read = (f"leap read {sel} --reader {c['reader']} --cond {c['cond']}"
                        + (f" --system {c['system']} --state {c['state']}" if c["cond"] == "retrieved" else ""))
                cmds = []
                if c["reader"] == "reader_32b":
                    bd = os.path.join(exch, f"read_{d}_reader_32b_{c['tag']}")
                    cmds += [read + " --export", f"leap offload run --batch-dir {bd} --tensor-parallel 2 --max-model-len 8192",
                             f"leap offload import --batch-dir {bd}", read + " --export"]
                else:
                    cmds.append(read)
                if d != "chat":
                    jb = os.path.join(exch, f"judge_{d}_{c['reader']}_{c['tag']}")
                    judge = f"leap judge {sel} --reader {c['reader']} --tag {c['tag']}"
                    cmds += [judge + " --export", f"leap offload run --batch-dir {jb} --tensor-parallel 2 --max-model-len 4096",
                             f"leap offload import --batch-dir {jb}", judge + " --export"]
                rows.append({**c, "id": f"T2/{d}/{c['reader']}/{c['tag']}", "split": sp, "output": out,
                             "present": _oe(out), "depends_on": deps, "commands": cmds, "command": cmds[0],
                             "environment": "infer (reader_7b: one 24 GB shard; reader_32b + judge: export -> 2 x 80 GB)"})
        if "table3" in tables and d == "forge":
            for c in table3_conditions():
                if c["system"] == "shared_lora" and S.m("tables.table3_include_shared_lora", "conditional") == "no":
                    continue
                out = score_path(S, run, "forge", c["file"])
                deps = [data_dep, bm25_dep, emb_dep["medcpt"]] + sys_deps[c["system"]]
                cmds = [x["command"] for x in sys_deps[c["system"]] if not x["ok"] and x.get("command")]
                cmds.append(f"leap retrieve {sel} --system {c['system']} --retriever hybrid "
                            f"--temporal {'both' if c['system'] in ('original', 'trace_cap') else 'off'} --score")
                rows.append({**c, "id": f"T3/forge/{c['system']}", "split": sp, "output": out, "present": _oe(out),
                             "reuses_table1": c["system"] in ("original", "trace_cap"), "depends_on": deps,
                             "commands": cmds, "command": cmds[-1], "environment": "core (CPU) for retrieval"})
    by_table = {}
    for r in rows:
        k = f"table{r['table']}"
        by_table.setdefault(k, {"n": 0, "n_present": 0})
        by_table[k]["n"] += 1
        by_table[k]["n_present"] += int(r["present"])
    return {"counts": counts(), "n_conditions": len(rows), "n_present": sum(r["present"] for r in rows),
            "n_missing": sum(not r["present"] for r in rows), "by_table": by_table, "conditions": rows}


def _env_t1(c: dict) -> str:
    if c["retriever"] == "native":
        return "embed442 (DR.EHR query encoding)" if c["system"] == "dr_ehr_large" else "train (Qwen3 queries + PyLate ColBERT)"
    if c["retriever"] == "nv_embed":
        return "embed442 (NV-Embed-v2 query encoding)"
    if c["retriever"] in ("medcpt", "hybrid"):
        return "infer or train (MedCPT query encoder; CPU possible)"
    return "core (CPU)"


def decide(S, run: str, dataset: str = "forge") -> dict:
    """Forge dev study rule. GO: both primary contrasts >= min_primary_gain (OFF Recall@5) with Holm-adjusted
    significance, Query2doc fallback rate <= max_q2d_fallback_rate and patient-LoRA policy fallback rate <=
    max_patient_lora_policy_fallback_rate. STOP: neither primary contrast is positive. REVIEW: anything else.
    MISSING: a required input is absent (never treated as a pass)."""
    D = S.m("evaluation.decision")
    fam = stats(S, run, {"primary": S.m("evaluation.families.primary")})["primary"]
    base = os.path.join(S.path("runs"), run, dataset)
    q2d_p = os.path.join(base, "q2d", "expansions.jsonl")
    pol_p = os.path.join(base, "policy", "policies_patient_lora.jsonl")
    q2d = read_merged(q2d_p) if output_exists(q2d_p) else None
    pols = read_merged(pol_p) if output_exists(pol_p) else None
    q2d_rate = (sum(bool(r.get("fallback")) for r in q2d) / len(q2d)) if q2d else None
    n_pol = n_bad = 0
    for r in pols or []:
        for p in (r.get("policies") or []):
            n_pol += 1
            n_bad += int(not p.get("valid"))
    lora_rate = (n_bad / n_pol) if n_pol else None
    crit, missing = {}, []
    for k, v in fam.items():
        if v.get("status") != "ok":
            missing.append(k)
            continue
        h = v.get("holm") or {}
        crit[k] = {"mean_diff": v["mean_diff"], "ci95": v["ci95"], "p_holm": h.get("p_holm") if isinstance(h, dict) else None,
                   "gain_ok": v["mean_diff"] >= float(D["min_primary_gain"]),
                   "significant": bool(isinstance(h, dict) and h.get("reject")) or not D.get("require_holm_significant", True)}
    if q2d_rate is None:
        missing.append("q2d/expansions.jsonl")
    if lora_rate is None:
        missing.append("policy/policies_patient_lora.jsonl")
    checks = {"q2d_fallback_rate": q2d_rate, "q2d_fallback_ok": q2d_rate is not None and q2d_rate <= float(D["max_q2d_fallback_rate"]),
              "patient_lora_policy_fallback_rate": lora_rate,
              "patient_lora_fallback_ok": lora_rate is not None and lora_rate <= float(D["max_patient_lora_policy_fallback_rate"])}
    if missing:
        verdict = "MISSING"
    elif all(c["gain_ok"] and c["significant"] for c in crit.values()) and checks["q2d_fallback_ok"] and checks["patient_lora_fallback_ok"]:
        verdict = "GO"
    elif all(c["mean_diff"] <= 0 for c in crit.values()):
        verdict = "STOP"
    else:
        verdict = "REVIEW"
    return {"verdict": verdict, "rule": D, "primary": crit, "missing": missing, **checks}
