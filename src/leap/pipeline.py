"""Stage orchestration (identical functions for local runs and Slurm array tasks).

Run layout: <runs>/<run>/<dataset>/
  q2d/expansions.jsonl                         Query2doc generations (+ class, fallback)
  policy/concepts.jsonl                        shared concept step (base model, no adapter), once per question
  policy/policies_<arm>.jsonl                  per question x concept policy (base_policy | shared_lora | patient_lora)
  cache/<system>__<retriever>/<qid>.npz        complete pre-boost per-channel component scores (+ .done.json)
  rankings/<system>__<retriever>__<state>.jsonl  full ranking per question and state (off | on)
  scores/<system>__<retriever>__<state>.jsonl    per-question retrieval metrics (+ exclusions)
  resolved_config.<stage>.json                 resolved manifest + profile + software versions + input hashes
  RUN_META.json                                split + science hash of the run (one run name = one split + one
                                               science configuration; a different one is refused)
Sharded runs (--shard I/N | auto) write <file>.shard<I>of<N>.jsonl next to each per-question file above; every
reader merges base + part files by qid (common.read_merged). Unsharded --pids/--qids re-runs merge into the base file.
Systems: original | query2doc | trace_cap (= patient-specific LoRA policies) | concept_only | base_policy |
         shared_lora; published natives: dr_ehr_large | hybrid_rag (published.py).
Retrievers: bm25 | medcpt | hybrid | nv_embed.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import temporal as T
from .adapters import adapter_dir, shared_adapter_dir, verify_adapter
from .common import (MissingInputError, StaleCacheError, TraceCapError, append_part, ensure_dir, is_done, log,
                     mark_done, merge_write_jsonl, read_json, read_jsonl, read_merged, sha256_file, sha256_obj,
                     sha256_text, utcnow, write_json)
from .data import UNIT_TYPE, PatientBundle
from .policy import RecordIndex, build_channels, concepts_from_output, policy_from_output
from .prompts import build_concept_messages_cap, build_policy_prompt_cap, q2d_prompt, render_chat
from .q2d import expansion_or_fallback
from .queries import compose
from .scoring import Channel, ScoreCache, rank_from_cache, ranking_record, score_direct, top_k_entrants

SYSTEMS = ("original", "query2doc", "trace_cap", "concept_only", "base_policy", "shared_lora")
SYSTEM_ARM = {"original": "original", "query2doc": "original", "trace_cap": "patient_lora",
              "concept_only": "concept_only", "base_policy": "base_policy", "shared_lora": "shared_lora"}
# Retriever -> (bm25 weight, dense weight, dense encoder). The Hybrid weights are read from the manifest
# (retrieval.hybrid.bm25_weight / dense_weight; validator-fixed at 0.5 / 0.5) by `retriever_spec`; the values below
# are only the documented defaults used when no settings object is available.
RETRIEVERS = {"bm25": (1.0, 0.0, None), "medcpt": (0.0, 1.0, "medcpt"), "hybrid": (0.5, 0.5, "medcpt"),
              "nv_embed": (0.0, 1.0, "nv_embed")}
# Temporal state -> multiplier; read from the manifest (temporal.factor_off / factor_on; validator-fixed 1.0 / 1.5)
# by `state_factor`. The dict is the documented default only.
STATES = {"off": 1.0, "on": 1.5}


def retriever_spec(S, retriever: str):
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever}")
    wb, wd, enc = RETRIEVERS[retriever]
    if retriever == "hybrid":
        wb, wd = float(S.m("retrieval.hybrid.bm25_weight")), float(S.m("retrieval.hybrid.dense_weight"))
    return wb, wd, enc


def state_factor(S, state: str) -> float:
    if state not in STATES:
        raise ValueError(f"unknown temporal state {state}")
    return float(S.m(f"temporal.factor_{state}"))


def check_run_meta(out: str, split: Optional[str], science_sha: str, dataset: str) -> dict:
    """One run name = one split + one science configuration. The first stage writing into <runs>/<run>/<dataset>/
    records both in RUN_META.json; any later stage resolving to a different split or science hash is refused, so
    outputs (rankings, scores, QA files, caches) of different splits/configurations can never be mixed or reused."""
    p = os.path.join(out, "RUN_META.json")
    want = {"dataset": dataset, "split": split, "science_sha256": science_sha}
    if os.path.exists(p):
        have = read_json(p)
        diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
        if diff:
            raise TraceCapError(f"run directory {out} was created with " + ", ".join(
                f"{k}={a!r}" for k, (a, b) in diff.items()) + " but this command resolves to " + ", ".join(
                f"{k}={b!r}" for k, (a, b) in diff.items()) + ". Use a new --run name (one run = one split + one "
                "science configuration).")
        return have
    write_json(p, {**want, "created_utc": utcnow()})
    return want


def run_dir(S, run: str, dataset: str) -> str:
    return ensure_dir(os.path.join(S.path("runs"), run, dataset))


def history_for(S, q: dict) -> List[str]:
    if q["dataset"] != "chat" or S.m("chat_history.rule") == "none":
        return []
    return [str(h) for h in (q.get("history") or [])]


def done_qids(path: str, key: str = "qid", sha_field: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Merged view (base + shard part files) of an append-only per-question output."""
    return {r[key]: (r.get(sha_field) if sha_field else None) for r in read_merged(path, key)}


def teacher_summary(S, dataset: str, pid: str) -> Optional[str]:
    p = os.path.join(S.path("teacher"), dataset, str(pid), "summary.json")
    if not os.path.exists(p):
        return None
    return str(read_json(p).get("summary_text") or "")


def record_texts(bundle: PatientBundle) -> List[str]:
    p = os.path.join(bundle.dir, "timeline.jsonl")
    if os.path.exists(p):
        return [str(r.get("text") or "") for r in read_jsonl(p)]
    return [c["text"] for c in bundle.chunks]


# ====================================================================== Query2doc
def stage_q2d(S, dataset: str, questions: Sequence[dict], gen, out: str, part: Optional[str] = None) -> dict:
    import json
    demos = json.load(open(S.resource_file(S.m("query2doc.demonstrations")), encoding="utf-8"))["demonstrations"]
    variant = S.m("query2doc.variant")
    dec = {"temperature": 0.0, "max_tokens": int(S.m("query2doc.max_new_tokens")), "stop": list(S.m("query2doc.stop")),
           "seed": 0}
    path = os.path.join(out, "q2d", "expansions.jsonl")
    have = done_qids(path, sha_field="prompt_sha256")
    todo, prompts = [], []
    for q in questions:
        qtext = compose(q["question"], history_for(S, q))["dense_text"] if "query2doc" in S.m("chat_history.used_for") else q["question"]
        p = q2d_prompt(qtext, demos, variant)
        if have.get(q["qid"]) == sha256_text(p):
            continue
        if q["qid"] in have:
            raise StaleCacheError(f"Query2doc output for {q['qid']} was made with a different prompt; use a new run name")
        todo.append((q, qtext)); prompts.append(p)
    n_fb = 0
    if todo:
        res = gen.generate(prompts, dec)
        for (q, qtext), p, r in zip(todo, prompts, res):
            e = expansion_or_fallback(r["text"], qtext, demos, S.m("query2doc.unusable_if"),
                                      S.m("query2doc.repetition_max_repeated_4gram_frac"))
            n_fb += e["fallback"]
            append_part(path, {"qid": q["qid"], "pid": q["pid"], "variant": variant, "prompt_sha256": sha256_text(p),
                                "raw_text": r["text"], "n_output_tokens": r.get("n_output_tokens"),
                                "hit_max_tokens": r.get("n_output_tokens") == dec["max_tokens"],
                                "cached": r.get("cached"), **e}, part)
    rows = [r for r in read_merged(path) if r["qid"] in {q["qid"] for q in questions}]
    return {"n": len(rows), "n_new": len(todo), "n_fallback": sum(r["fallback"] for r in rows),
            "fallback_rate": (sum(r["fallback"] for r in rows) / len(rows)) if rows else None}


# ====================================================================== concepts + policies
def stage_concepts(S, dataset: str, questions: Sequence[dict], gen, out: str, part: Optional[str] = None) -> dict:
    path = os.path.join(out, "policy", "concepts.jsonl")
    have = done_qids(path, sha_field="prompt_sha256")
    dec = {"temperature": 0.0, "max_tokens": int(S.m("policy.concept_max_new_tokens")), "stop": ["<|im_end|>", "<|endoftext|>"], "seed": 0}
    todo, prompts, missing = [], [], 0
    for q in questions:
        summ = teacher_summary(S, dataset, q["pid"])
        if summ is None:
            if q["qid"] not in have:
                append_part(path, {"qid": q["qid"], "pid": q["pid"], "prompt_sha256": None, "kept": [],
                                   "status": "no_teacher_summary"}, part)
            missing += 1
            continue
        qtext = compose(q["question"], history_for(S, q))["dense_text"] if "concepts" in S.m("chat_history.used_for") else q["question"]
        p = render_chat(build_concept_messages_cap(qtext, summ))
        if have.get(q["qid"]) == sha256_text(p):
            continue
        todo.append(q); prompts.append(p)
    if todo:
        for q, p, r in zip(todo, prompts, gen.generate(prompts, dec)):
            c = concepts_from_output(r["text"], int(S.m("retrieval.max_entities")))
            append_part(path, {"qid": q["qid"], "pid": q["pid"], "prompt_sha256": sha256_text(p), "raw_text": r["text"],
                               "status": "ok", **c}, part)
    return {"n_new": len(todo), "n_without_teacher_summary": missing}


def resolve_policy_adapter(S, dataset: str, arm: str, pid: str, split: str, bundle: PatientBundle, shared_name=None):
    """-> (AdapterRef or None, status). patient_lora: the patient's verified adapter; shared_lora: the named shared
    adapter whose training patients exclude `pid`; base_policy: None."""
    from .generation import AdapterRef
    if arm == "base_policy":
        return None, "base"
    root = S.path("adapters")
    if arm == "patient_lora":
        d = adapter_dir(root, dataset, split, pid)
        tdir = os.path.join(S.path("teacher"), dataset, str(pid))
        from .lora import teacher_sha
        m = verify_adapter(d, scope="patient", dataset=dataset, pid=pid, split=split, snapshot_sha256=bundle.snapshot_sha,
                           teacher_sha256=teacher_sha(tdir), base_revision=S.model("policy_base").get("revision"))
        return AdapterRef(f"patient-{pid}", d, m["adapter_sha256"], 1 + (abs(hash(pid)) % 100000)), "patient"
    if arm == "shared_lora":
        if not shared_name:
            raise TraceCapError("shared_lora needs the fold assignment: pass --folds FOLDS.json (from `leap lora "
                                "folds`) and, if the adapters were trained with another --name-prefix, --shared-prefix PREFIX")
        d = shared_adapter_dir(root, dataset, shared_name)
        m = verify_adapter(d, scope="shared", dataset=dataset, base_revision=S.model("policy_base").get("revision"))
        if str(pid) in set(map(str, m.get("train_pids", []) + m.get("val_pids", []))):
            raise TraceCapError(f"shared adapter {shared_name} was trained/validated on patient {pid}; use the other fold")
        return AdapterRef(f"shared-{shared_name}", d, m["adapter_sha256"], 900001), "shared"
    raise ValueError(arm)


def default_split(dataset: str, split: Optional[str]) -> str:
    """Adapter / teacher split: explicit --split, else Forge 'dev' and Chat/DS 'all' (no frozen split; manifest
    splits.chat / splits.ds are open settings and every Chat/DS question carries split 'all')."""
    return split or ("dev" if dataset == "forge" else "all")


def stage_policies(S, dataset: str, arm: str, questions: Sequence[dict], gen, out: str, datasets_root: str,
                   shared_for_pid: Optional[Callable[[str], str]] = None, part: Optional[str] = None) -> dict:
    concepts = {r["qid"]: r for r in read_merged(os.path.join(out, "policy", "concepts.jsonl"))}
    path = os.path.join(out, "policy", f"policies_{arm}.jsonl")
    have = done_qids(path, sha_field="inputs_sha256")
    dec = {"temperature": 0.0, "max_tokens": int(S.m("policy.policy_max_new_tokens")), "stop": ["<|im_end|>", "<|endoftext|>"], "seed": 0}
    by_pid: Dict[str, List[dict]] = {}
    for q in questions:
        by_pid.setdefault(str(q["pid"]), []).append(q)
    stats = {"n_questions": 0, "n_adapter_missing": 0, "n_new_calls": 0}
    for pid, qs in by_pid.items():
        b = PatientBundle(datasets_root, dataset, pid)
        summ = teacher_summary(S, dataset, pid)
        try:
            ad, status = resolve_policy_adapter(S, dataset, arm, pid, default_split(dataset, qs[0].get("split")), b,
                                                shared_for_pid(pid) if shared_for_pid else None)
        except MissingInputError as e:
            for q in qs:
                if q["qid"] not in have:
                    append_part(path, {"qid": q["qid"], "pid": pid, "arm": arm, "status": "adapter_missing",
                                       "detail": str(e), "policies": None, "inputs_sha256": None}, part)
            stats["n_adapter_missing"] += len(qs)
            continue
        rec = RecordIndex(record_texts(b))
        for q in qs:
            c = concepts.get(q["qid"])
            if c is None:
                raise MissingInputError(f"concepts missing for {q['qid']} (run the concepts stage first)")
            names = [x["name"] for x in c.get("kept", [])]
            inp = sha256_obj({"concepts": names, "adapter": ad.sha256 if ad else None, "summary": sha256_text(summ or "")})
            if have.get(q["qid"]) == inp:
                continue
            pols = []
            if names and summ is not None:
                prompts = [build_policy_prompt_cap(summ, n) for n in names]
                res = gen.generate(prompts, dec, adapter=ad)
                stats["n_new_calls"] += sum(not r.get("cached") for r in res)
                for n, p, r in zip(names, prompts, res):
                    if ad is not None and r.get("adapter_sha256") != ad.sha256:
                        raise TraceCapError(f"generation used adapter {r.get('adapter_sha256')} != {ad.sha256}")
                    pols.append({"concept": n, "prompt_sha256": sha256_text(p), "raw_text": r["text"],
                                 **policy_from_output(r["text"], rec)})
            append_part(path, {"qid": q["qid"], "pid": pid, "arm": arm, "status": "ok", "adapter": status,
                               "adapter_name": ad.name if ad else None, "adapter_sha256": ad.sha256 if ad else None,
                               "policies": pols, "inputs_sha256": inp}, part)
            stats["n_questions"] += 1
    return stats


# ====================================================================== retrieval
def question_channels(S, dataset: str, system: str, q: dict, artifacts: dict) -> (List[Channel], dict):
    hist = history_for(S, q)
    exp, q2d_log = "", None
    if system == "query2doc":
        e = artifacts["q2d"].get(q["qid"])
        if e is None:
            raise MissingInputError(f"Query2doc expansion missing for {q['qid']}")
        exp = e["expansion"]
        q2d_log = {"q2d_fallback": e["fallback"], "q2d_class": e["class"]}
    fb = S.m("retrieval.query_field_budget")
    tok = artifacts.get("tokenizer") if fb else None
    comp = compose(q["question"], hist, exp, sparse_repeat=int(S.m("query2doc.sparse_repeat")),
                   dense_join=S.m("retrieval.dense_join"), field_budget=fb, tok=tok)
    arm = SYSTEM_ARM[system]
    concepts, pols = [], None
    if arm != "original":
        c = artifacts["concepts"].get(q["qid"])
        if c is None:
            raise MissingInputError(f"concepts missing for {q['qid']}")
        concepts = c.get("kept", [])
        if arm in ("base_policy", "shared_lora", "patient_lora"):
            p = artifacts["policies"][arm].get(q["qid"])
            if p is None or p.get("status") != "ok":
                raise MissingInputError(f"{arm} policies unavailable for {q['qid']} ({(p or {}).get('status')})")
            pols = p["policies"]
    chs, log_ = build_channels(arm, comp["bm25_text"], comp["dense_text"], concepts, pols,
                               float(S.m("retrieval.w_question")), float(S.m("retrieval.w_entity_total")),
                               int(S.m("retrieval.max_entities")))
    if q2d_log:
        log_.update(q2d_log)
    return chs, log_


def load_artifacts(out: str, system: str) -> dict:
    a = {"q2d": {}, "concepts": {}, "policies": {}}
    if system == "query2doc":
        a["q2d"] = {r["qid"]: r for r in read_merged(os.path.join(out, "q2d", "expansions.jsonl"))}
    arm = SYSTEM_ARM[system]
    if arm != "original":
        a["concepts"] = {r["qid"]: r for r in read_merged(os.path.join(out, "policy", "concepts.jsonl"))}
    if arm in ("base_policy", "shared_lora", "patient_lora"):
        a["policies"][arm] = {r["qid"]: r for r in read_merged(os.path.join(out, "policy", f"policies_{arm}.jsonl"))}
    return a


def stage_retrieve(S, dataset: str, system: str, retriever: str, questions: Sequence[dict], encoder, out: str,
                   datasets_root: str, states: Sequence[str] = ("off", "on"), verify_direct: bool = False,
                   force: bool = False, part: Optional[str] = None, accept_cross_env: Optional[str] = None) -> dict:
    """Score every question once (cache), then rank each requested state from the cache (ON = CPU replay).
    Dense retrieval: the document embeddings' execution environment must equal the query encoder's, or be covered by
    an equivalence record (--accept-cross-env; execfp.check_embedding_env)."""
    if system not in SYSTEMS or retriever not in RETRIEVERS:
        raise ValueError(f"unknown system/retriever {system}/{retriever}")
    wb, wd, enc_name = retriever_spec(S, retriever)
    factors = {s: state_factor(S, s) for s in states}
    tag = f"{system}__{retriever}"
    cdir = ensure_dir(os.path.join(out, "cache", tag))
    arts = load_artifacts(out, system)
    if S.m("retrieval.query_field_budget"):
        arts["tokenizer"] = encoder.tokenizer
    norm = S.m("retrieval.single_component_normalization")
    rrf_k, fmt = int(S.m("retrieval.rrf_k")), S.m(f"datasets.{dataset}.date_format")
    rules = S.m("temporal.boundary_rules")
    science_keys = ["retrieval", "temporal", "models.query_encoder", "models.nv_embed", "chat_history",
                    "query2doc.sparse_repeat"]
    if retriever == "nv_embed":                   # NV-Embed-v2 query prefix + max_length (v0.4.0)
        science_keys.append("published_systems.nv_embed")
    science = sha256_obj({k: S.m(k) for k in science_keys})
    by_pid: Dict[str, List[dict]] = {}
    for q in questions:
        by_pid.setdefault(str(q["pid"]), []).append(q)
    rk_paths = {s: os.path.join(out, "rankings", f"{tag}__{s}.jsonl") for s in states}
    have = {s: done_qids(p, sha_field="cache_inputs_sha256") for s, p in rk_paths.items()}
    stats = {"n": 0, "n_cached_reused": 0, "n_scored": 0, "n_missing_inputs": 0, "direct_equal_replay": [],
             "seconds_scoring": 0.0}
    env_checks = {}
    for pid, qs in by_pid.items():
        b = PatientBundle(datasets_root, dataset, pid)
        if wd and b.synthetic != bool(getattr(encoder, "synthetic", False)):
            raise TraceCapError(f"bundle {pid} synthetic={b.synthetic} but encoder synthetic="
                                f"{getattr(encoder, 'synthetic', False)}: synthetic vectors never mix with real ones")
        if wd and enc_name and getattr(encoder, "exec", None):
            from .execfp import check_embedding_env
            env_checks[pid] = check_embedding_env(b.embedding_meta(enc_name), encoder.exec, enc_name, accept_cross_env)["status"]
        for q in qs:
            try:
                chs, slog = question_channels(S, dataset, system, q, arts)
            except MissingInputError as e:
                stats["n_missing_inputs"] += 1
                for s in states:
                    if q["qid"] not in have[s]:
                        append_part(rk_paths[s], {"qid": q["qid"], "pid": pid, "retriever": retriever, "system": system,
                                                  "state": s, "status": "MISSING_INPUT", "detail": str(e),
                                                  "cache_inputs_sha256": None}, part)
                continue
            mask, minfo = (T.question_mask(q["question"], b.chunk_ids, b.links, fmt, rules)
                           if S.m("temporal.mask_source") == "question_only" else (None, {}))
            elig = b.eligible(q.get("cutoff"))
            meta = {"snapshot_sha256": b.snapshot_sha, "science_sha256": science, "dataset": dataset,
                    "system": system, "encoder": enc_name}
            if enc_name:                              # passage-embedding identity (v0.4.0): a rebuilt index != reuse
                meta["passage_embeddings"] = b.embedding_identity(enc_name)
            if wb:                                    # BM25 index identity (v0.4.0)
                meta["bm25_index"] = b.bm25_identity()
            cpath = os.path.join(cdir, f"{q['qid']}.npz")
            # channel identity (texts) enters the input hash
            ident = sha256_obj({"channels": [c.public() for c in chs], "mask": None if mask is None else mask.astype(int).tolist(),
                                "eligible": elig.astype(int).tolist(), "meta": meta})
            cache = None
            if os.path.exists(cpath) and not force:
                try:
                    if is_done(cpath, ident):
                        cache = ScoreCache.load(cpath)
                        stats["n_cached_reused"] += 1
                except StaleCacheError:
                    raise
            t0 = time.time()
            comp_fns = {}
            if wb:
                comp_fns["bm25"] = lambda text, b=b: b.bm25_scores(text, S.m("retrieval.bm25.stopwords", "en"))
            if wd:
                comp_fns["dense"] = lambda text, b=b: b.dense_scores(encoder([text])[0], enc_name)
            if cache is None:
                bm = np.stack([comp_fns["bm25"](c.bm25_text) for c in chs]) if wb else None
                de = np.stack([comp_fns["dense"](c.dense_text) for c in chs]) if wd else None
                cache = ScoreCache(q["qid"], pid, retriever, b.chunk_ids, b.rows, [c.public() for c in chs],
                                   np.array([c.weight for c in chs], dtype=np.float64), bm, de, (wb, wd), norm, rrf_k,
                                   mask, elig, meta)
                cache.save(cpath)
                mark_done(cpath, ident, {"qid": q["qid"]})
                cache = ScoreCache.load(cpath)            # replay ALWAYS from the serialised cache
                stats["n_scored"] += 1
            stats["seconds_scoring"] += time.time() - t0
            res = {}
            for s in states:
                res[s] = rank_from_cache(cache, factors[s])
                if verify_direct:
                    d = score_direct(comp_fns, chs, (wb, wd), norm, b.rows, elig, mask, factors[s], rrf_k)
                    stats["direct_equal_replay"].append(bool(np.array_equal(d["order"], res[s]["order"]) and
                                                             np.allclose(d["fused"], res[s]["fused"], atol=1e-12, rtol=0)))
            masked_units = {b.units[j] for j in np.flatnonzero(mask)} if mask is not None else set()
            off_u = on_u = None
            for s in states:
                ids = [b.chunk_ids[j] for j in res[s]["order"]]
                units = list(dict.fromkeys(b.unit_of[c] for c in ids))
                if s == "off":
                    off_u = units
                else:
                    on_u = units
            extra_common = {"system": system, "dataset": dataset, "status": "ok", "search_log": slog,
                            "mask_info": {k: v for k, v in minfo.items() if k != "terms"},
                            "channels": cache.channels, "norm_params": cache.norm_params()}
            for s in states:
                if have[s].get(q["qid"]) == cache.inputs_sha() and not force:
                    continue
                ex = dict(extra_common)
                if s == "on" and off_u is not None:
                    ex["top5_vs_off"] = top_k_entrants(off_u, on_u, masked_units, 5)
                append_part(rk_paths[s], ranking_record(cache, res[s], s, factors[s], b.unit_of, ex), part)
            stats["n"] += 1
    if env_checks:
        stats["embedding_env"] = {s: sum(1 for v in env_checks.values() if v == s) for s in set(env_checks.values())}
    return stats


# ====================================================================== retrieval scoring
def stage_score(S, dataset: str, ranking_file: str, questions: Sequence[dict], out_path: str,
                part: Optional[str] = None) -> dict:
    """Score the selected questions from the merged ranking view; rows are MERGED by qid into the score file of
    this writer (base, or this shard's part file), so subset / sharded runs never drop other questions' scores."""
    from .metrics import score_question
    qmap = {q["qid"]: q for q in questions}
    rows, summary = [], {"n_scored": 0, "n_excluded": 0, "n_missing": 0, "exclusions": {}}
    latest = {}
    for r in read_merged(ranking_file):
        latest[r["qid"]] = r                     # merged view: newest record per qid wins (re-runs append)
    for qid, q in qmap.items():
        r = latest.get(qid)
        if r is None or r.get("status") != "ok":
            rows.append({"qid": qid, "pid": q["pid"], "status": "MISSING" if r is None else r.get("status")})
            summary["n_missing"] += 1
            continue
        unit_of = None
        m = score_question(dataset, q, r["chunk_ranking"], _unit_map(r), True)
        rows.append({"qid": qid, "pid": q["pid"], "status": "ok" if m["eligible"] else "excluded", **m})
        if m["eligible"]:
            summary["n_scored"] += 1
        else:
            summary["n_excluded"] += 1
            summary["exclusions"][m["reason"]] = summary["exclusions"].get(m["reason"], 0) + 1
    merge_write_jsonl(out_path, rows, part)
    return summary


def _unit_map(r: dict) -> Dict[str, str]:
    """Rebuild chunk -> unit from a ranking record (unit ranking is aligned with first occurrences)."""
    um = r.get("chunk_units")
    if um:
        return dict(zip(r["chunk_ranking"], um))
    raise TraceCapError("ranking record lacks chunk_units")
