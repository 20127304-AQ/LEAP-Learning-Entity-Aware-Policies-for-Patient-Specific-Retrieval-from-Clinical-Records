"""leap — single CLI for the LEAP Portable UIT Package (LEAP = Learning Entity-Aware Policies). Same functions for
local runs and Slurm jobs. `trace-cap` is installed as an alias of the same entry point (v0.5.0 rename).

System names: `leap` is accepted as an alias of the legacy system key `trace_cap` (retrieve / read --system, judge /
qa-score --tag, score --only). The key `trace_cap` is retained for artifact compatibility: it is part of ranking,
score, cache and QA file names, of the score-cache identity hash and of the manifest's evaluation families.

Global options: --manifest FILE (research manifest), --profile FILE (machine profile), --set key=value (override,
recorded in the resolved config). Patient selection: --split, --pids a,b, --qids, --limit, --shard I/N (default from
SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT when --shard auto). Every stage resumes: verified outputs are skipped.
No network access at runtime except `leap models download`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import LABEL, __version__, envcompat

LEGACY_SYSTEM = "trace_cap"          # legacy identifier retained for artifact compatibility (file names, cache hashes)
SYSTEM_ALIASES = {"leap": LEGACY_SYSTEM}


def _system(v: str) -> str:
    """argparse type: 'leap' -> 'trace_cap' (canonical key used in every file name and hash); others unchanged."""
    return SYSTEM_ALIASES.get(v, v)


def _tag(v: str) -> str:
    """judge / qa-score --tag and score --only prefixes: 'leap__hybrid__off' -> 'trace_cap__hybrid__off'."""
    for new, old in SYSTEM_ALIASES.items():
        if v == new or v.startswith(new + "__"):
            return old + v[len(new):]
    return v


def _prog() -> str:
    """Program name as invoked: `leap` (default) or the legacy alias `trace-cap`."""
    b = os.path.basename(sys.argv[0] or "")
    return "trace-cap" if b == "trace-cap" else "leap"


# ====================================================================== helpers
def _settings(a, require_paths: bool = True):
    from . import config
    ov = {}
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        try:
            import yaml
            v = yaml.safe_load(v)
        except Exception:  # noqa: BLE001
            pass
        ov[k] = v
    S = config.load(a.manifest, a.profile, ov, require_paths=require_paths)
    S.apply_environment(offline=None if a.cmd != "models" else False)
    return S


def _out(obj) -> None:
    print(json.dumps(obj, indent=1, default=str, ensure_ascii=False))


def _csv(s: Optional[str]) -> Optional[List[str]]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def _shard(items: List, spec: Optional[str]) -> List:
    if not spec:
        return items
    if spec == "auto":
        i, n = os.environ.get("SLURM_ARRAY_TASK_ID"), envcompat.getenv("NUM_SHARDS") or os.environ.get("SLURM_ARRAY_TASK_COUNT")
        if i is None or n is None:
            return items
        i, n = int(i) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0")), int(n)
    else:
        i, n = (int(x) for x in spec.split("/"))
    return [x for k, x in enumerate(items) if k % n == i]


def _requested_pids(a) -> Optional[List[str]]:
    """--pids a,b and/or --pids-file FILE (one ID per line; '#' comments and blank lines ignored)."""
    ids = list(_csv(getattr(a, "pids", None)) or [])
    pf = getattr(a, "pids_file", None)
    if pf:
        with open(pf, encoding="utf-8") as f:
            ids += [ln.split("#", 1)[0].strip() for ln in f if ln.split("#", 1)[0].strip()]
    return list(dict.fromkeys(ids)) or None


def _select_pids(S, a, candidates: List[str], dataset: str) -> List[str]:
    """Shared patient selection: explicit IDs (validated against the candidate pool), prompt-selection exclusion,
    seeded random sample, then patient-level sharding. Unknown IDs are an error (never silently dropped)."""
    from .common import TraceCapError
    cand = sorted(dict.fromkeys(str(c) for c in candidates))
    req = _requested_pids(a)
    if req:
        unknown = [p for p in req if p not in set(cand)]
        if unknown:
            raise TraceCapError(f"{len(unknown)} requested patient IDs are not in dataset '{dataset}'"
                                f"{' split ' + str(a.split) if getattr(a, 'split', None) else ''}: {unknown[:10]}")
        cand = [p for p in cand if p in set(req)]
    if getattr(a, "exclude_prompt_selection", False):
        from .importers import prompt_selection
        ps = set(prompt_selection(S)["pids"]) if dataset == "forge" else set()
        cand = [p for p in cand if p not in ps]
    n = getattr(a, "sample_patients", None)
    if n:
        import random
        rng = random.Random(int(getattr(a, "seed", 42)))
        cand = sorted(rng.sample(cand, min(int(n), len(cand))))
    return _shard(cand, getattr(a, "shard", None))


def _questions(S, a, dataset: Optional[str] = None):
    from .data import load_questions
    ds = dataset or a.dataset
    qs = load_questions(S.path("datasets"), ds, getattr(a, "split", None), None, _csv(getattr(a, "qids", None)), None)
    keep = set(_select_pids(S, a, [q["pid"] for q in qs], ds))
    qs = [q for q in qs if q["pid"] in keep]
    lim = getattr(a, "limit", None)
    return qs[:lim] if lim else qs


def _synthetic(a) -> bool:
    return bool(getattr(a, "synthetic", False))


def _gen(S, a, model_key: str, enable_lora: bool = False, max_model_len: int = 4096, stage: Optional[str] = None,
         lock_dir: Optional[str] = None):
    """Generator for one generative stage. With `stage` + `lock_dir` an ExecGuard locks the output-affecting execution
    settings of this run + stage (EXEC_LOCK.json; resume / cache reuse under other settings is refused)."""
    from .execfp import ExecGuard
    from .generation import CacheOnlyGenerator, SyntheticGenerator, VLLMGenerator
    if getattr(a, "export", False):          # export first: with --synthetic this exercises the export path on fixtures
        g = CacheOnlyGenerator(S, model_key)
    elif _synthetic(a):
        return SyntheticGenerator()
    else:
        g = VLLMGenerator(S, model_key, enable_lora=enable_lora, max_model_len=max_model_len)
    if stage and lock_dir:
        g.guard = ExecGuard(lock_dir, stage, accept_change=bool(getattr(a, "accept_exec_change", False)))
    return g


ALL_SPLITS = "dev+test"


def _split_key(dataset: str, split: Optional[str]) -> str:
    """Split recorded in RUN_META.json: explicit --split, else 'all' for Chat/DS (every question has split 'all') and
    'dev+test' for Forge (no --split = every Forge question)."""
    return split or ("all" if dataset in ("chat", "ds") else ALL_SPLITS)


def _rundir(S, a, dataset=None, inherit_split: bool = False):
    """<runs>/<run>/<dataset>/ + the one-split/one-configuration lock (pipeline.check_run_meta). With inherit_split
    (score), a missing --split is taken from the run's RUN_META.json."""
    from .pipeline import check_run_meta, run_dir
    ds = dataset or a.dataset
    out = run_dir(S, a.run, ds)
    if inherit_split and not getattr(a, "split", None):
        from .common import read_json
        p = os.path.join(out, "RUN_META.json")
        if os.path.exists(p):
            rec = read_json(p).get("split")
            a.split = None if rec == ALL_SPLITS else rec
    check_run_meta(out, _split_key(ds, getattr(a, "split", None)), S.science_sha(), ds)
    return out


def _part(a) -> Optional[str]:
    """Output part of this process: shard<I>of<N> under --shard (patient-level shard), else None (base files)."""
    from .common import shard_part
    return shard_part(getattr(a, "shard", None))


# ====================================================================== commands
def cmd_doctor(a):
    from .doctor import gpu_test, report
    S = _settings(a, require_paths=False)
    if a.gpu_test:
        S.apply_environment()
        r = gpu_test(S, a.env, models=not a.no_models, write_reference=a.write_reference, reference=a.reference)
        _out(r)
        if not r["ok"]:
            sys.exit(1)
        return
    syn = None
    if a.synthetic_test:
        syn = _synthetic_smoke(S, a, quiet=True)
    _out(report(S, syn))


def cmd_config(a):
    from . import config
    S = _settings(a, require_paths=a.action == "validate-strict")
    if a.action == "show":
        _out({"manifest": S.manifest, "profile": S.profile, "warnings": S.warnings})
    else:
        _out({"valid": True, "status": S.m("status"), "open_settings": S.m("open_settings"), "warnings": S.warnings,
              "manifest_sha256": S.manifest_sha, "science_sha256": S.science_sha()})


def cmd_models(a):
    S = _settings(a, require_paths=True)
    from .config import disk_free_gib
    keys = _csv(a.only) or list(S.m("models").keys())
    free = disk_free_gib(S.path("hf_home"))
    need = float(S.p("quota.min_free_gib_before_download", 23.3))
    plan = [{"key": k, **S.model(k)} for k in keys]
    if a.dry_run:
        _out({"hf_home": S.path("hf_home"), "free_gib": free, "models": plan}); return
    if free is not None and free < need:
        raise SystemExit(f"only {free:.1f} GiB free under hf_home (< {need} GiB); free space or use --only")
    from huggingface_hub import snapshot_download
    res = []
    for m in plan:
        p = snapshot_download(m["id"], revision=m.get("revision"), cache_dir=os.path.join(S.path("hf_home"), "hub"),
                              allow_patterns=None)
        rev = os.path.basename(os.path.realpath(p))
        res.append({"key": m["key"], "id": m["id"], "requested": m.get("revision"), "resolved": rev,
                    "pinned_now": m.get("revision") is None})
    _out(res)


def data_setup(S, a) -> dict:
    """`data setup`: verify-archive -> install-archive -> validate --strict -> check-ready (pure orchestration of the
    existing commands; stops with exit 2 at the first failing step). check-ready is reported (`ready`); it fails the
    command only with --strict (e.g. forge_core alone is not LEAP-ready until the teacher archive is installed)."""
    from . import archives as AR, importers as I
    from .common import TraceCapError
    if not a.archive:
        raise TraceCapError("data setup requires --archive PATH")
    steps = {}
    steps["verify-archive"] = AR.verify_archive(a.archive)
    steps["install-archive"] = AR.install_archive(a.archive, S.path("data_root"), _csv(a.pids), force=a.force)
    pids = _csv(a.pids)
    ds_root = S.path("datasets")
    if a.dataset == "chat" and not os.path.isdir(os.path.join(ds_root, "chat", "bundle_sections")):
        steps["note"] = ("Chat retrieval bundles (bundle_sections) are built next with `leap index chat-sections`; "
                         "validate/check-ready then cover them")
    v = I.validate(ds_root, a.dataset, not a.no_hashes, pids, S)
    steps["validate"] = v
    if a.dataset == "chat" and not os.path.isdir(os.path.join(ds_root, "chat", "bundle_sections")):
        rest = [x for x in v.get("problems", []) if not str(x).startswith("section-bounded bundles")]
        if not rest and v.get("n_checksum_mismatch", 0) == 0:
            v["ok"] = True                 # deferred: built next by `index chat-sections`, then `data validate --strict`
            steps["deferred"] = ["section-bounded bundles (run `leap index chat-sections`, then "
                                 "`leap data validate --dataset chat --strict`)"]
    if not v.get("ok", True):
        raise TraceCapError(f"data setup: validate --strict failed for {a.dataset}: "
                            + json.dumps({k: v[k] for k in v if k != "per_patient"}, default=str)[:800])
    r = I.check_ready(ds_root, a.dataset, pids, S.path("teacher"))
    steps["check-ready"] = r
    steps["ready"] = bool(r.get("ready", False))
    steps["ok"] = True                       # verify + install + validate --strict passed
    return steps


def cmd_data(a):
    from . import importers as I
    if a.action == "setup":
        S = _settings(a)
        r = data_setup(S, a)
        _out(r)
        if not r["ok"] or (a.strict and not r["ready"]):
            sys.exit(2)
        return
    if a.action in ("export-archives", "verify-archive", "install-archive"):
        from . import archives as AR
        if a.action == "export-archives":
            _out(AR.export_archives(a.source_root, a.out, _csv(a.only)))
        elif a.action == "verify-archive":
            _out(AR.verify_archive(a.archive))
        else:
            S = _settings(a)
            _out(AR.install_archive(a.archive, S.path("data_root"), _csv(a.pids), force=a.force))
        return
    S = _settings(a)
    ds_root = S.path("datasets")
    if a.action == "import":
        r = I.import_forge(a.legacy, ds_root, S) if a.dataset == "forge" else \
            {"chat": I.import_chat, "ds": I.import_ds}[a.dataset](a.legacy, ds_root)
    elif a.action == "validate":
        r = I.validate(ds_root, a.dataset, not a.no_hashes, _csv(a.pids), S)
    elif a.action == "manifest":
        r = I.manifest()
    elif a.action == "check-ready":
        r = I.check_ready(ds_root, a.dataset, _csv(a.pids), S.path("teacher"))
    else:
        raise SystemExit(a.action)
    _out(r)
    if a.action in ("validate", "check-ready") and not r.get("ok", r.get("ready", True)) and a.strict:
        sys.exit(2)


def cmd_index(a):
    S = _settings(a)
    from .data import list_patients
    ds_root = S.path("datasets")
    if a.action == "chat-sections":
        from .indexing import build_chat_sections
        pids = _select_pids(S, a, sorted(os.listdir(os.path.join(ds_root, "chat", "bundle"))), "chat")
        if _synthetic(a):
            from .encoders import SyntheticHashEncoder
            enc = SyntheticHashEncoder(max_length=512); tok = enc.tokenizer; art = enc
        else:
            from transformers import AutoTokenizer
            from .encoders import MedCPTArticleEncoder
            m = S.model("article_encoder")
            tok = AutoTokenizer.from_pretrained(m["id"], revision=m.get("revision"))
            if not a.no_embed:
                from .memory import preflight
                preflight(S, "embed:medcpt")
            art = None if a.no_embed else MedCPTArticleEncoder(m["id"], m.get("revision"))
        _out([build_chat_sections(ds_root, p, tok, art, force=a.force) for p in pids])
    elif a.action == "embed":
        from .indexing import embed_passages
        from . import encoders as E
        pids = _select_pids(S, a, list_patients(ds_root, a.dataset), a.dataset)
        if a.encoder == "qwen3":
            m = S.model("qwen3_embedding")
            enc = E.qwen3_embedder(S)
            ml = E.qwen3_settings(S)["max_length"]
        else:
            enc = E.query_encoder(S, a.encoder)
            m = S.model(a.encoder)
            ml = int(S.m("published_systems." + ("nv_embed" if a.encoder == "nv_embed" else "dr_ehr_large") + ".max_length"))
        fp = getattr(enc, "exec", None)
        _out([embed_passages(ds_root, a.dataset, p, a.encoder, enc, m.get("revision"), force=a.force, max_length=ml,
                             exec_fp=fp) for p in pids])
    elif a.action == "build":
        from .indexing import rebuild_index
        pids = _select_pids(S, a, list_patients(ds_root, a.dataset), a.dataset)
        enc = None
        if a.retriever == "medcpt":
            if _synthetic(a):
                from .encoders import SyntheticHashEncoder
                enc = SyntheticHashEncoder()             # the encoder `synthetic make` used for emb.npy
            else:
                from .encoders import MedCPTArticleEncoder
                from .memory import preflight
                preflight(S, "embed:medcpt")
                m = S.model("article_encoder")
                enc = MedCPTArticleEncoder(m["id"], m.get("revision"))
        res = [rebuild_index(ds_root, a.dataset, p, a.retriever, enc, force=a.force, label=a.label,
                             stopwords=S.m("retrieval.bm25.stopwords", "en")) for p in pids]
        _out({"n": len(res), "n_identical": sum(r["identical"] for r in res), "n_written": sum(r["written"] for r in res),
              "n_refused": sum(r["refused"] for r in res), "patients": res})
        if any(r["refused"] for r in res):
            sys.exit(2)


def cmd_q2d(a):
    from .pipeline import stage_q2d
    from .config import export_resolved
    S = _settings(a)
    qs, out = _questions(S, a), _rundir(S, a)
    export_resolved(S, out, "q2d")
    _out(stage_q2d(S, a.dataset, qs, _gen(S, a, "policy_base", stage="q2d", lock_dir=out), out, part=_part(a)))


def cmd_concepts(a):
    from .pipeline import stage_concepts
    from .config import export_resolved
    S = _settings(a)
    qs, out = _questions(S, a), _rundir(S, a)
    export_resolved(S, out, "concepts")
    _out(stage_concepts(S, a.dataset, qs, _gen(S, a, "policy_base", stage="concepts", lock_dir=out), out,
                        part=_part(a)))


def cmd_policies(a):
    from .pipeline import stage_policies
    from .config import export_resolved
    S = _settings(a)
    qs, out = _questions(S, a), _rundir(S, a)
    export_resolved(S, out, f"policies_{a.arm}")
    shared_for = None
    if a.arm == "shared_lora":
        from .common import TraceCapError, read_json
        if not a.folds:
            raise TraceCapError("--arm shared_lora requires --folds FOLDS.json (from `leap lora folds`); the "
                                "adapter name per fold is <--shared-prefix><fold> (default shared_fold)")
        folds = read_json(a.folds)
        m = {p: f"{a.shared_prefix}{f['fold']}" for f in folds["folds"] for p in f["apply_to"]}
        shared_for = lambda pid: m[str(pid)]
    gen = _gen(S, a, "policy_base", enable_lora=a.arm in ("patient_lora", "shared_lora"), stage=f"policies_{a.arm}",
               lock_dir=out)
    _out(stage_policies(S, a.dataset, a.arm, qs, gen, out, S.path("datasets"), shared_for, part=_part(a)))


def _query_encoder(S, a, retriever: str):
    from .pipeline import RETRIEVERS
    from . import encoders as E
    kind = RETRIEVERS[retriever][2]
    if kind is None:
        return None
    if _synthetic(a):
        return E.SyntheticHashEncoder(max_length=int(S.m("retrieval.query_encoder_max_tokens")))
    return E.query_encoder(S, kind)


def cmd_retrieve(a):
    from .pipeline import stage_retrieve
    from .config import export_resolved
    S = _settings(a)
    states = ("off", "on") if a.temporal == "both" else (a.temporal,)
    qs, out = _questions(S, a), _rundir(S, a)
    export_resolved(S, out, f"retrieve_{a.system}__{a.retriever}", extra={"temporal": a.temporal, "states": states})
    st = stage_retrieve(S, a.dataset, a.system, a.retriever, qs, _query_encoder(S, a, a.retriever), out,
                        S.path("datasets"), states=states, verify_direct=a.verify_direct, force=a.force, part=_part(a),
                        accept_cross_env=a.accept_cross_env)
    if a.verify_direct:
        st["direct_equal_replay"] = {"n": len(st["direct_equal_replay"]), "n_equal": sum(st["direct_equal_replay"])}
    if a.score:
        from .pipeline import stage_score
        st["scores"] = {s: stage_score(S, a.dataset, os.path.join(out, "rankings", f"{a.system}__{a.retriever}__{s}.jsonl"),
                                       qs, os.path.join(out, "scores", f"{a.system}__{a.retriever}__{s}.jsonl"),
                                       part=_part(a))
                        for s in states}
    _out(st)


def cmd_published(a):
    from .published import SyntheticColBERT, PyLateColBERT, stage_published
    from .config import export_resolved
    from . import encoders as E
    S = _settings(a)
    qs, out = _questions(S, a), _rundir(S, a)
    export_resolved(S, out, f"published_{a.system}")
    colbert = None
    if _synthetic(a):
        enc = E.SyntheticHashEncoder(max_length=512)
        colbert = SyntheticColBERT() if a.system == "hybrid_rag" else None
    elif a.system == "dr_ehr_large":
        enc = E.query_encoder(S, "dr_ehr")
    else:
        enc = E.qwen3_embedder(S, workload="hybrid_rag")     # Qwen3-Embedding-8B + ColBERT stay loaded together
        cb = S.model("colbert")
        colbert = PyLateColBERT(cb["id"], cb.get("revision"))
    st = stage_published(S, a.dataset, a.system, qs, out, S.path("datasets"), enc, colbert, force=a.force, part=_part(a),
                         accept_cross_env=a.accept_cross_env)
    if a.score:
        from .pipeline import stage_score
        f = f"{a.system}__native__native.jsonl"
        st["scores"] = stage_score(S, a.dataset, os.path.join(out, "rankings", f), qs, os.path.join(out, "scores", f),
                                   part=_part(a))
    _out(st)


def cmd_score(a):
    from .pipeline import stage_score
    S = _settings(a)
    out = _rundir(S, a, inherit_split=True)
    rd = os.path.join(out, "rankings")
    from .common import PART_RE
    files = sorted({PART_RE.sub(".jsonl", f) for f in os.listdir(rd) if f.endswith(".jsonl")}) if os.path.isdir(rd) else []
    if a.only:
        files = [f for f in files if any(f.startswith(_tag(x)) for x in _csv(a.only))]
    from .data import load_questions
    qs = load_questions(S.path("datasets"), a.dataset, a.split)
    _out({f: stage_score(S, a.dataset, os.path.join(rd, f), qs, os.path.join(out, "scores", f)) for f in files})


def _qbp(qs):
    d = {}
    for q in qs:
        d.setdefault(str(q["pid"]), []).append(q)
    return d


def cmd_lora(a):
    from . import lora as L
    from .pipeline import default_split
    S = _settings(a)
    from .data import load_questions
    a.split = default_split(a.dataset, a.split)        # Forge 'dev', Chat/DS 'all' (no frozen split)
    allq = load_questions(S.path("datasets"), a.dataset)
    if a.action == "train":
        pids = _select_pids(S, a, sorted({q["pid"] for q in allq if q.get("split") == a.split}), a.dataset)
        _out(L.train_patients(S, a.dataset, a.split, pids, _qbp(allq), S.path("datasets"),
                              stop_after_steps=a.stop_after_steps, force=a.force))
    elif a.action == "folds":
        pids = sorted({q["pid"] for q in allq if q.get("split") == a.split})
        f = L.shared_folds(pids, int(S.m("lora.shared.folds")), float(S.m("lora.shared.val_patient_frac")),
                           int(S.m("lora.shared.split_seed")))
        from .common import write_json
        write_json(a.out, {"dataset": a.dataset, "split": a.split, "folds": f})
        _out({"out": a.out, "folds": [{k: (len(v) if isinstance(v, list) else v) for k, v in x.items()} for x in f]})
    elif a.action == "train-shared":
        from .common import read_json
        fold = read_json(a.folds)["folds"][a.fold]
        _out(L.train_shared(S, a.dataset, f"{a.name_prefix}{a.fold}", fold, _qbp(allq), stop_after_steps=a.stop_after_steps))
    elif a.action == "verify":
        from .adapters import adapter_dir, verify_adapter
        from .data import PatientBundle
        b = PatientBundle(S.path("datasets"), a.dataset, a.pid)
        m = verify_adapter(adapter_dir(S.path("adapters"), a.dataset, a.split, a.adapter_pid or a.pid), scope="patient",
                           dataset=a.dataset, pid=a.pid, split=a.split, snapshot_sha256=b.snapshot_sha,
                           teacher_sha256=L.teacher_sha(os.path.join(S.path("teacher"), a.dataset, a.pid)),
                           base_revision=S.model("policy_base").get("revision"))
        _out({"ok": True, "pid": a.pid, "adapter_sha256": m["adapter_sha256"]})
    elif a.action == "storage":
        from .adapters import storage_estimate
        n = a.n or len({q["pid"] for q in allq})
        _out({dt: storage_estimate(n, b, float(S.p("quota.data_gib", 93.1))) for dt, b in
              (("float32", 119_734_272), ("bfloat16", 59_867_136))})


def cmd_teacher(a):
    from . import teacher as T
    S = _settings(a)
    from .data import load_questions
    if a.split is None and a.dataset in ("chat", "ds"):
        a.split = "all"                                  # Chat/DS: no frozen split; every question has split 'all'
    pids = _select_pids(S, a, sorted({q["pid"] for q in load_questions(S.path("datasets"), a.dataset, a.split)}), a.dataset) \
        if a.action != "import" else None
    if a.action == "generate":
        from .teacher_gen import generate
        out = a.out or os.path.join(S.path("exchange"), "teacher_generated", a.dataset)
        _out(generate(S, a.dataset, pids, out, export=a.export, tensor_parallel=a.tensor_parallel,
                      batch_patients=a.batch_patients, reuse_summaries=a.reuse_summaries, force=a.force,
                      do_import=getattr(a, "do_import", False), accept_exec_change=a.accept_exec_change))
        return
    if a.action == "context":
        from .teacher_gen import context_report
        arch = a.src or os.path.join(S.path("teacher"), a.dataset)
        r = context_report(S, a.dataset, pids, arch if os.path.isdir(arch) else None, max_model_len=a.max_model_len)
        if a.out:
            from .common import write_json
            write_json(a.out, r)
        if not a.full:
            r.pop("patients")
        _out(r)
        return
    if a.action == "status":
        _out(T.status(S, a.dataset, pids))
    elif a.action == "export":
        _out(T.export_inputs(S, a.dataset, pids, a.out, S.path("datasets")))
    elif a.action == "import":
        if not a.src:
            from .common import TraceCapError
            raise TraceCapError("teacher import requires --src DIR (one directory per patient)")
        _out(T.import_outputs(S, a.dataset, a.src, _csv(a.pids), S.path("datasets"), force=a.force))


def _tokenizer_for(S, a, model_key):
    if _synthetic(a):
        from .encoders import _WhitespaceTok
        return _WhitespaceTok()
    from transformers import AutoTokenizer
    m = S.model(model_key)
    return AutoTokenizer.from_pretrained(m["id"], revision=m.get("revision"))


def _check_read_args(a):
    from .common import TraceCapError
    if a.cond == "retrieved" and (not a.system or not a.state):
        raise TraceCapError("read --cond retrieved requires --system {original,query2doc,leap|trace_cap} and --state {off,on}")
    if a.cond != "retrieved" and (a.system or a.state):
        raise TraceCapError(f"read --cond {a.cond} takes no --system/--state")


def cmd_read(a):
    from .qa import stage_read, stage_qa_score, cond_tag
    _check_read_args(a)
    S = _settings(a)
    qs, out = _questions(S, a), _rundir(S, a)
    gen = _gen(S, a, a.reader, max_model_len=int(S.m("readers.max_model_len")), stage=f"read_{a.reader}", lock_dir=out)
    tok = gen.tokenizer() if hasattr(gen, "tokenizer") and callable(getattr(gen, "tokenizer")) and not _synthetic(a) else _tokenizer_for(S, a, a.reader)
    r = stage_read(S, a.dataset, a.reader, qs, a.cond, a.system, a.state, out, S.path("datasets"), gen, tok,
                   export_dir=S.path("exchange") if a.export else None, part=_part(a))
    if a.dataset == "chat":
        r["qa_score"] = stage_qa_score(S, a.dataset, a.reader, cond_tag(a.cond, a.system, a.state), qs, out, part=_part(a))
    _out(r)


def cmd_judge(a):
    from .qa import stage_judge, stage_qa_score
    S = _settings(a)
    qs, out = _questions(S, a), _rundir(S, a)
    if _synthetic(a):
        apply = lambda msgs: "[INST] " + msgs[0]["content"] + " [/INST]"
    else:
        tok = _tokenizer_for(S, a, "judge")
        apply = lambda msgs: tok.apply_chat_template(msgs, tokenize=False)
    gen = _gen(S, a, "judge", max_model_len=4096, stage="judge", lock_dir=out)
    r = stage_judge(S, a.dataset, a.reader, a.tag, qs, out, gen, apply, export_dir=S.path("exchange") if a.export else None,
                    part=_part(a))
    r["qa_score"] = stage_qa_score(S, a.dataset, a.reader, a.tag, qs, out, part=_part(a))
    _out(r)


def cmd_qa_score(a):
    from .qa import stage_qa_score
    S = _settings(a)
    _out(stage_qa_score(S, a.dataset, a.reader, a.tag, _questions(S, a), _rundir(S, a), part=_part(a)))


def cmd_offload(a):
    from .exchange import import_results, verify_and_load_results
    from .common import read_json, read_jsonl, write_jsonl, sha256_text
    S = _settings(a, require_paths=a.action != "run")
    if a.action == "import":
        _out(import_results(a.batch_dir, S.path("runs")))
    elif a.action == "verify":
        _out({"n_results_verified": len(verify_and_load_results(a.batch_dir))})
    elif a.action == "run":
        from .memory import vllm_spawn_environment
        vllm_spawn_environment()
        from vllm import LLM, SamplingParams
        exp = read_json(os.path.join(a.batch_dir, "EXPORT.json"))
        jobs = read_jsonl(os.path.join(a.batch_dir, "jobs.jsonl"))
        eng = {k: v for k, v in (exp.get("engine") or {}).items()
               if k in ("enable_prefix_caching", "max_num_seqs", "gpu_memory_utilization", "enable_flashinfer_autotune")}
        if "max_num_seqs" not in eng and S.p("resources.vllm_max_num_seqs"):
            eng["max_num_seqs"] = int(S.p("resources.vllm_max_num_seqs"))
        from .memory import vllm_kernel_kwargs
        for k, v in vllm_kernel_kwargs(S).items():
            eng.setdefault(k, v)
        llm = LLM(model=exp["model"], revision=exp["revision"], dtype="bfloat16", tensor_parallel_size=a.tensor_parallel,
                  max_model_len=a.max_model_len, seed=0, **eng)
        d = exp["decoding"]
        sps = [SamplingParams(temperature=d.get("temperature") or 0.0, top_p=d.get("top_p") or 1.0, max_tokens=d["max_tokens"],
                              stop=d.get("stop"), seed=j.get("seed") if j.get("seed") is not None else d.get("seed", 0),
                              repetition_penalty=d.get("repetition_penalty") or 1.0) for j in jobs]
        if exp.get("prompt_format") == "token_ids_no_special":       # teacher batches (frozen engine tokenization)
            tok = llm.get_tokenizer()
            prompts = [{"prompt_token_ids": tok.encode(j["prompt"], add_special_tokens=False)} for j in jobs]
        else:
            prompts = [j["prompt"] for j in jobs]
        from .execfp import fingerprint, lock_sha
        fp = fingerprint(S, "generation", model=exp["model"], revision=exp["revision"], dtype="bfloat16",
                         tensor_parallel=a.tensor_parallel, max_num_seqs=eng.get("max_num_seqs", "vllm-default"),
                         max_model_len=a.max_model_len, adapter_mode="none",
                         flashinfer_autotune=eng.get("enable_flashinfer_autotune", "vllm-default"))
        res = llm.generate(prompts, sps, use_tqdm=True)
        write_jsonl(os.path.join(a.batch_dir, "results.jsonl"),
                    [{"job_id": j["job_id"], "prompt_sha256": j["prompt_sha256"], "text": r.outputs[0].text,
                      "n_prompt_tokens": len(r.prompt_token_ids), "n_output_tokens": len(r.outputs[0].token_ids),
                      "finish_reason": r.outputs[0].finish_reason,
                      "model": exp["model"], "revision": exp["revision"], "exec": fp, "exec_sha256": lock_sha(fp)}
                     for j, r in zip(jobs, res)])
        _out({"n": len(jobs), "results": os.path.join(a.batch_dir, "results.jsonl")})


def cmd_tables(a):
    from .runs import write_tables
    S = _settings(a)
    _out(write_tables(S, a.run, _csv(a.tables) or ["table1", "table2", "table3"], a.out))


def cmd_stats(a):
    from .runs import stats
    from .common import write_json
    S = _settings(a)
    r = stats(S, a.run)
    p = os.path.join(S.path("runs"), a.run, "tables", "stats.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    write_json(p, r)
    _out({"out": p, **r})


def cmd_plan(a):
    from .runs import plan
    S = _settings(a)
    r = plan(S, a.run, _csv(a.datasets) or ["forge", "chat", "ds"], _csv(a.tables) or ["table1", "table2", "table3"],
             split=a.split)
    if not a.full:
        r["conditions"] = [{k: c[k] for k in ("id", "table", "dataset", "present", "command") if k in c}
                           for c in r["conditions"] if not c["present"]][: a.max_rows]
    elif a.format == "commands":
        for c in r["conditions"]:
            print(f"# {c['id']}  [{'present' if c['present'] else 'MISSING'}]  output: {c['output']}")
            for d in c["depends_on"]:
                print(f"#   dep {'ok     ' if d['ok'] else 'MISSING'} {d['name']}: {d['present']}")
            for x in c["commands"]:
                print(x)
        return
    _out(r)


def cmd_decide(a):
    from .runs import decide
    S = _settings(a)
    _out(decide(S, a.run, a.dataset))


def cmd_check(a):
    from . import checks
    S = _settings(a, require_paths=False)
    _out(checks.run(S, a))


def _synthetic_smoke(S, a, quiet=False):
    from . import checks
    return checks.synthetic_smoke(S, getattr(a, "root", None), quiet=quiet)


def cmd_synthetic(a):
    from . import synthetic
    S = _settings(a)
    if a.action == "make":
        _out(synthetic.build(a.root or S.p("paths.data_root")))
    elif a.action == "adapters":
        _out(synthetic.adapters(S))
    else:
        r = _synthetic_smoke(S, a)
        _out(r)
        if not r.get("passed"):
            sys.exit(1)


# ====================================================================== parser
DATASETS = ("forge", "chat", "ds")


def _pidargs(p, shard=False):
    p.add_argument("--pids", default=None, help="comma-separated patient IDs (unknown IDs are an error)")
    p.add_argument("--pids-file", default=None, help="file with one patient ID per line ('#' comments allowed)")
    p.add_argument("--exclude-prompt-selection", action="store_true",
                   help="drop the 30 Forge prompt-selection patients (development decision cohort)")
    p.add_argument("--sample-patients", type=int, default=None, help="seeded random subset of N patients")
    p.add_argument("--seed", type=int, default=42, help="seed for --sample-patients (default 42)")
    if shard:
        p.add_argument("--shard", default=None, help="I/N or 'auto' (Slurm array index) — patient-level sharding")


def _sel(p, run=True, split=True):
    p.add_argument("--dataset", required=True, choices=DATASETS)
    if run:
        p.add_argument("--run", required=True, help="run name: outputs go to <runs>/<run>/<dataset>/")
    if split:
        p.add_argument("--split", default=None, help="dev | test | all (Chat/DS: 'all' until a split is frozen)")
    _pidargs(p)
    p.add_argument("--qids", default=None, help="comma-separated question IDs")
    p.add_argument("--limit", type=int, default=None, help="first N questions (after sorting by patient, qid)")
    p.add_argument("--shard", default=None, help="I/N or 'auto' (Slurm array index) — patient-level sharding")
    p.add_argument("--synthetic", action="store_true", help="synthetic fixtures only (stub generator / hash encoder)")


def build_parser() -> argparse.ArgumentParser:
    prog = _prog()
    P = argparse.ArgumentParser(prog=prog, description=f"{LABEL} v{__version__} (LEAP = Learning Entity-Aware Policies; "
                                                       f"`trace-cap` is a legacy alias of `leap`)")
    P.add_argument("--version", action="version", version=f"{prog} {__version__}")
    P.add_argument("--accept-exec-change", action="store_true",
                   help="record (instead of refusing) a change of locked execution settings in a generative stage")
    P.add_argument("--accept-cross-env", default=None, metavar="FILE",
                   help="embedding equivalence record allowing document embeddings from another environment")
    P.add_argument("--manifest", default=None, help="research manifest YAML (default: configs/research_manifest.yaml)")
    P.add_argument("--profile", default=None, help="machine profile YAML (default: $LEAP_PROFILE (legacy $TRACECAP_PROFILE) or configs/machine_local.yaml)")
    P.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a manifest setting (recorded)")
    sp = P.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("doctor", help="sanitized environment diagnostics (GPU, CUDA, Python/uv, disk, paths)")
    p.add_argument("--synthetic-test", action="store_true", help="also run the synthetic end-to-end test")
    p.add_argument("--root", default=None, help="scratch root for the synthetic test (default: <tmp>/leap_synthetic)")
    p.add_argument("--gpu-test", action="store_true",
                   help="GPU compatibility test: arch list, kernels, tiny forward, model fingerprints on shipped "
                        "synthetic text vs reference, free memory vs profile (exit 1 on failure)")
    p.add_argument("--env", default="embed", choices=("embed", "train", "infer"),
                   help="--gpu-test: environment whose models are fingerprinted (run inside that uv environment)")
    p.add_argument("--no-models", action="store_true", help="--gpu-test: kernels only (no model loading)")
    p.add_argument("--reference", default=None, help="--gpu-test: reference JSON (default: shipped resource)")
    p.add_argument("--write-reference", default=None, help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_doctor)

    p = sp.add_parser("config", help="validate or show the resolved configuration")
    p.add_argument("action", choices=("validate", "validate-strict", "show"))
    p.set_defaults(fn=cmd_config)

    p = sp.add_parser("models", help="download pinned model revisions into HF_HOME (the ONLY networked command)")
    p.add_argument("action", choices=("download",))
    p.add_argument("--only", default=None, help="comma-separated model keys from the manifest")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_models)

    p = sp.add_parser("data", help="import legacy files into canonical questions.jsonl / validate bundles")
    p.add_argument("action", choices=("import", "validate", "manifest", "check-ready", "export-archives", "verify-archive",
                                      "install-archive", "setup"))
    p.add_argument("--dataset", choices=DATASETS, default="forge")
    p.add_argument("--legacy", default=None, help="directory with the authorized legacy export (DATASET_SETUP.md)")
    p.add_argument("--source-root", default=None, help="export-archives: source tree laid out like DATA_ROOT")
    p.add_argument("--out", default=None, help="export-archives: output directory for the archives")
    p.add_argument("--only", default=None, help="export-archives: comma-separated archive names")
    p.add_argument("--archive", default=None, help="verify-archive / install-archive / setup: path to <name>.tar.gz")
    p.add_argument("--force", action="store_true", help="install-archive: overwrite files with different content")
    p.add_argument("--pids", default=None)
    p.add_argument("--no-hashes", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 2 when validation finds problems")
    p.set_defaults(fn=cmd_data)

    p = sp.add_parser("index", help="section-bounded Chat bundles; BM25/MedCPT rebuild check; passage embeddings")
    p.add_argument("action", choices=("chat-sections", "embed", "build"))
    p.add_argument("--dataset", choices=DATASETS, default="chat")
    p.add_argument("--encoder", choices=("nv_embed", "dr_ehr", "qwen3"), default="nv_embed")
    p.add_argument("--retriever", choices=("bm25", "medcpt"), default="bm25",
                   help="build: rebuild this index from the existing chunks.jsonl (never re-chunks)")
    p.add_argument("--label", default=None, help="build --force: explicit label of the new index (recorded)")
    _pidargs(p)
    p.add_argument("--shard", default=None)
    p.add_argument("--no-embed", action="store_true", help="chat-sections: chunk + BM25 + links only")
    p.add_argument("--force", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(fn=cmd_index)

    for name, fn, hlp in (("q2d", cmd_q2d, "Query2doc pseudo-documents (Qwen2.5-3B, manifest variant, logged fallback)"),
                          ("concepts", cmd_concepts, "concept step (base model, once per question)")):
        p = sp.add_parser(name, help=hlp)
        _sel(p)
        p.set_defaults(fn=fn)

    p = sp.add_parser("policies", help="policy generation per arm (base_policy | patient_lora | shared_lora)")
    _sel(p)
    p.add_argument("--arm", required=True, choices=("base_policy", "patient_lora", "shared_lora"))
    p.add_argument("--folds", default=None, help="shared_lora: folds JSON from `lora folds`")
    p.add_argument("--shared-prefix", default="shared_fold")
    p.set_defaults(fn=cmd_policies)

    p = sp.add_parser("retrieve", help="score once (full cache) and rank OFF / ON (ON = CPU replay)")
    _sel(p)
    p.add_argument("--system", required=True, type=_system,
                   choices=("original", "query2doc", "trace_cap", "leap", "concept_only", "base_policy", "shared_lora"),
                   help="leap = alias of the legacy key trace_cap (patient-specific LoRA policies; files keep trace_cap__*)")
    p.add_argument("--retriever", required=True, choices=("bm25", "medcpt", "hybrid", "nv_embed"))
    p.add_argument("--temporal", default="both", choices=("off", "on", "both"))
    p.add_argument("--verify-direct", action="store_true", help="also score directly and check replay == direct")
    p.add_argument("--score", action="store_true", help="score the rankings right away")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_retrieve)

    p = sp.add_parser("published", help="native published systems: dr_ehr_large | hybrid_rag (no temporal multiplier)")
    _sel(p)
    p.add_argument("--system", required=True, choices=("dr_ehr_large", "hybrid_rag"))
    p.add_argument("--score", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_published)

    p = sp.add_parser("score", help="per-question retrieval metrics for every ranking file of a run/dataset")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--run", required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--only", default=None, help="comma-separated ranking-file prefixes")
    p.set_defaults(fn=cmd_score)

    p = sp.add_parser("lora", help="patient-specific / shared LoRA adapters")
    p.add_argument("action", choices=("train", "folds", "train-shared", "verify", "storage"))
    p.add_argument("--dataset", choices=DATASETS, default="forge")
    p.add_argument("--split", default=None, help="default: Forge 'dev', Chat/DS 'all' (no frozen split)")
    _pidargs(p)
    p.add_argument("--pid", default=None)
    p.add_argument("--adapter-pid", default=None, help="verify: load THIS patient's adapter for --pid (rejection test)")
    p.add_argument("--shard", default=None)
    p.add_argument("--folds", default=None)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--name-prefix", default="shared_fold")
    p.add_argument("--out", default="folds.json")
    p.add_argument("--n", type=int, default=None, help="storage: number of adapters")
    p.add_argument("--stop-after-steps", type=int, default=None, help="interrupt after N steps (resume test)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_lora)

    p = sp.add_parser("teacher", help="teacher outputs: generate | context (CPU) | status | export inputs | verified import")
    p.add_argument("action", choices=("generate", "context", "status", "export", "import"))
    p.add_argument("--dataset", choices=DATASETS, default="forge")
    p.add_argument("--split", default=None, help="dev | test | all (default: Forge every split; Chat/DS 'all')")
    _pidargs(p, shard=True)
    p.add_argument("--out", default=None, help="export: input directory; generate: output directory "
                                               "(default <exchange>/teacher_generated/<dataset>)")
    p.add_argument("--src", default=None, help="import: directory with one sub-directory per patient; context: archived "
                                               "teacher outputs (default <teacher>/<dataset>)")
    p.add_argument("--export", action="store_true", help="generate: export missing calls for `offload run` "
                                                         "(no model loaded) instead of local vLLM")
    p.add_argument("--tensor-parallel", type=int, default=None,
                   help="generate: vLLM tensor_parallel_size (default: profile resources.teacher_tensor_parallel; frozen 2)")
    p.add_argument("--max-model-len", type=int, default=None,
                   help="context: compare against this max_model_len (default: profile resources.teacher_max_model_len)")
    p.add_argument("--full", action="store_true", help="context: include every patient row in stdout")
    p.add_argument("--batch-patients", type=int, default=1,
                   help="generate: patients per batch (seeds follow the frozen formula per batch; default 1)")
    p.add_argument("--reuse-summaries", default=None, help="generate: DIR/<pid>/summary.json summaries to reuse")
    p.add_argument("--import", dest="do_import", action="store_true",
                   help="generate: import finished patients with the verified `teacher import` afterwards")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_teacher)

    p = sp.add_parser("read", help="reader answers for one Table 2 condition (local vLLM or --export)")
    _sel(p)
    p.add_argument("--reader", required=True, choices=("reader_7b", "reader_32b"))
    p.add_argument("--cond", required=True, choices=("none", "gold", "retrieved"))
    p.add_argument("--system", default=None, type=_system, choices=(None, "original", "query2doc", "trace_cap", "leap"),
                   help="leap = alias of trace_cap")
    p.add_argument("--state", default=None, choices=(None, "off", "on"))
    p.add_argument("--export", action="store_true", help="do not load the model: answer from cache, export misses")
    p.set_defaults(fn=cmd_read)

    p = sp.add_parser("judge", help="Prometheus-2-8x7B judgments (Forge/DS) for one condition (normally --export)")
    _sel(p)
    p.add_argument("--reader", required=True, choices=("reader_7b", "reader_32b"))
    p.add_argument("--tag", required=True, type=_tag, help="none | gold | <system>__hybrid__<state> (leap__… = trace_cap__…)")
    p.add_argument("--export", action="store_true")
    p.set_defaults(fn=cmd_judge)

    p = sp.add_parser("qa-score", help="merge answers + judgments into scored QA rows")
    _sel(p)
    p.add_argument("--reader", required=True, choices=("reader_7b", "reader_32b"))
    p.add_argument("--tag", required=True, type=_tag, help="none | gold | <system>__hybrid__<state> (leap__… = trace_cap__…)")
    p.set_defaults(fn=cmd_qa_score)

    p = sp.add_parser("offload", help="exported generation batches: run (big GPU) | verify | import (hash-checked)")
    p.add_argument("action", choices=("run", "verify", "import"))
    p.add_argument("--batch-dir", required=True)
    p.add_argument("--tensor-parallel", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.set_defaults(fn=cmd_offload)

    p = sp.add_parser("tables", help="Tables 1-3 (Markdown + CSV); MISSING where outputs are absent")
    p.add_argument("--run", required=True)
    p.add_argument("--tables", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_tables)

    p = sp.add_parser("stats", help="paired patient-level bootstrap + sign-flip test + Holm (manifest families)")
    p.add_argument("--run", required=True)
    p.set_defaults(fn=cmd_stats)

    p = sp.add_parser("plan", help="condition matrix with present/MISSING status and the command for each (dry run)")
    p.add_argument("--run", required=True)
    p.add_argument("--datasets", default=None)
    p.add_argument("--tables", default=None)
    p.add_argument("--split", default=None, help="split used in the commands (default: forge dev, chat/ds all)")
    p.add_argument("--full", action="store_true", help="every logical condition with commands, dependencies, status")
    p.add_argument("--format", default="json", choices=("json", "commands"),
                   help="--full only: json (default) or a copy-paste command listing")
    p.add_argument("--max-rows", type=int, default=40)
    p.set_defaults(fn=cmd_plan)

    p = sp.add_parser("decide", help="Forge dev study GO / REVIEW / STOP rule (manifest evaluation.decision)")
    p.add_argument("--run", required=True)
    p.add_argument("--dataset", choices=DATASETS, default="forge")
    p.set_defaults(fn=cmd_decide)

    p = sp.add_parser("check", help="named checks (see docs/CHECKS.md)")
    p.add_argument("name", choices=("metrics-example", "date-parsing", "replay", "inactive-mask", "stale-cache",
                                    "adapter-switching", "answer-extraction", "query-truncation", "q2d-compare",
                                    "table3-arm-matching", "teacher-overlap", "prompts", "vendored", "all-synthetic"))
    p.add_argument("--dataset", choices=DATASETS, default="forge")
    p.add_argument("--run", default="checks")
    p.add_argument("--pids", default=None)
    p.add_argument("--qids", default=None)
    p.add_argument("--file", default=None, help="answer-extraction: saved reader outputs (JSON/JSONL with 'text')")
    p.add_argument("--caps", default="64,128,192,256,512")
    p.add_argument("--root", default=None)
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(fn=cmd_check)

    p = sp.add_parser("synthetic", help="build synthetic fixtures / run the synthetic end-to-end test of all tables")
    p.add_argument("action", choices=("make", "smoke", "adapters"))
    p.add_argument("--root", default=None)
    p.set_defaults(fn=cmd_synthetic)
    return P


def main(argv: Optional[List[str]] = None) -> int:
    envcompat.warn_conflicts()          # LEAP_* wins over TRACECAP_* (warning when both are set and differ)
    a = build_parser().parse_args(argv)
    from .common import TraceCapError
    from .memory import ResourceError
    try:
        a.fn(a)
    except ResourceError as e:           # does not fit the active machine profile / visible GPU (checked pre-load)
        print(f"{_prog()}: resource error: {e}", file=sys.stderr)
        return 3
    except TraceCapError as e:
        print(f"{_prog()}: error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
