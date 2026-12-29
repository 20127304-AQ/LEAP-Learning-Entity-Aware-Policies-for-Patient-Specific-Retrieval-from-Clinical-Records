"""v0.4.0: output isolation (shards, subset re-runs), run lock / cache axes, CLI validation, published cutoff,
manifest-driven constants, index build, data setup, plan --full (synthetic data only)."""
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(root):
    return {**os.environ, "TRACECAP_PROJECT_ROOT": ROOT, "TRACECAP_DATA_ROOT": str(root),
            "PYTHONPATH": os.path.join(ROOT, "src"), "TRACECAP_PROFILE": os.path.join(ROOT, "configs", "machine_local.yaml"),
            "TRACECAP_MANIFEST": os.path.join(ROOT, "configs", "research_manifest.yaml")}


def _tc(root, *args):
    return subprocess.run([sys.executable, "-m", "leap.cli", *args], capture_output=True, text=True, env=_env(root))


def _popen(root, *args):
    return subprocess.Popen([sys.executable, "-m", "leap.cli", *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=_env(root))


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("v040")
    assert _tc(root, "synthetic", "make").returncode == 0
    assert _tc(root, "synthetic", "adapters").returncode == 0
    return root


def _rows(path):
    from leap.common import read_merged
    return {r["qid"]: r for r in read_merged(str(path))}


# ------------------------------------------------------------------ A2 output isolation
def test_two_concurrent_shards_then_merge_and_tables(syn):
    base = ["--run", "shards", "--dataset", "forge", "--split", "dev", "--synthetic"]
    for step in (["concepts"], ["policies", "--arm", "patient_lora"]):
        assert _tc(syn, *step, *base).returncode == 0
    procs = [_popen(syn, "retrieve", *base, "--system", "trace_cap", "--retriever", "hybrid", "--temporal", "both",
                    "--score", "--shard", f"{i}/2") for i in range(2)]
    outs = [p.communicate() for p in procs]
    assert all(p.returncode == 0 for p in procs), outs
    rk = syn / "runs" / "shards" / "forge" / "rankings"
    parts = sorted(os.listdir(rk))
    assert "trace_cap__hybrid__on.shard0of2.jsonl" in parts and "trace_cap__hybrid__on.shard1of2.jsonl" in parts
    assert "trace_cap__hybrid__on.jsonl" not in parts                     # no shared file written by shards
    from leap.data import load_questions
    qids = {q["qid"] for q in load_questions(str(syn / "datasets"), "forge", "dev")}
    for st in ("off", "on"):
        merged = _rows(rk / f"trace_cap__hybrid__{st}.jsonl")
        assert set(merged) == qids
        sc = _rows(syn / "runs" / "shards" / "forge" / "scores" / f"trace_cap__hybrid__{st}.jsonl")
        assert set(sc) == qids and all(r["status"] in ("ok", "excluded") for r in sc.values())
    # a later unsharded full score + tables read the merged view
    assert _tc(syn, "score", "--run", "shards", "--dataset", "forge").returncode == 0
    assert _tc(syn, "tables", "--run", "shards", "--tables", "table1").returncode == 0
    import csv
    rows = list(csv.DictReader(open(syn / "runs" / "shards" / "tables" / "table1.csv")))
    cell = [r for r in rows if r["dataset"] == "forge" and r["system"] == "trace_cap" and r["retriever"] == "hybrid"
            and r["state"] == "on" and r["metric"] == "recall@5"][0]
    assert cell["status"] == "ok" and int(cell["n"]) > 0


def test_subset_rerun_never_drops_other_questions(syn):
    base = ["--run", "subset", "--dataset", "forge", "--split", "dev", "--synthetic"]
    assert _tc(syn, "retrieve", *base, "--system", "original", "--retriever", "bm25", "--score").returncode == 0
    sp = syn / "runs" / "subset" / "forge" / "scores" / "original__bm25__off.jsonl"
    full = _rows(sp)
    one = sorted({r["pid"] for r in full.values()})[0]
    r = _tc(syn, "retrieve", *base, "--pids", one, "--system", "original", "--retriever", "bm25", "--score", "--force")
    assert r.returncode == 0, r.stderr
    after = _rows(sp)
    assert set(after) == set(full)                                       # v0.3.0 overwrote with the subset only
    assert {k: v.get("recall@5") for k, v in after.items()} == {k: v.get("recall@5") for k, v in full.items()}
    # QA files merge too (read on a subset after a full read)
    assert _tc(syn, "read", *base, "--reader", "reader_7b", "--cond", "none").returncode == 0
    ap = syn / "runs" / "subset" / "forge" / "qa" / "reader_7b" / "none.answers.jsonl"
    n_full = len(_rows(ap))
    assert _tc(syn, "read", *base, "--pids", one, "--reader", "reader_7b", "--cond", "none").returncode == 0
    assert len(_rows(ap)) == n_full


def test_read_merged_backward_compatible_and_last_wins(tmp_path):
    from leap.common import append_part, read_merged
    base = str(tmp_path / "x.jsonl")
    with open(base, "w") as f:                                            # v0.3.0 single file, no stamps
        f.write(json.dumps({"qid": "a", "v": 1}) + "\n" + json.dumps({"qid": "a", "v": 2}) + "\n")
    assert read_merged(base)[0]["v"] == 2                                 # last record wins inside a file
    append_part(base, {"qid": "a", "v": 3}, "shard1of2")                  # stamped part record is newer
    append_part(base, {"qid": "b", "v": 9}, "shard0of2")
    m = {r["qid"]: r["v"] for r in read_merged(base)}
    assert m == {"a": 3, "b": 9}
    append_part(base, {"qid": "a", "v": 4})                               # newer unsharded re-run wins again
    assert {r["qid"]: r["v"] for r in read_merged(base)}["a"] == 4


def test_shard_spec_validation():
    from leap.common import TraceCapError, shard_part
    assert shard_part("0/3") == "shard0of3" and shard_part(None) is None
    with pytest.raises(TraceCapError):
        shard_part("3/3")


# ------------------------------------------------------------------ A5 CLI validation
def test_read_retrieved_requires_system_and_state(syn):
    r = _tc(syn, "read", "--run", "v", "--dataset", "forge", "--reader", "reader_7b", "--cond", "retrieved",
            "--system", "original", "--synthetic")
    assert r.returncode == 2 and "--state" in r.stderr
    r = _tc(syn, "read", "--run", "v", "--dataset", "forge", "--reader", "reader_7b", "--cond", "none", "--state", "on",
            "--synthetic")
    assert r.returncode == 2


def test_shared_lora_message_names_real_flags(syn):
    r = _tc(syn, "policies", "--run", "v2", "--dataset", "forge", "--arm", "shared_lora", "--synthetic")
    assert r.returncode == 2 and "--folds" in r.stderr and "--shared-adapter" not in r.stderr
    from leap import pipeline
    import inspect
    assert "--shared-adapter" not in inspect.getsource(pipeline)


def test_split_defaults_lora_teacher():
    from leap.cli import build_parser
    from leap.pipeline import default_split
    assert default_split("forge", None) == "dev" and default_split("chat", None) == "all" and default_split("ds", None) == "all"
    assert default_split("chat", "test") == "test"
    a = build_parser().parse_args(["lora", "train", "--dataset", "chat"])
    assert a.split is None                                               # resolved in cmd_lora via default_split


# ------------------------------------------------------------------ A6 run lock + cache axes
def test_run_lock_split_and_science(syn):
    b = ["--dataset", "forge", "--system", "original", "--retriever", "bm25", "--synthetic"]
    assert _tc(syn, "retrieve", "--run", "lock", "--split", "dev", *b).returncode == 0
    r = _tc(syn, "retrieve", "--run", "lock", "--split", "test", *b)
    assert r.returncode == 2 and "split" in r.stderr
    r = _tc(syn, "--set", "retrieval.query_encoder_max_tokens=128", "retrieve", "--run", "lock", "--split", "dev", *b)
    assert r.returncode == 2 and "science_sha256" in r.stderr
    assert _tc(syn, "score", "--run", "lock", "--dataset", "forge").returncode == 0   # inherits split 'dev'


def test_cache_axes_never_silently_reused(settings, tmp_path):
    """dataset/system/retriever/state/reader live in separate paths; embedding / BM25 index / science changes are
    detected through the cache identity (StaleCacheError, never reuse)."""
    from leap import pipeline as P, synthetic
    from leap.common import StaleCacheError
    from leap.data import load_questions
    from leap.encoders import SyntheticHashEncoder
    S = copy.deepcopy(settings)
    for k in ("datasets", "teacher", "adapters", "runs", "exchange", "manifests"):
        S.profile["paths"][k] = str(tmp_path / k)
    synthetic.build(str(tmp_path))
    ds_root = S.path("datasets")
    qs = load_questions(ds_root, "forge")[:2]
    enc = SyntheticHashEncoder(max_length=64)
    out = P.run_dir(S, "axes", "forge")
    P.stage_retrieve(S, "forge", "original", "hybrid", qs, enc, out, ds_root)
    # same inputs -> reused
    st = P.stage_retrieve(S, "forge", "original", "hybrid", qs, enc, out, ds_root)
    assert st["n_cached_reused"] == len(qs) and st["n_scored"] == 0
    # passage embeddings changed -> stale
    pdir = os.path.join(ds_root, "forge", "bundle", qs[0]["pid"])
    e = np.load(os.path.join(pdir, "emb.npy")); np.save(os.path.join(pdir, "emb.npy"), (e * 0.5).astype(np.float16))
    with pytest.raises(StaleCacheError):
        P.stage_retrieve(S, "forge", "original", "hybrid", qs[:1], enc, out, ds_root)
    np.save(os.path.join(pdir, "emb.npy"), e)
    P.stage_retrieve(S, "forge", "original", "hybrid", qs[:1], enc, out, ds_root)          # restored -> fine
    # BM25 index changed -> stale
    pf = os.path.join(pdir, "bm25_index", "params.index.json")
    orig = open(pf).read()
    open(pf, "w").write(orig.replace("}", ', "x": 1}', 1))
    with pytest.raises(StaleCacheError):
        P.stage_retrieve(S, "forge", "original", "hybrid", qs[:1], enc, out, ds_root)
    open(pf, "w").write(orig)
    # science change -> stale
    S2 = copy.deepcopy(S)
    S2.manifest["retrieval"]["query_encoder_max_tokens"] = 128
    with pytest.raises(StaleCacheError):
        P.stage_retrieve(S2, "forge", "original", "hybrid", qs[:1], enc, out, ds_root)
    # nv_embed: its published max_length/prefix now enter the identity
    P.stage_retrieve(S, "forge", "original", "nv_embed", qs[:1], enc, out, ds_root)
    S3 = copy.deepcopy(S)
    S3.manifest["published_systems"]["nv_embed"]["max_length"] = 512
    with pytest.raises(StaleCacheError):
        P.stage_retrieve(S3, "forge", "original", "nv_embed", qs[:1], enc, out, ds_root)
    # path axes: state / system / retriever / reader give distinct files
    assert os.path.exists(os.path.join(out, "rankings", "original__hybrid__on.jsonl"))
    assert os.path.exists(os.path.join(out, "rankings", "original__hybrid__off.jsonl"))
    from leap.qa import cond_tag
    assert cond_tag("retrieved", "trace_cap", "on") != cond_tag("retrieved", "trace_cap", "off")


def test_embed_passages_refuses_other_max_length(tmp_path):
    from leap import synthetic
    from leap.common import TraceCapError
    from leap.encoders import SyntheticHashEncoder
    from leap.indexing import embed_passages
    synthetic.build(str(tmp_path))
    ds = str(tmp_path / "datasets")
    m = embed_passages(ds, "forge", "900001", "dr_ehr", SyntheticHashEncoder(), "rev1", max_length=1024)
    assert m["max_length"] == 1024
    assert embed_passages(ds, "forge", "900001", "dr_ehr", SyntheticHashEncoder(), "rev1", max_length=1024)["skipped"]
    with pytest.raises(TraceCapError):
        embed_passages(ds, "forge", "900001", "dr_ehr", SyntheticHashEncoder(), "rev1", max_length=512)
    assert embed_passages(ds, "forge", "900001", "dr_ehr", SyntheticHashEncoder(), "rev1", max_length=512,
                          force=True)["max_length"] == 512


# ------------------------------------------------------------------ A1 published cutoff
def test_published_baselines_use_question_cutoff(settings, tmp_path):
    from leap import published as PB, synthetic
    from leap.data import PatientBundle, load_questions
    from leap.encoders import SyntheticHashEncoder
    synthetic.build(str(tmp_path))
    ds_root = str(tmp_path / "datasets")
    q = load_questions(ds_root, "forge")[0]
    b = PatientBundle(ds_root, "forge", q["pid"])
    dates = sorted({d for d in b.dates if d})
    cut = dates[len(dates) // 2]
    enc = SyntheticHashEncoder(max_length=512)
    r_all = PB.rank_dr_ehr(settings, b, q["question"], enc)
    r_cut = PB.rank_dr_ehr(settings, b, q["question"], enc, cut)
    kept = {b.chunk_ids[j] for j in r_cut["order"]}
    assert kept == {c for c, d in zip(b.chunk_ids, b.dates) if d and d <= cut} and len(r_cut["order"]) < len(r_all["order"])
    h = PB.rank_hybrid_rag(settings, b, q["question"], enc, PB.SyntheticColBERT(), cut)
    assert {b.chunk_ids[j] for j in h["order"]} == kept
    for k in ("bm25", "qwen3", "rrf", "colbert", "bm25_rank", "qwen3_rank"):
        assert k in h["stages"]
    # through the stage: the cutoff enters the input hash and is recorded
    S = copy.deepcopy(settings)
    out = str(tmp_path / "runs" / "pub" / "forge")
    q2 = dict(q, cutoff=cut)
    PB.stage_published(S, "forge", "dr_ehr_large", [q2], out, ds_root, enc)
    rec = json.loads(open(os.path.join(out, "rankings", "dr_ehr_large__native__native.jsonl")).readline())
    assert rec["cutoff"] == cut and set(rec["chunk_ranking"]) == kept


# ------------------------------------------------------------------ A3 manifest-driven constants
def test_constants_from_manifest_and_validator_guards(settings):
    from leap import config
    from leap.encoders import qwen3_settings
    from leap.pipeline import retriever_spec, state_factor
    assert retriever_spec(settings, "hybrid")[:2] == (0.5, 0.5)
    assert (state_factor(settings, "off"), state_factor(settings, "on")) == (1.0, 1.5)
    q = qwen3_settings(settings)
    assert q["query_format"] == "Instruct: {task}\nQuery:{query}" and q["max_length"] == 8192
    for path, val in (("retrieval.hybrid.bm25_weight", 0.7), ("temporal.factor_on", 2.0),
                      ("retrieval.negative_scores", "clip"), ("published_systems.hybrid_rag.qwen3_query_format", "Q:{query}"),
                      ("published_systems.hybrid_rag.qwen3_max_length", 4096), ("published_systems.hybrid_rag.rrf_k", 30)):
        m = copy.deepcopy(settings.manifest)
        config.set_dotted(m, path, val)
        errs, _ = config.validate(m, settings.profile)
        assert errs, path


def test_manifest_science_hash_unchanged_from_v030(settings):
    """v0.4.0 keeps configs/research_manifest.yaml scientifically identical to v0.3.0."""
    assert settings.science_sha() == "bbc732a035fdd62229f38c4aefc55ed5d8a2950abd6542a516722136a102a0a4"


def test_nonneg_before_boost():
    from leap.scoring import nonneg_before_boost, rank_channels
    s = np.array([-1.0, 0.5, 2.0])
    assert nonneg_before_boost(s).min() == 0.0
    x = np.array([0.0, 0.2, 1.0])
    assert np.array_equal(nonneg_before_boost(x), x)                      # protocol scores untouched
    rows = np.arange(3)
    a = rank_channels([s], [1.0], rows, np.ones(3, bool), np.array([True, False, False]), 1.5, 60)
    b = rank_channels([s - s.min()], [1.0], rows, np.ones(3, bool), np.array([True, False, False]), 1.5, 60)
    assert list(a["order"]) == list(b["order"])


def test_remote_code_encoder_has_tokenizer():
    from leap.encoders import Qwen3Embedder, RemoteCodeEncoder
    assert isinstance(RemoteCodeEncoder.__dict__["tokenizer"], property)
    assert isinstance(Qwen3Embedder.__dict__["tokenizer"], property)


# ------------------------------------------------------------------ A8 index build
def test_index_build_bm25_and_medcpt(syn):
    r = _tc(syn, "index", "build", "--dataset", "forge", "--retriever", "bm25", "--pids", "900001")
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["n_identical"] == 1 and j["n_written"] == 0
    r = _tc(syn, "index", "build", "--dataset", "forge", "--retriever", "medcpt", "--pids", "900001", "--synthetic")
    assert r.returncode == 0 and json.loads(r.stdout)["patients"][0]["min_cosine"] >= 0.99999
    # tamper with the installed BM25 index -> rebuild differs -> refused; --force needs --label
    voc = syn / "datasets" / "forge" / "bundle" / "900001" / "bm25_index" / "vocab.index.json"
    v = json.loads(voc.read_text())
    v["zz_extra_token"] = max(v.values()) + 1
    voc.write_text(json.dumps(v))
    r = _tc(syn, "index", "build", "--dataset", "forge", "--retriever", "bm25", "--pids", "900001")
    assert r.returncode == 2 and json.loads(r.stdout)["n_refused"] == 1
    r = _tc(syn, "index", "build", "--dataset", "forge", "--retriever", "bm25", "--pids", "900001", "--force")
    assert r.returncode == 2
    r = _tc(syn, "index", "build", "--dataset", "forge", "--retriever", "bm25", "--pids", "900001", "--force",
            "--label", "rebuild_test")
    assert r.returncode == 0 and json.loads(r.stdout)["n_written"] == 1
    assert any(f.startswith("bm25_index.archive_") for f in os.listdir(syn / "datasets" / "forge" / "bundle" / "900001"))
    r = _tc(syn, "index", "build", "--dataset", "forge", "--retriever", "bm25", "--pids", "900001")
    assert json.loads(r.stdout)["n_identical"] == 1


# ------------------------------------------------------------------ A9 data setup
def test_data_setup_orchestration(tmp_path):
    src = tmp_path / "src"
    assert _tc(src, "synthetic", "make").returncode == 0
    arch = tmp_path / "arch"
    r = _tc(src, "data", "export-archives", "--source-root", str(src), "--out", str(arch), "--only", "forge_core")
    assert r.returncode == 0, r.stderr
    dst = tmp_path / "dst"
    r = _tc(dst, "data", "setup", "--dataset", "forge", "--archive", str(arch / "forge_core.tar.gz"))
    assert r.returncode == 0, r.stderr[-800:]
    j = json.loads(r.stdout)
    assert j["ok"] and j["verify-archive"] and j["validate"]["ok"] and "patients_not_ready" in j["check-ready"]
    r = _tc(dst, "data", "setup", "--dataset", "forge", "--archive", str(arch / "forge_core.tar.gz"), "--pids", "900001")
    assert r.returncode == 0 and json.loads(r.stdout)["install-archive"]["n_already_identical"] > 0
    bad = tmp_path / "bad.tar.gz"
    shutil.copy(arch / "forge_core.tar.gz", bad)
    shutil.copy(str(arch / "forge_core.tar.gz") + ".MANIFEST.json", str(bad) + ".MANIFEST.json")
    with open(bad, "r+b") as f:
        f.seek(100); f.write(b"\x00\x01\x02")
    r = _tc(tmp_path / "dst2", "data", "setup", "--dataset", "forge", "--archive", str(bad))
    assert r.returncode != 0


# ------------------------------------------------------------------ A10 plan --full
def test_plan_full_lists_every_condition_with_parsable_commands(syn):
    r = _tc(syn, "plan", "--run", "planx", "--full")
    assert r.returncode == 0
    j = json.loads(r.stdout)
    assert j["n_conditions"] == 78 + 48 + 5
    assert j["by_table"]["table1"]["n"] == 78 and j["by_table"]["table2"]["n"] == 48 and j["by_table"]["table3"]["n"] == 5
    assert len({c["id"] for c in j["conditions"]}) == j["n_conditions"]
    from leap.cli import build_parser
    P = build_parser()
    n = 0
    for c in j["conditions"]:
        assert c["commands"] and isinstance(c["depends_on"], list) and "present" in c
        for cmd in c["commands"]:
            P.parse_args(shlex.split(cmd)[1:]); n += 1
    assert n > 131
    r = _tc(syn, "plan", "--run", "planx", "--full", "--format", "commands", "--datasets", "chat")
    assert r.returncode == 0 and "leap read" in r.stdout and "offload run" in r.stdout


def test_declarative_keys_match_code(settings):
    """Manifest keys that only document hard-coded behaviour equal the implementing constants; edits are refused."""
    import inspect
    from leap import config, indexing, lora, metrics, overlap, pipeline, runs
    D = config.DECLARATIVE
    for ds in ("forge", "chat", "ds"):
        assert D[f"datasets.{ds}.retrieval_metrics"] == list(runs.METRICS[ds])
    assert (D["retrieval.chunking.max_tokens"], D["retrieval.chunking.overlap"]) == (indexing.MAXT, indexing.OVL)
    assert D["retrieval.chunking.tokenizer"] == settings.model("article_encoder")["id"]
    assert inspect.signature(metrics.unit_metrics).parameters["k"].default == D["evaluation.k"]
    assert len(next(iter(overlap.trigrams(["a", "b", "c"])))) == D["teacher_overlap.ngram"]
    assert sorted(set(pipeline.SYSTEM_ARM.values())) == sorted(D["policy.arms"])
    assert 'random.Random(f"{R[\'seed\']}-{pid}")' in inspect.getsource(lora)
    for k, v in D.items():
        assert config.get(settings.manifest, k) == v, k
        m = copy.deepcopy(settings.manifest)
        config.set_dotted(m, k, "changed")
        assert config.validate(m, settings.profile)[0], k
