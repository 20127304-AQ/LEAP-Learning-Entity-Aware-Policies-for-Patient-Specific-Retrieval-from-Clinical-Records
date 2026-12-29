"""v0.4.0: temporal contract and policy-arm checks on synthetic fixtures (complete condition matrix via the smoke)."""
import copy
import glob
import json
import os

import numpy as np
import pytest

from leap.common import read_merged


def _S(settings, root):
    S = copy.deepcopy(settings)
    for k in ("datasets", "teacher", "adapters", "runs", "exchange", "manifests"):
        S.profile["paths"][k] = os.path.join(str(root), k)
    return S


@pytest.fixture(scope="module")
def world(settings, tmp_path_factory):
    from leap import synthetic
    root = tmp_path_factory.mktemp("temporal")
    synthetic.build(str(root))
    S = _S(settings, root)
    synthetic.adapters(S)
    return S


def test_complete_matrix_no_missing_cells(smoke):
    """Synthetic end-to-end: every Table 1 (78), Table 2 (48) and Table 3 (5, incl. Shared LoRA) cell is filled."""
    assert smoke["passed"], {k: smoke[k] for k in ("replay_equal_direct", "inactive_mask_on_equal_off", "primary_family")}
    md = open(os.path.join(smoke["tables"]["out_dir"], "tables.md")).read()
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and not ln.startswith("| Retrieval system")
            and not ln.startswith("| Reader") and not ln.startswith("| Method")]
    assert len(rows) == 14 + 10 + 5 and not any("MISSING" in ln for ln in rows)
    assert smoke["replay_equal_direct"][0] == smoke["replay_equal_direct"][1] > 0
    assert smoke["inactive_mask_on_equal_off"][0] == smoke["inactive_mask_on_equal_off"][1] > 0


def test_boost_applied_once_on_preboost_cache_and_off_is_original(smoke):
    from leap.scoring import ScoreCache, rank_channels, rank_from_cache
    root = smoke["root"]
    n_active = 0
    for ds in ("forge", "chat", "ds"):
        for f in sorted(glob.glob(os.path.join(root, "runs", "synthetic", ds, "cache", "*", "*.npz"))):
            c = ScoreCache.load(f)
            tag = os.path.basename(os.path.dirname(f))
            on = read_merged(os.path.join(root, "runs", "synthetic", ds, "rankings", f"{tag}__on.jsonl"))
            off = read_merged(os.path.join(root, "runs", "synthetic", ds, "rankings", f"{tag}__off.jsonl"))
            r_on = {r["qid"]: r for r in on}[c.qid]
            r_off = {r["qid"]: r for r in off}[c.qid]
            assert r_on["factor"] == 1.5 and r_off["factor"] == 1.0
            scores = [c.channel_score(k) for k in range(c.n_channels)]
            assert all(float(s.min()) >= 0.0 for s in scores)               # non-negative BEFORE the multiplier
            once = rank_channels(scores, c.weights, c.store_rows, c.eligible, c.mask, 1.5, c.rrf_k)
            assert [c.chunk_ids[j] for j in once["order"]] == r_on["chunk_ranking"]
            assert np.allclose([once["fused"][j] for j in once["order"]], r_on["fused_scores"], atol=0, rtol=0)
            # OFF = original: identical to ranking with no mask at all
            plain = rank_channels(scores, c.weights, c.store_rows, c.eligible, None, 1.0, c.rrf_k)
            assert [c.chunk_ids[j] for j in plain["order"]] == r_off["chunk_ranking"]
            if c.mask is not None and r_on["mask_mixed"]:
                n_active += 1
                twice = rank_channels([s * np.where(c.mask, 1.5, 1.0) for s in scores], c.weights, c.store_rows,
                                      c.eligible, c.mask, 1.5, c.rrf_k)
                if twice["order"].tolist() != once["order"].tolist():
                    assert [c.chunk_ids[j] for j in twice["order"]] != r_on["chunk_ranking"]
            assert np.array_equal(rank_from_cache(c, 1.5)["order"], once["order"])
    assert n_active > 0


def test_both_equals_separate_on_and_off(world):
    from leap import pipeline as P
    from leap.data import load_questions
    from leap.encoders import SyntheticHashEncoder
    ds_root = world.path("datasets")
    qs = load_questions(ds_root, "forge")
    enc = SyntheticHashEncoder(max_length=64)
    a = P.run_dir(world, "both", "forge")
    b = P.run_dir(world, "separate", "forge")
    P.stage_retrieve(world, "forge", "original", "hybrid", qs, enc, a, ds_root, states=("off", "on"))
    P.stage_retrieve(world, "forge", "original", "hybrid", qs, enc, b, ds_root, states=("on",))
    P.stage_retrieve(world, "forge", "original", "hybrid", qs, enc, b, ds_root, states=("off",))
    for st in ("off", "on"):
        x = {r["qid"]: r for r in read_merged(os.path.join(a, "rankings", f"original__hybrid__{st}.jsonl"))}
        y = {r["qid"]: r for r in read_merged(os.path.join(b, "rankings", f"original__hybrid__{st}.jsonl"))}
        assert set(x) == set(y)
        for q in x:
            assert x[q]["chunk_ranking"] == y[q]["chunk_ranking"] and x[q]["fused_scores"] == y[q]["fused_scores"]


def test_generated_text_and_history_never_parsed(world, monkeypatch):
    """The time mask is built from the CURRENT question only: Query2doc pseudo-documents, TRACE-CAP policies and
    Chat history (all may contain dates) never reach the date parser."""
    from leap import pipeline as P, temporal as T
    from leap.common import append_part
    from leap.data import load_questions
    from leap.encoders import SyntheticHashEncoder
    from leap.generation import SyntheticGenerator
    seen = []
    real = T.question_mask

    def spy(text, *a, **k):
        seen.append(text)
        return real(text, *a, **k)
    monkeypatch.setattr(T, "question_mask", spy)
    enc = SyntheticHashEncoder(max_length=64)
    ds_root = world.path("datasets")
    for ds in ("forge", "chat"):
        qs = load_questions(ds_root, ds)
        out = P.run_dir(world, "parse", ds)
        for q in qs:                                       # pseudo-documents full of dates
            append_part(os.path.join(out, "q2d", "expansions.jsonl"),
                        {"qid": q["qid"], "pid": q["pid"], "expansion": "On 2020-01-05 and after 03/04/2019 since 2018 the "
                         "patient was seen before 12 March 2021.", "fallback": False, "class": "ok", "prompt_sha256": "x"})
        P.stage_concepts(world, ds, qs, SyntheticGenerator(), out)
        P.stage_policies(world, ds, "patient_lora", qs, SyntheticGenerator(), out, ds_root)
        for system in ("original", "query2doc", "trace_cap"):
            seen.clear()
            P.stage_retrieve(world, ds, system, "hybrid", qs, enc, out, ds_root, force=True)
            assert seen == [q["question"] for q in qs], (ds, system)
        if ds == "chat":
            assert any(q.get("history") for q in qs)
        masks = {}
        for system in ("original", "query2doc", "trace_cap"):
            for r in read_merged(os.path.join(out, "rankings", f"{system}__hybrid__on.jsonl")):
                masks.setdefault(r["qid"], set()).add(json.dumps(r["mask_info"], sort_keys=True))
        assert all(len(v) == 1 for v in masks.values())   # same mask for every system of a question


def test_reader_uses_stored_state_ranking_and_never_reboosts(world, monkeypatch):
    from leap import pipeline as P, qa as QA, scoring, temporal as T
    from leap.data import load_questions
    from leap.encoders import SyntheticHashEncoder, _WhitespaceTok
    from leap.generation import SyntheticGenerator
    ds_root = world.path("datasets")
    qs = load_questions(ds_root, "forge")
    out = P.run_dir(world, "readstate", "forge")
    P.stage_retrieve(world, "forge", "original", "hybrid", qs, SyntheticHashEncoder(max_length=64), out, ds_root)

    def boom(*a, **k):
        raise AssertionError("reader stage must not rank / boost / parse dates")
    monkeypatch.setattr(scoring, "rank_channels", boom)
    monkeypatch.setattr(T, "question_mask", boom)
    tok = _WhitespaceTok()
    for st in ("off", "on"):
        QA.stage_read(world, "forge", "reader_7b", qs, "retrieved", "original", st, out, ds_root, SyntheticGenerator(), tok)
    on = {r["qid"]: r for r in read_merged(os.path.join(out, "rankings", "original__hybrid__on.jsonl"))}
    rows = QA.build_reader_prompts(world, "forge", qs, "retrieved",
                                   os.path.join(out, "rankings", "original__hybrid__on.jsonl"), tok, ds_root)
    for r in rows:
        if r["status"] == "ok":
            kept = r["evidence_meta"]
            assert kept is not None
    # state separation of reader outputs
    qd = os.path.join(out, "qa", "reader_7b")
    assert os.path.exists(os.path.join(qd, "original__hybrid__on.answers.jsonl"))
    assert os.path.exists(os.path.join(qd, "original__hybrid__off.answers.jsonl"))
    assert on


class _Rec:
    """Recording stub generator: remembers the adapter of every call."""
    synthetic = True

    def __init__(self):
        from leap.generation import SyntheticGenerator
        self.g, self.adapters = SyntheticGenerator(), []

    def generate(self, prompts, decoding, adapter=None, seeds=None):
        self.adapters += [adapter] * len(prompts)
        return self.g.generate(prompts, decoding, adapter=adapter, seeds=seeds)


def test_policy_arms_adapter_loading_and_wrong_patient_rejection(world):
    import shutil
    from leap import pipeline as P
    from leap.adapters import adapter_dir
    from leap.common import AdapterMismatchError, read_json
    from leap.data import load_questions
    from leap.generation import SyntheticGenerator
    ds_root = world.path("datasets")
    qs = load_questions(ds_root, "forge", "dev")
    out = P.run_dir(world, "arms", "forge")
    P.stage_concepts(world, "forge", qs, SyntheticGenerator(), out)
    g = _Rec()
    P.stage_policies(world, "forge", "base_policy", qs, g, out, ds_root)
    assert g.adapters and all(a is None for a in g.adapters)            # base policy: no adapter at all
    recs = read_merged(os.path.join(out, "policy", "policies_base_policy.jsonl"))
    assert all(r["adapter_sha256"] is None for r in recs if r["status"] == "ok")
    g = _Rec()
    P.stage_policies(world, "forge", "patient_lora", qs, g, out, ds_root)
    for a in g.adapters:
        pid = a.name.split("-", 1)[1]
        meta = read_json(os.path.join(adapter_dir(world.path("adapters"), "forge", "dev", pid), "tracecap_adapter.json"))
        assert a.path == adapter_dir(world.path("adapters"), "forge", "dev", pid) and a.sha256 == meta["adapter_sha256"]
    # wrong patient: put patient A's adapter in patient B's slot -> rejected (never used)
    pids = sorted({q["pid"] for q in qs})
    assert len(pids) >= 2
    da, db = (adapter_dir(world.path("adapters"), "forge", "dev", p) for p in pids[:2])
    bak = db + ".bak"
    shutil.move(db, bak)
    shutil.copytree(da, db)
    try:
        with pytest.raises(AdapterMismatchError):
            P.stage_policies(world, "forge", "patient_lora", [q for q in qs if q["pid"] == pids[1]], _Rec(),
                             P.run_dir(world, "arms_wrong", "forge"), ds_root)
    finally:
        shutil.rmtree(db)
        shutil.move(bak, db)
