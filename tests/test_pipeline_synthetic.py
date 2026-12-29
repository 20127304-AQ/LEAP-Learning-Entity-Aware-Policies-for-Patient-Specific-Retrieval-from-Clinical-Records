import os
from leap.common import read_jsonl


def test_synthetic_end_to_end_passes(smoke):
    assert smoke["passed"], {k: v for k, v in smoke.items() if k not in ("stages", "tables")}


def test_replay_equals_direct(smoke):
    a, n = smoke["replay_equal_direct"]
    assert n > 0 and a == n


def test_inactive_mask_on_equals_off(smoke):
    a, n = smoke["inactive_mask_on_equal_off"]
    assert n > 0 and a == n


def test_stale_cache_detected(smoke):
    assert smoke["stale_cache_detected"]


def test_missing_runs_flagged_not_zero(settings):
    # v0.4.0: the synthetic smoke now fills every cell (incl. Shared LoRA), so check MISSING on a run with no outputs
    from leap.runs import write_tables
    t = write_tables(settings, "no_outputs_run", ["table1", "table2", "table3"])
    md = open(os.path.join(t["out_dir"], "tables.md")).read()
    assert "Shared LoRA, conditional | MISSING" in md and "0.000" not in md


def test_chat_partial_gold_excluded_and_kept_in_qa(smoke):
    root = smoke["root"]
    rows = read_jsonl(os.path.join(root, "runs", "synthetic", "chat", "scores", "original__hybrid__off.jsonl"))
    assert any(r["status"] == "excluded" for r in rows)
    qa = read_jsonl(os.path.join(root, "runs", "synthetic", "chat", "qa", "reader_7b", "none.scored.jsonl"))
    assert len(qa) == 6


def test_ds_single_note_excluded_from_scoring(smoke):
    rows = read_jsonl(os.path.join(smoke["root"], "runs", "synthetic", "ds", "scores", "original__hybrid__off.jsonl"))
    ex = [r for r in rows if r["status"] == "excluded"]
    assert len(ex) == 1 and "single_note" in ex[0]["reason"]


def test_rankings_are_full_depth(smoke):
    for r in read_jsonl(os.path.join(smoke["root"], "runs", "synthetic", "forge", "rankings", "trace_cap__hybrid__off.jsonl")):
        if r["status"] == "ok":
            assert r["full"] and len(r["chunk_ranking"]) == r["n_candidates"]


def test_search_labels_counted_separately(smoke):
    rs = read_jsonl(os.path.join(smoke["root"], "runs", "synthetic", "forge", "rankings", "concept_only__hybrid__off.jsonl"))
    logs = [r["search_log"] for r in rs if r["status"] == "ok"]
    assert all(l.get("n_policy_fallback_concept_searches", 0) == 0 for l in logs)
    assert any(l.get("n_intended_concept_searches", 0) > 0 for l in logs)
