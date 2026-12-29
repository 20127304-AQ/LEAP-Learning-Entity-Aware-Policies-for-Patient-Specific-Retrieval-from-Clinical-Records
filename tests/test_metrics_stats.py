import numpy as np
from leap import metrics, stats


def test_required_metric_example():
    m = metrics.unit_metrics(["x", "g1", "y", "g2", "z", "g3"], ["g1", "g2", "g3"])
    assert abs(m["recall@5"] - 2 / 3) < 1e-12 and m["complete@5"] == 0.0 and abs(m["mrr"] - 0.5) < 1e-12


def test_duplicate_units_deduplicated():
    ur = metrics.dedup_units(["c1", "c2", "c3", "c4"], {"c1": "u1", "c2": "u1", "c3": "u2", "c4": "u1"})
    assert ur == ["u1", "u2"]


def test_gold_more_than_five_kept_in_denominator():
    m = metrics.unit_metrics([f"u{i}" for i in range(10)], [f"u{i}" for i in range(6)])
    assert m["structurally_limited"] and m["complete@5"] == 0.0 and abs(m["recall@5"] - 5 / 6) < 1e-12


def test_ds_single_note_excluded_from_ranking_only():
    ok, why = metrics.ds_eligibility(["1"], "1")
    assert not ok and why == "single_note_record_excluded_from_ranking"
    assert metrics.ds_eligibility(["1", "2"], "2")[0]


def test_random_reference():
    r = metrics.random_reference([2, 2])
    assert abs(r["hit@1"] - 0.5) < 1e-12 and abs(r["mrr"] - 0.75) < 1e-12


def test_bootstrap_signflip_holm_deterministic():
    pids = ["a", "a", "b", "c", "c", "d"]
    d = [0.1, 0.0, 0.2, -0.1, 0.3, 0.0]
    a1, a2 = stats.bootstrap_ci(pids, d), stats.bootstrap_ci(pids, d)
    assert a1 == a2 and a1["reps"] == 10000 and a1["seed"] == 42
    p = stats.signflip_test(pids, d)["p_two_sided"]
    assert 0 < p <= 1
    h = stats.holm({"x": 0.01, "y": 0.04})
    assert h["x"]["p_holm"] == 0.02 and h["y"]["p_holm"] == 0.04
