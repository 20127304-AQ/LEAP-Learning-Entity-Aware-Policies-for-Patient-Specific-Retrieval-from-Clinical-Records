import json
import os
import pytest
from leap import checks, config, prompts
from leap.common import TraceCapError


def test_vendored_modules_unchanged():
    assert checks.vendored()["passed"]


def test_fixed_settings_enforced(settings):
    with pytest.raises(TraceCapError):
        config.load(settings.manifest_path, settings.profile_path, {"temporal.factor_on": 2.0})
    with pytest.raises(TraceCapError):
        config.load(settings.manifest_path, settings.profile_path, {"retrieval.rrf_k": 10})


def test_frozen_refused_while_open_settings(settings):
    with pytest.raises(TraceCapError):
        config.load(settings.manifest_path, settings.profile_path, {"status": "frozen"})


def test_q2d_v3_removes_default_system_only():
    demos = [{"query": "q", "passage": "p"}]
    v0 = prompts.q2d_prompt("What dose?", demos, "v0_original_user_turn")
    v3 = prompts.q2d_prompt("What dose?", demos, "v3_no_default_system")
    assert "You are Qwen" in v0 and "You are Qwen" not in v3
    assert v0.split("<|im_start|>user", 1)[1] == v3.split("<|im_start|>user", 1)[1]


def test_export_import_hash_verification(tmp_path):
    from leap.exchange import export_jobs, import_results
    from leap.common import write_jsonl
    model = {"id": "x/y", "revision": "abc"}
    exp = export_jobs(str(tmp_path / "b"), "read", [{"job_id": "j1", "prompt": "P1"}], model, {"temperature": 0.0, "max_tokens": 8})
    write_jsonl(str(tmp_path / "b" / "results.jsonl"), [{"job_id": "j1", "prompt_sha256": "bad", "text": "t", "model": "x/y", "revision": "abc"}])
    with pytest.raises(TraceCapError):
        import_results(str(tmp_path / "b"), str(tmp_path / "runs"))
    import hashlib
    write_jsonl(str(tmp_path / "b" / "results.jsonl"), [{"job_id": "j1", "prompt_sha256": hashlib.sha256(b"P1").hexdigest(), "text": "t",
                                                        "model": "x/y", "revision": "abc"}])
    assert import_results(str(tmp_path / "b"), str(tmp_path / "runs"))["n_imported"] == 1


def test_run_matrix_counts():
    from leap.runs import counts
    c = counts()
    assert c["table1_ranking_conditions"] == 78 and c["table1_scoring_passes"] == 42
    assert c["table1_cpu_replays"] == 36 and c["table2_qa_conditions"] == 48 and c["table3_rows"] == 5


def test_cli_help_all_subcommands():
    from leap.cli import build_parser
    p = build_parser()
    sub = [a for a in p._actions if a.__class__.__name__ == "_SubParsersAction"][0]
    for name, sp in sub.choices.items():
        assert sp.format_help()
