"""v0.2.0 CLI additions: patient selection flags, unknown-ID error, decide, synthetic adapters (synthetic data only)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tc(root, *args):
    env = {**os.environ, "TRACECAP_PROJECT_ROOT": ROOT, "TRACECAP_DATA_ROOT": str(root),
           "PYTHONPATH": os.path.join(ROOT, "src"), "TRACECAP_PROFILE": os.path.join(ROOT, "configs", "machine_local.yaml")}
    return subprocess.run([sys.executable, "-m", "tracecap.cli", *args], capture_output=True, text=True, env=env)


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    assert _tc(root, "synthetic", "make").returncode == 0
    return root


def test_unknown_patient_id_is_an_error(syn):
    r = _tc(syn, "q2d", "--run", "t", "--dataset", "forge", "--pids", "900001,123", "--synthetic")
    assert r.returncode == 2 and "not in dataset" in r.stderr


def test_pids_file_and_sample(syn):
    f = syn / "p.txt"
    f.write_text("900001\n# comment\n\n900002\n")
    r = _tc(syn, "q2d", "--run", "t1", "--dataset", "forge", "--pids-file", str(f), "--synthetic")
    assert r.returncode == 0 and json.loads(r.stdout)["n"] == 8
    a = _tc(syn, "concepts", "--run", "t2", "--dataset", "forge", "--sample-patients", "1", "--seed", "3", "--synthetic")
    b = _tc(syn, "concepts", "--run", "t3", "--dataset", "forge", "--sample-patients", "1", "--seed", "3", "--synthetic")
    assert a.returncode == 0 and json.loads(a.stdout) == json.loads(b.stdout)


def test_exclude_prompt_selection_flag_parses_and_runs(syn):
    r = _tc(syn, "q2d", "--run", "t4", "--dataset", "forge", "--split", "dev", "--exclude-prompt-selection", "--synthetic")
    assert r.returncode == 0


def test_decide_missing_without_inputs(syn):
    r = _tc(syn, "decide", "--run", "nothing")
    assert r.returncode == 0 and json.loads(r.stdout)["verdict"] == "MISSING"


def test_synthetic_adapters_refuse_real_bundles(syn):
    r = _tc(syn, "synthetic", "adapters")
    assert r.returncode == 0 and json.loads(r.stdout)["n_written"] > 0
    os.remove(syn / "datasets" / "forge" / "bundle" / "900001" / "SYNTHETIC")
    import shutil
    shutil.rmtree(syn / "adapters")
    r = _tc(syn, "synthetic", "adapters")
    assert r.returncode == 2 and "not a synthetic bundle" in r.stderr
