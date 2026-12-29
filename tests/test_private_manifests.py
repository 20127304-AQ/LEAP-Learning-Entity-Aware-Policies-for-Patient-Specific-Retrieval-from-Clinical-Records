"""v0.3.0: private manifests live outside the package; archives build/verify/install (synthetic data only)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tc(root, *args, extra=None):
    env = {**os.environ, "TRACECAP_PROJECT_ROOT": ROOT, "TRACECAP_DATA_ROOT": str(root), "PYTHONPATH": os.path.join(ROOT, "src"),
           "TRACECAP_PROFILE": os.path.join(ROOT, "configs", "machine_local.yaml"), **(extra or {})}
    env.pop("TRACECAP_MANIFESTS", None) if not (extra or {}).get("TRACECAP_MANIFESTS") else None
    return subprocess.run([sys.executable, "-m", "tracecap.cli", *args], capture_output=True, text=True, env=env)


def test_no_id_manifests_in_package():
    res = os.path.join(ROOT, "src", "leap", "resources")
    assert not os.path.exists(os.path.join(res, "data_manifest"))
    for r, _, fs in os.walk(os.path.join(ROOT, "src")):
        for f in fs:
            assert not f.startswith(("patients_", "forge_split", "prompt_selection_patients")), f


def test_real_commands_fail_clearly_without_private_manifests(tmp_path):
    os.makedirs(tmp_path / "legacy" / "forge")
    os.makedirs(tmp_path / "legacy" / "manifests")
    (tmp_path / "legacy" / "forge" / "benchmark.csv").write_text("person_id,question,answer\n")
    (tmp_path / "legacy" / "manifests" / "internal829_gold_visits.json").write_text("[]")
    r = _tc(tmp_path, "data", "import", "--dataset", "forge", "--legacy", str(tmp_path / "legacy"))
    assert r.returncode == 2 and "private manifest" in r.stderr and "forge_split.json" in r.stderr
    os.makedirs(tmp_path / "datasets" / "forge" / "bundle")
    r = _tc(tmp_path, "data", "validate", "--dataset", "forge")
    assert r.returncode == 2 and "patients_forge.csv" in r.stderr


def test_synthetic_works_without_private_manifests_and_env_override(tmp_path):
    assert _tc(tmp_path, "synthetic", "make").returncode == 0           # writes SYNTHETIC manifests
    r = _tc(tmp_path, "q2d", "--run", "x", "--dataset", "forge", "--split", "dev", "--exclude-prompt-selection", "--synthetic")
    assert r.returncode == 0 and json.loads(r.stdout)["n"] == 4         # 900002 (synthetic prompt-selection) excluded
    alt = tmp_path / "alt"
    shutil.move(str(tmp_path / "manifests"), str(alt))
    r = _tc(tmp_path, "q2d", "--run", "y", "--dataset", "forge", "--exclude-prompt-selection", "--synthetic")
    assert r.returncode == 2 and "private manifest" in r.stderr
    r = _tc(tmp_path, "q2d", "--run", "z", "--dataset", "forge", "--exclude-prompt-selection", "--synthetic",
            extra={"TRACECAP_MANIFESTS": str(alt)})
    assert r.returncode == 0


def test_archive_roundtrip_and_tamper_detection(tmp_path):
    src, out, dst = tmp_path / "src", tmp_path / "out", tmp_path / "dst"
    assert _tc(src, "synthetic", "make").returncode == 0
    r = _tc(src, "data", "export-archives", "--source-root", str(src), "--out", str(out))
    assert r.returncode == 0 and "forge_core" in json.loads(r.stdout)
    a = str(out / "forge_core.tar.gz")
    assert json.loads(_tc(src, "data", "verify-archive", "--archive", a).stdout)["ok"]
    r = _tc(dst, "data", "install-archive", "--archive", a, "--pids", "900001")
    assert r.returncode == 0 and json.loads(r.stdout)["n_written"] > 0
    assert os.path.exists(dst / "datasets" / "forge" / "bundle" / "900001" / "chunks.jsonl")
    assert not os.path.exists(dst / "datasets" / "forge" / "bundle" / "900002")
    assert os.path.exists(dst / "manifests" / "forge_split.json")
    r = _tc(src, "data", "export-archives", "--source-root", str(src), "--out", str(tmp_path / "out2"), "--only", "forge_core")
    assert json.loads(r.stdout)["forge_core"]["archive_sha256"] == json.load(open(a + ".MANIFEST.json"))["archive_sha256"]   # deterministic
    with open(a, "ab") as f:
        f.write(b"x")
    r = _tc(src, "data", "verify-archive", "--archive", a)
    assert r.returncode == 2 and "differs" in r.stderr
