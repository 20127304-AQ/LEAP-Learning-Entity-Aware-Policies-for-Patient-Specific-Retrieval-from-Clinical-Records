"""v0.5.0 rename TRACE-CAP -> LEAP (rename only): CLI alias `trace-cap`, `tracecap` import shim, LEAP_* / TRACECAP_*
environment fallback, system alias `leap` -> legacy key `trace_cap`, and verification of artifacts in the v0.4.0
formats (adapter metadata tracecap_adapter.json, teacher outputs, score caches, offload bundles). Synthetic data only."""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures")
SCIENCE_SHA_V040 = "bbc732a035fdd62229f38c4aefc55ed5d8a2950abd6542a516722136a102a0a4"
RECIPE_SHA_V040 = "9b13dc002f594cbc1c60780b87be132cc50b1511c9df1d75ecf72237a04cc1c1"


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith(("LEAP_", "TRACECAP_"))}


def _env(root, prefix="LEAP_", **extra):
    e = {**_clean_env(), "PYTHONPATH": os.path.join(ROOT, "src")}
    e.update({f"{prefix}PROJECT_ROOT": ROOT, f"{prefix}DATA_ROOT": str(root),
              f"{prefix}PROFILE": os.path.join(ROOT, "configs", "machine_local.yaml")})
    e.update(extra)
    return e


def _run(env, *args, module="leap.cli"):
    return subprocess.run([sys.executable, "-m", module, *args], capture_output=True, text=True, env=env)


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp("v050")
    assert _run(_env(root), "synthetic", "make").returncode == 0
    assert _run(_env(root), "synthetic", "adapters").returncode == 0
    return root


# ------------------------------------------------------------------ CLI entry points + import shim
def test_pyproject_declares_leap_and_legacy_alias():
    import tomllib
    p = tomllib.load(open(os.path.join(ROOT, "pyproject.toml"), "rb"))
    assert p["project"]["scripts"] == {"leap": "leap.cli:main", "trace-cap": "leap.cli:main"}
    assert "src/tracecap" in p["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]


def test_installed_console_scripts_leap_and_trace_cap(tmp_path):
    bindir = os.path.dirname(sys.executable)
    exes = [os.path.join(bindir, n) for n in ("leap", "trace-cap")]
    if not all(os.path.exists(x) for x in exes):
        pytest.skip("console scripts not installed in this interpreter's environment")
    outs = []
    for x in exes:
        r = subprocess.run([x, "--version"], capture_output=True, text=True, env=_env(tmp_path))
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout.strip())
        v = subprocess.run([x, "config", "validate"], capture_output=True, text=True, env=_env(tmp_path))
        assert v.returncode == 0 and json.loads(v.stdout)["science_sha256"] == SCIENCE_SHA_V040
    assert outs[0].startswith("leap ") and outs[1].startswith("trace-cap ")
    assert outs[0].split()[1] == outs[1].split()[1]


def test_python_m_legacy_module_runs(tmp_path):
    for mod in ("leap.cli", "tracecap.cli"):
        r = _run(_env(tmp_path), "config", "validate", module=mod)
        assert r.returncode == 0, (mod, r.stderr)
        assert json.loads(r.stdout)["science_sha256"] == SCIENCE_SHA_V040


def test_import_shim_returns_same_module_objects():
    import leap
    import leap.cli
    import leap.common
    import leap.vendored.temporal
    import tracecap
    import tracecap.cli
    from tracecap import config as tc_config
    from tracecap.common import TraceCapError
    from tracecap.vendored import temporal
    import leap.config
    assert tracecap.cli is leap.cli and tc_config is leap.config and temporal is leap.vendored.temporal
    assert TraceCapError is leap.common.TraceCapError
    assert tracecap.__version__ == leap.__version__ and tracecap.LABEL == leap.LABEL


def test_prog_name_follows_invocation(monkeypatch):
    from leap import cli
    monkeypatch.setattr(sys, "argv", ["/x/bin/trace-cap"])
    assert cli.build_parser().prog == "trace-cap"
    monkeypatch.setattr(sys, "argv", ["/x/bin/leap"])
    assert cli.build_parser().prog == "leap"


# ------------------------------------------------------------------ environment: LEAP_* wins, TRACECAP_* fallback
def test_envcompat_rules():
    from leap import envcompat as E
    env = {"TRACECAP_DATA_ROOT": "/old"}
    assert E.resolve("DATA_ROOT", env) == "/old"
    assert E.effective_environ(env)["LEAP_DATA_ROOT"] == "/old"
    env = {"LEAP_DATA_ROOT": "/new", "TRACECAP_DATA_ROOT": "/old"}
    assert E.resolve("DATA_ROOT", env) == "/new" and E.conflicts(env) == ["DATA_ROOT"]
    eff = E.effective_environ(env)
    assert eff["TRACECAP_DATA_ROOT"] == "/new" and env["TRACECAP_DATA_ROOT"] == "/old"   # input never mutated
    assert E.warn_conflicts(env, warn=False) and not E.conflicts({"LEAP_ENV": "x", "TRACECAP_ENV": "x"})


@pytest.mark.parametrize("prefix", ["LEAP_", "TRACECAP_"])
def test_profile_paths_resolve_from_either_prefix(tmp_path, prefix):
    r = _run(_env(tmp_path, prefix), "config", "show")
    assert r.returncode == 0, r.stderr
    prof = json.loads(r.stdout)["profile"]
    assert prof["paths"]["data_root"] == str(tmp_path) and prof["paths"]["runs"] == f"{tmp_path}/runs"
    assert "warning" not in r.stderr


def test_leap_wins_and_warns_when_both_set_and_differ(tmp_path):
    other = tmp_path / "legacy"
    env = _env(tmp_path, "LEAP_", TRACECAP_DATA_ROOT=str(other))
    r = _run(env, "config", "show")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["profile"]["paths"]["data_root"] == str(tmp_path)
    assert "both LEAP_DATA_ROOT" in r.stderr and "using LEAP_DATA_ROOT" in r.stderr


def test_leap_hf_home_override_is_path_only(tmp_path):
    os.environ.setdefault("TRACECAP_PROJECT_ROOT", ROOT)
    from leap import config
    env = _env(tmp_path, "LEAP_", LEAP_HF_HOME=str(tmp_path / "data2_hf"))
    r = _run(env, "models", "download", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["hf_home"] == str(tmp_path / "data2_hf")
    v = _run(env, "config", "validate")
    assert json.loads(v.stdout)["science_sha256"] == SCIENCE_SHA_V040


def test_shell_env_compat(tmp_path):
    sh = os.path.join(ROOT, "slurm", "env_compat.sh")
    base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    r = subprocess.run(["bash", "-c", f"source {sh}; echo $LEAP_DATA_ROOT $TRACECAP_DATA_ROOT"], capture_output=True,
                       text=True, env={**base, "TRACECAP_DATA_ROOT": "/old"})
    assert r.stdout.split() == ["/old", "/old"]
    r = subprocess.run(["bash", "-c", f"source {sh}; echo $LEAP_DATA_ROOT $TRACECAP_DATA_ROOT"], capture_output=True,
                       text=True, env={**base, "TRACECAP_DATA_ROOT": "/old", "LEAP_DATA_ROOT": "/new"})
    assert r.stdout.split() == ["/new", "/new"] and "differ" in r.stderr


# ------------------------------------------------------------------ system alias leap -> trace_cap
def test_system_and_tag_aliases_parse_to_legacy_key():
    from leap.cli import build_parser
    P = build_parser()
    a = P.parse_args(["retrieve", "--run", "r", "--dataset", "forge", "--system", "leap", "--retriever", "hybrid"])
    assert a.system == "trace_cap"
    a = P.parse_args(["read", "--run", "r", "--dataset", "forge", "--reader", "reader_7b", "--cond", "retrieved",
                      "--system", "leap", "--state", "on"])
    assert a.system == "trace_cap"
    for cmd in ("judge", "qa-score"):
        a = P.parse_args([cmd, "--run", "r", "--dataset", "forge", "--reader", "reader_7b", "--tag", "leap__hybrid__off"])
        assert a.tag == "trace_cap__hybrid__off"
    a = P.parse_args(["retrieve", "--run", "r", "--dataset", "forge", "--system", "trace_cap", "--retriever", "bm25"])
    assert a.system == "trace_cap"
    with pytest.raises(SystemExit):
        P.parse_args(["retrieve", "--run", "r", "--dataset", "forge", "--system", "leapx", "--retriever", "bm25"])


def test_leap_alias_reuses_trace_cap_files_without_recompute(syn):
    base = ["--run", "alias", "--dataset", "forge", "--split", "dev", "--synthetic"]
    env = _env(syn)
    for step in (["concepts"], ["policies", "--arm", "patient_lora"]):
        assert _run(env, *step, *base).returncode == 0
    r1 = _run(env, "retrieve", *base, "--system", "trace_cap", "--retriever", "hybrid", "--temporal", "both", "--score")
    assert r1.returncode == 0, r1.stderr
    r2 = _run(env, "retrieve", *base, "--system", "leap", "--retriever", "hybrid", "--temporal", "both", "--score")
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout)
    assert d2["n_scored"] == 0 and d2["n_cached_reused"] == d2["n"] > 0
    rk = sorted(os.listdir(syn / "runs" / "alias" / "forge" / "rankings"))
    assert rk == ["trace_cap__hybrid__off.jsonl", "trace_cap__hybrid__on.jsonl"]
    assert sorted(os.listdir(syn / "runs" / "alias" / "forge" / "cache")) == ["trace_cap__hybrid"]
    r3 = _run(_env(syn, "TRACECAP_"), "retrieve", *base, "--system", "trace_cap", "--retriever", "hybrid",
              "--temporal", "both", module="tracecap.cli")
    assert r3.returncode == 0 and json.loads(r3.stdout)["n_scored"] == 0


# ------------------------------------------------------------------ legacy artifacts verify under LEAP
def test_legacy_identifiers_retained_byte_identical():
    os.environ.setdefault("TRACECAP_PROJECT_ROOT", ROOT)
    import inspect
    from leap import LEGACY_LABEL, adapters, config, lora, pipeline, scoring, teacher_gen
    S = config.load(os.path.join(ROOT, "configs", "research_manifest.yaml"), os.path.join(ROOT, "configs", "machine_local.yaml"))
    assert S.m("manifest_version") == "tracecap-research-1"
    assert adapters.META == "tracecap_adapter.json"
    assert scoring.CACHE_FORMAT == "tracecap-score-cache-1"
    assert "trace_cap" in pipeline.SYSTEMS and pipeline.SYSTEM_ARM["trace_cap"] == "patient_lora"
    assert inspect.signature(teacher_gen.run_batch).parameters["label"].default == LEGACY_LABEL == "TRACE-CAP Portable UIT Package"
    assert S.science_sha() == SCIENCE_SHA_V040
    assert lora.recipe_sha(S) == RECIPE_SHA_V040
    assert all("trace_cap" in f for f in S.m("evaluation.families.primary"))


def test_legacy_adapter_metadata_verifies_with_lora_verify(syn):
    d = syn / "adapters" / "forge" / "dev"
    pids = sorted(os.listdir(d))
    assert pids and all(os.path.exists(d / p / "tracecap_adapter.json") for p in pids)
    for p in pids:
        r = _run(_env(syn), "lora", "verify", "--dataset", "forge", "--split", "dev", "--pid", p)
        assert r.returncode == 0 and json.loads(r.stdout)["ok"], r.stderr
    if len(pids) > 1:   # another patient's adapter is still rejected
        r = _run(_env(syn), "lora", "verify", "--dataset", "forge", "--split", "dev", "--pid", pids[0], "--adapter-pid", pids[1])
        assert r.returncode == 2 and "rejected" in r.stderr


def test_v040_adapter_meta_file_verifies(tmp_path):
    """A tracecap_adapter.json written in the v0.4.0 format (shipped fixture) verifies via leap.adapters."""
    from leap.adapters import verify_adapter
    from leap.common import sha256_file
    meta = json.load(open(os.path.join(FIX, "outputs", "adapters", "forge", "dev", "900001", "tracecap_adapter.json")))
    d = tmp_path / "a"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"synthetic-weights")
    meta["adapter_sha256"] = sha256_file(str(d / "adapter_model.safetensors"))
    (d / "tracecap_adapter.json").write_text(json.dumps(meta))
    m = verify_adapter(str(d), scope="patient", dataset="forge", pid="900001", split="dev",
                       snapshot_sha256=meta["snapshot_sha256"], teacher_sha256=meta["teacher_sha256"])
    assert m["pid"] == "900001"


def test_legacy_teacher_outputs_import_and_verify(syn, tmp_path):
    fresh = tmp_path / "fresh"
    shutil.copytree(syn / "datasets", fresh / "datasets")
    r = _run(_env(fresh), "teacher", "import", "--dataset", "forge", "--src", os.path.join(FIX, "inputs", "teacher", "forge"),
             "--pids", "900001")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["n_imported"] == 1


def test_legacy_score_cache_and_offload_bundle_load():
    from leap.common import read_json
    from leap.exchange import verify_and_load_results
    from leap.scoring import CACHE_FORMAT, ScoreCache
    p = os.path.join(FIX, "outputs", "runs", "RUN", "forge", "cache", "trace_cap__hybrid", "syn_forge_900001_0.npz")
    c = ScoreCache.load(p)
    assert c.qid == "syn_forge_900001_0" and read_json(p + ".done.json")["inputs_sha256"]
    rows = verify_and_load_results(os.path.join(FIX, "outputs", "exchange", "read_forge_reader_32b_none"))
    assert len(rows) == 1 and CACHE_FORMAT == "tracecap-score-cache-1"
