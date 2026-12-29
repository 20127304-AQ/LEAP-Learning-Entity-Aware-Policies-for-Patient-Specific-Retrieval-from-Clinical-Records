"""v0.4.0 Part C (GPU compatibility + resource profiles): GiB-only machine profiles, pre-load memory checks (exit 3),
budget-derived memory fraction / vLLM utilization, execution locks (C6) for generative stages and the generation cache,
embedding environment checks, teacher context pre-flight / profile routing. CPU only; GPU behaviour is measured on Modal
(VERIFICATION_REPORT.md, Part C)."""
import copy
import json
import os
import types

import pytest

from leap import config, memory
from leap.common import TraceCapError
from leap.execfp import (ExecGuard, ExecMismatchError, GEN_LOCK_FIELDS, check_embedding_env, lock_sha)

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
PROFILES = ("machine_uit_24gb.yaml", "machine_uit_48gb.yaml", "machine_large_gpu.yaml", "machine_2x80gb.yaml", "machine_141gb.yaml",
            "machine_uit.yaml", "machine_local.yaml")


def _load(prof, tmp_path=None):
    os.environ.setdefault("TRACECAP_PROJECT_ROOT", "/tmp/tc_proj")
    os.environ.setdefault("TRACECAP_DATA_ROOT", "/tmp/tc_data")
    return config.load(profile_path=os.path.join(CFG, prof))


# ---------------------------------------------------------------- profiles: GiB only, hardware only, science untouched
@pytest.mark.parametrize("prof", PROFILES)
def test_shipped_profiles_valid_gib_only(prof):
    S = _load(prof)
    for sec in ("resources", "quota"):
        assert not [k for k in (S.profile.get(sec) or {}) if k.endswith("_gb")]
    r = S.profile["resources"]
    if r.get("gpu_budget_gib"):
        assert float(r["gpu_budget_gib"]) <= float(r["gpu_slice_gib"]) - 0.5      # CUDA-context headroom


def test_science_hash_independent_of_profile():
    shas = {_load(p).science_sha() for p in PROFILES}
    assert shas == {"bbc732a035fdd62229f38c4aefc55ed5d8a2950abd6542a516722136a102a0a4"}


def test_profile_rejects_gb_keys_and_science_sections():
    warns = []
    errs = config.validate_profile({"resources": {"gpu_mem_budget_gb": 20}, "quota": {"data_gb": 100}}, warns)
    assert any("GiB" in e and "gpu_mem_budget_gib" in e for e in errs) and any("data_gib" in e for e in errs)
    errs = config.validate_profile({"lora": {"recipe": {"batch_size": 2}}, "resources": {}}, [])
    assert any("not allowed" in e for e in errs)                     # a profile can never carry scientific settings
    errs = config.validate_profile({"resources": {"gpu_slice_gib": 23.9, "gpu_budget_gib": 23.8}}, [])
    assert any("CUDA" in e for e in errs)


def test_quarter_card_numbers():
    assert abs(memory.RTX_PRO_6000_GIB - 95.59) < 0.01 and abs(memory.SHARD_GIB - 23.90) < 0.01
    assert abs(memory.GB_TO_GIB - 0.931) < 0.001
    for name, (b, tp) in memory.PROFILE_BUDGET_GIB.items():
        S = _load(f"machine_{name}.yaml")
        assert float(S.p("resources.gpu_budget_gib")) == b and int(S.p("resources.tensor_parallel")) == tp


# ---------------------------------------------------------------- pre-load check
class FakeCuda:
    def __init__(self, free, total):
        self.free, self.total, self.frac = free, total, None
        self.cuda = self

    def mem_get_info(self, dev=0):
        return int(self.free * 2**30), int(self.total * 2**30)

    def set_per_process_memory_fraction(self, f, dev=0):
        self.frac = f

    def get_device_name(self, dev=0):
        return "Fake RTX PRO 6000"


def test_preflight_requirement_exceeds_budget_names_profile():
    S = _load("machine_uit_24gb.yaml")
    with pytest.raises(memory.ResourceError) as e:
        memory.preflight(S, "vllm:reader_32b")
    assert "machine_large_gpu.yaml" in str(e.value) and "never reduced" in str(e.value)
    with pytest.raises(memory.ResourceError) as e:
        memory.preflight(_load("machine_large_gpu.yaml"), "vllm:judge")
    assert "machine_2x80gb.yaml" in str(e.value)
    assert memory.ResourceError.exit_code == 3


def test_preflight_free_memory_and_exact_fraction(monkeypatch):
    S = _load("machine_uit_24gb.yaml")
    fake = FakeCuda(free=20.0, total=95.59)
    monkeypatch.setattr(memory, "_torch_cuda", lambda: fake)
    with pytest.raises(memory.ResourceError) as e:
        memory.preflight(S, "embed:nv_embed")
    assert "visible free GPU memory 20.00 GiB" in str(e.value)
    fake.free = 90.0
    info = memory.preflight(S, "embed:nv_embed")
    assert fake.frac == pytest.approx(22.0 / 95.59) and info["memory_fraction"] == round(22.0 / 95.59, 4)
    info = memory.preflight(S, "vllm:reader_7b")
    assert info["vllm_gpu_memory_utilization"] == round(22.0 / 95.59, 4)
    assert memory.vllm_utilization(S, 79.25) == round(22.0 / 79.25, 4)


def test_cli_exit_code_3_on_resource_error(monkeypatch):
    from leap import cli, doctor
    def boom(*a, **k):
        raise memory.ResourceError("does not fit")
    monkeypatch.setattr(doctor, "report", boom)
    assert cli.main(["doctor"]) == 3


def test_vllm_generator_checks_before_importing_vllm(monkeypatch):
    import sys
    from leap.generation import VLLMGenerator
    monkeypatch.setitem(sys.modules, "vllm", None)                # vLLM not importable: the check must come first
    with pytest.raises(memory.ResourceError):
        VLLMGenerator(_load("machine_uit_24gb.yaml"), "reader_32b")


def test_resource_environment(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    env = memory.apply_resource_environment(_load("machine_uit_24gb.yaml"))
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and env["OMP_NUM_THREADS"] == "8"


# ---------------------------------------------------------------- C6 execution locks
def _fp(**kw):
    base = {k: None for k in GEN_LOCK_FIELDS}
    base.update(model="m", revision="r", dtype="bfloat16", tensor_parallel=1, max_num_seqs=256, gpu_name="A100",
                vllm="0.33.0", torch="2.14.0", cuda="13.0", transformers="5.20.2", adapter_mode="none")
    base.update(kw)
    return base


def test_exec_guard_lock_refuse_accept(tmp_path):
    g = ExecGuard(str(tmp_path), "read_reader_7b")
    s1 = g.check(_fp())
    assert g.check(_fp(profile="other", max_model_len=4096)) == s1          # recorded-only fields do not matter
    with pytest.raises(ExecMismatchError) as e:
        g.check(_fp(max_num_seqs=8))
    assert "max_num_seqs" in str(e.value)
    with pytest.raises(ExecMismatchError):
        g.check(_fp(gpu_name="RTX PRO 6000"))
    with pytest.raises(ExecMismatchError):
        g.check(None, source="cache hit")                                # pre-v0.4.0 record without fingerprint
    ga = ExecGuard(str(tmp_path), "read_reader_7b", accept_change=True)
    ga.check(_fp(max_num_seqs=8))
    lock = json.load(open(tmp_path / "EXEC_LOCK.json"))["read_reader_7b"]
    assert lock["history"][0]["accepted_change"]["max_num_seqs"] == [256, 8]
    assert ExecGuard(str(tmp_path), "q2d").check(_fp(max_num_seqs=8))   # stages are locked independently


class _Cache:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def put(self, k, r):
        self.d.setdefault(k, r)


def _gen(tmp, stage_dir, mns, cache):
    from leap.generation import VLLMGenerator
    g = object.__new__(VLLMGenerator)
    g.model_id, g.revision, g.cache = "m", "r", cache
    g.exec = _fp(max_num_seqs=mns)
    g.exec_sha = lock_sha(g.exec)
    g.guard = ExecGuard(stage_dir, "concepts")

    class LLM:
        n = 0

        def generate(self, prompts, sps, lora_request=None, use_tqdm=False):
            LLM.n += len(prompts)
            return [types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[types.SimpleNamespace(
                text="out:" + p, token_ids=[1], finish_reason="stop")]) for p in prompts]
    g.llm = LLM()
    return g


def test_generation_cache_never_mixes_profiles(tmp_path, monkeypatch):
    import sys
    sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    cache = _Cache()
    dec = {"temperature": 0.0, "max_tokens": 8}
    a = _gen(tmp_path, str(tmp_path / "runA"), 256, cache)
    r = a.generate(["p1", "p2"], dec)
    assert all(x["exec"]["max_num_seqs"] == 256 and not x["cached"] for x in r)
    assert all(x["cached"] for x in a.generate(["p1"], dec))              # same profile: cache reuse allowed
    b = _gen(tmp_path, str(tmp_path / "runB"), 8, cache)                  # new run, other profile, same cache
    with pytest.raises(ExecMismatchError):
        b.generate(["p1"], dec)
    a2 = _gen(tmp_path, str(tmp_path / "runA"), 8, cache)                 # resume run A under another profile
    with pytest.raises(ExecMismatchError):
        a2.generate(["p3"], dec)


def test_offload_import_carries_fingerprint(tmp_path):
    from leap.exchange import GenCache, export_jobs, gen_key, import_results
    from leap.common import write_jsonl, sha256_text
    d = str(tmp_path / "batch")
    m = {"id": "m", "revision": "r"}
    dec = {"temperature": 0.0, "max_tokens": 8}
    export_jobs(d, "read", [{"job_id": "j1", "prompt": "hello"}], m, dec)
    fp = _fp(max_num_seqs=64)
    write_jsonl(os.path.join(d, "results.jsonl"), [{"job_id": "j1", "prompt_sha256": sha256_text("hello"), "text": "x",
                                                     "model": "m", "revision": "r", "exec": fp, "exec_sha256": lock_sha(fp)}])
    import_results(d, str(tmp_path / "runs"))
    rec = GenCache(str(tmp_path / "runs"), "m").get(gen_key("hello", "m", "r", None, dec))
    assert rec["exec"]["max_num_seqs"] == 64 and rec["exec_sha256"] == lock_sha(fp)


def test_embedding_env_check():
    q = {"torch": "2.8.0+cu128", "cuda": "12.8", "transformers": "4.42.4", "compute_capability": "sm_86"}
    old = {"exec": {"torch": "2.2.0", "cuda": "12.1", "transformers": "4.42.4", "compute_capability": "sm_86"}}
    assert check_embedding_env({"exec": dict(q)}, q, "nv_embed")["status"] == "same_env"
    assert check_embedding_env(None, q, "nv_embed")["status"] == "accepted_unknown"
    with pytest.raises(ExecMismatchError):
        check_embedding_env(old, q, "nv_embed")
    rec = os.path.join(os.path.dirname(memory.__file__), "resources", "equivalence_embed442_v040.json")
    assert check_embedding_env(old, q, "nv_embed", rec)["status"] == "equivalence_record"
    with pytest.raises(ExecMismatchError):                               # record covers sm_86 only
        check_embedding_env(old, {**q, "compute_capability": "sm_120"}, "nv_embed", rec)
    with pytest.raises(ExecMismatchError):
        check_embedding_env(old, q, "medcpt", rec)


# ---------------------------------------------------------------- teacher engine from the profile + context routing
def test_teacher_engine_settings_from_profiles():
    from leap.teacher_gen import ENGINE, engine_settings
    e = engine_settings(_load("machine_2x80gb.yaml"))
    assert e["tensor_parallel_size"] == 2 and e["max_model_len"] == 131072 and e["max_num_seqs"] == 128
    L = _load("machine_large_gpu.yaml")
    e = engine_settings(L)
    assert e["tensor_parallel_size"] == 1 and e["max_model_len"] == int(L.p("resources.teacher_max_model_len"))
    hw = ("tensor_parallel_size", "max_model_len", "gpu_memory_utilization", "enable_flashinfer_autotune")
    assert {k: v for k, v in e.items() if k not in hw} == {k: v for k, v in ENGINE.items() if k not in hw}
    assert e["enable_flashinfer_autotune"] is False
    assert engine_settings(_load("machine_local.yaml"))["gpu_memory_utilization"] == 0.92     # frozen value


def test_teacher_context_preflight_routes_never_truncates(tmp_path):
    pytest.importorskip("pydantic")
    from leap import teacher_gen as TG
    from tests.test_v040_teacher import FakeLLM, FakeTok, fake_qtok
    S = copy.deepcopy(_load("machine_large_gpu.yaml"))
    S.profile["resources"]["teacher_max_model_len"] = 6000
    E = TG.TeacherEngine(S, cache_root=str(tmp_path), tokenizer=FakeTok(), query_tokenizer=fake_qtok, llm=FakeLLM())
    assert E.max_model_len == 6000
    with pytest.raises(memory.ResourceError) as e:
        E.gen([("x" * 100, "map", 1)])                # fake tokenizer: 1 char = 1 token; 100 + 1536 + 3000 + sep fits
        E.gen([("x" * 2000, "map", 1)])               # 2000 + 4536 > 6000 -> routed, no call made
    assert "machine_2x80gb.yaml" in str(e.value) and "never reduced" in str(e.value)
    assert TG.request_context(1000, "reduce") == 1000 + 2048 + 4 + 6000


def test_expandable_segments_never_reach_vllm(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:512")
    assert memory.vllm_spawn_environment() is not None
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    memory.vllm_spawn_environment()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ


def test_lora_resume_point_exactness(tmp_path):
    from leap.lora import resume_point
    d = tmp_path / "ck"
    for s in (62, 75):
        (d / f"checkpoint-{s}").mkdir(parents=True)
    # 491 examples, micro-batch 4 -> 123 micro-batches, grad_accum 2 -> 62 updates/epoch; mid-epoch resume inexact
    ch, info = resume_point(str(d), 491, 4, 2)
    assert ch == "checkpoint-62" and info["updates_per_epoch"] == 62 and not info["mid_epoch_resume_exact"]
    assert info["skipped_inexact_mid_epoch"] == ["checkpoint-75"]
    # divisible micro-batch count: the newest checkpoint resumes exactly
    ch, info = resume_point(str(d), 488, 4, 2)
    assert ch == "checkpoint-75" and info["mid_epoch_resume_exact"]
    assert resume_point(str(tmp_path / "none"), 491, 4, 2)[0] is None
    e = tmp_path / "ck2"
    (e / "checkpoint-75").mkdir(parents=True)
    assert resume_point(str(e), 491, 4, 2)[0] is None        # only an inexact mid-epoch checkpoint: restart
