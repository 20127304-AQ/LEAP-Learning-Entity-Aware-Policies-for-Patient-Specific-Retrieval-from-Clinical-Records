"""Research manifest + machine profile: load, expand, validate, export (resolved config + versions + input hashes).

Research manifest = every scientific setting (models + revisions, retrieval, temporal, prompts, LoRA, readers,
judge, statistics). Machine profile = paths, devices, resources only. The SAME functions are used locally and
under Slurm; nothing here reads a hard-coded path.
"""
from __future__ import annotations

import copy
import importlib.metadata as md
import os
import platform
import re
import shutil
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from . import LABEL, __version__, envcompat
from .common import TraceCapError, sha256_file, sha256_obj, utcnow, write_json

PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.join(PKG_ROOT, "resources")

ALLOWED = {
    "status": {"development", "frozen"},
    "precision.quantization": {"none", "non_protocol_int8", "non_protocol_nf4"},
    "precision.dtype": {"bfloat16"},
    "retrieval.single_component_normalization": {"minmax", "shift_min"},
    "retrieval.query_encoder_max_tokens": {64, 128, 192, 256, 512},
    "retrieval.tie_break": {"store_row"},
    "temporal.boundary_rules": {"explicit_v1", "legacy_preflight"},
    "temporal.mask_source": {"question_only"},
    "temporal.parser": {"operator_v2"},
    "query2doc.variant": {"v3_no_default_system", "v1_chat_fewshot", "v0_original_user_turn", "v2_raw_completion"},
    "query2doc.fallback": {"original_question"},
    "lora.budget.rule": {"epochs", "tokens", "legacy_step_cap"},
    "lora.adapter_save_dtype": {"float32", "bfloat16"},
    "teacher_overlap.action": {"exclude", "flag"},
    "chat_history.rule": {"earlier_content_questions", "none"},
    "chat_history.order": {"question_first"},
    "tables.table3_include_shared_lora": {"conditional", "yes", "no"},
    # v0.4.0: keys now read by the code are guarded at their only protocol value
    "retrieval.negative_scores": {"shift_by_min"},
    "retrieval.constant_component": {"zero"},
    "published_systems.hybrid_rag.qwen3_max_length": {8192},
}
QWEN3_QUERY_FORMAT = "Instruct: {task}\nQuery:{query}"
# Declarative manifest keys (v0.4.0): they DOCUMENT behaviour that the code implements as constants (location in the
# comment; tests/test_v040_cli_isolation.py::test_declarative_keys_match_code ties each value to the code). The
# validator refuses any other value, so the manifest can never claim a setting the code does not implement.
DECLARATIVE = {
    "datasets.forge.retrieval_metrics": ["recall@5", "complete@5", "mrr"],     # runs.METRICS
    "datasets.chat.retrieval_metrics": ["recall@5", "complete@5", "mrr"],      # runs.METRICS
    "datasets.ds.retrieval_metrics": ["hit@1", "mrr"],                         # runs.METRICS
    "splits.forge.file": "forge_split.json",                                   # importers.PRIVATE_MANIFESTS
    "splits.prompt_selection_patients_file": "prompt_selection_patients.json", # importers.prompt_selection
    "retrieval.chunking.max_tokens": 400,                                      # indexing.MAXT
    "retrieval.chunking.overlap": 50,                                          # indexing.OVL
    "retrieval.chunking.tokenizer": "ncbi/MedCPT-Article-Encoder",             # models.article_encoder (index chat-sections)
    "retrieval.chunking.chat_section_bounded": True,                           # indexing.build_chat_sections
    "retrieval.bm25.library": "bm25s",                                         # data.PatientBundle.bm25 / indexing.build_bm25
    "retrieval.depth": "full",                                                 # scoring.rank_channels (all eligible chunks)
    "retrieval.fused_tie_break": "question_rank_then_store_row",               # scoring.rank_channels
    "temporal.applied": "once_per_matched_chunk_before_channel_sort_and_fusion",  # scoring.rank_channels
    "temporal.use_policy_anchor_masks": False,                                 # pipeline.stage_retrieve (question mask only)
    "query2doc.generator": "policy_base",                                      # cli.cmd_q2d (_gen(..., "policy_base"))
    "policy.keyword_grounding": "verbatim_in_patient_record",                  # policy.RecordIndex
    "policy.duplicate_concepts": "drop_after_normalisation",                   # policy.concepts_from_output
    "policy.arms": ["original", "concept_only", "base_policy", "shared_lora", "patient_lora"],  # pipeline.SYSTEM_ARM
    "lora.recipe.holdout_seed": "42-<pid>",                                    # lora: random.Random(f"{seed}-{pid}")
    "teacher_overlap.ngram": 3,                                                # overlap.trigrams
    "evaluation.k": 5,                                                         # metrics.unit_metrics(k=5)
    "evaluation.bootstrap.unit": "patient",                                    # stats.bootstrap_ci (patient clusters)
    "evaluation.randomization.unit": "patient",                                # stats.signflip_test
    "evaluation.randomization.sides": "two",                                   # stats.signflip_test (p_two_sided)
    "splits.forge.frozen": True,                                               # importers.import_forge (splits.json)
    "splits.chat.frozen": False,                                               # importers.import_chat (split 'all')
    "splits.ds.frozen": False,                                                 # importers.import_ds (split 'all')
    "readers.models": ["reader_7b", "reader_32b"],                             # runs.READERS / cli read --reader
    "readers.decoding": "greedy",                                              # qa.reader_decoding (temperature 0)
    "query2doc.decoding": "greedy",                                            # pipeline.stage_q2d (temperature 0)
    "policy.decoding": "greedy",                                               # pipeline.stage_concepts/policies
    "published_systems.dr_ehr_large.temporal": "native_only",                  # published.stage_published (no boost)
    "published_systems.hybrid_rag.temporal": "native_only",                    # published.stage_published (no boost)
}
AUDIT_ONLY_Q2D = {"v0_original_user_turn", "v2_raw_completion"}
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def get(d: dict, dotted: str, default=None):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def set_dotted(d: dict, dotted: str, value) -> None:
    ks = dotted.split(".")
    cur = d
    for k in ks[:-1]:
        cur = cur.setdefault(k, {})
    cur[ks[-1]] = value


def _expand(obj, env: Dict[str, str], missing: List[str]):
    if isinstance(obj, dict):
        return {k: _expand(v, env, missing) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v, env, missing) for v in obj]
    if isinstance(obj, str):
        def rep(m):
            v = env.get(m.group(1))
            if v is None:
                missing.append(m.group(1))
                return m.group(0)
            return v
        return _VAR.sub(rep, obj)
    return obj


def default_manifest_path() -> str:
    for p in (envcompat.getenv("MANIFEST"),
              os.path.join(envcompat.getenv("PROJECT_ROOT", ""), "configs", "research_manifest.yaml"),
              os.path.join(os.getcwd(), "configs", "research_manifest.yaml")):
        if p and os.path.exists(p):
            return p
    raise TraceCapError("research manifest not found: pass --manifest or set LEAP_MANIFEST / LEAP_PROJECT_ROOT "
                        "(legacy TRACECAP_* accepted)")


def default_profile_path() -> str:
    for p in (envcompat.getenv("PROFILE"),
              os.path.join(envcompat.getenv("PROJECT_ROOT", ""), "configs", "machine_uit.yaml"),
              os.path.join(os.getcwd(), "configs", "machine_local.yaml")):
        if p and os.path.exists(p):
            return p
    raise TraceCapError("machine profile not found: pass --profile or set LEAP_PROFILE (legacy TRACECAP_PROFILE accepted)")


@dataclass
class Settings:
    manifest: dict
    profile: dict
    manifest_path: str
    profile_path: str
    overrides: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    # -------------------------------------------------------------- access
    def m(self, dotted: str, default=None):
        return get(self.manifest, dotted, default)

    def p(self, dotted: str, default=None):
        return get(self.profile, dotted, default)

    def path(self, key: str) -> str:
        if key == "hf_home" and envcompat.hf_home_override():   # LEAP_HF_HOME: path-only override (v0.5.0)
            return os.path.abspath(os.path.expanduser(envcompat.hf_home_override()))
        v = get(self.profile, f"paths.{key}")
        if not v or "${" in str(v):
            raise TraceCapError(f"machine profile path '{key}' is not set (value {v!r}); export the variables it uses")
        return os.path.abspath(os.path.expanduser(str(v)))

    def model(self, key: str) -> dict:
        m = get(self.manifest, f"models.{key}")
        if not m:
            raise TraceCapError(f"model '{key}' not defined in the research manifest")
        return m

    def resource_file(self, name: str) -> str:
        return os.path.join(RESOURCES, name)

    @property
    def manifest_sha(self) -> str:
        return sha256_obj(self.manifest)

    def science_sha(self) -> str:
        """Hash of scientific settings only (excludes free-text label/status bookkeeping)."""
        m = copy.deepcopy(self.manifest)
        for k in ("label", "status", "open_settings"):
            m.pop(k, None)
        return sha256_obj(m)

    # -------------------------------------------------------------- environment
    def apply_environment(self, offline: Optional[bool] = None) -> Dict[str, str]:
        """Point every cache / temp dir to the private data root and (by default) forbid network access."""
        env = {}
        for var, key in (("HF_HOME", "hf_home"), ("UV_CACHE_DIR", "uv_cache"), ("PIP_CACHE_DIR", "pip_cache"),
                         ("TMPDIR", "tmp")):
            try:
                env[var] = self.path(key)
            except TraceCapError:
                continue
            os.makedirs(env[var], exist_ok=True)
        off = self.p("offline", True) if offline is None else offline
        if off:
            env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        # v0.5.0 operational fix: vLLM puts its ZMQ IPC sockets in VLLM_RPC_BASE_PATH (default: TMPDIR = the profile's
        # tmp dir under the data root). Network file systems (e.g. a shared /data quota, Modal volumes) refuse unix
        # sockets ("ZMQError: Operation not supported"), so default to node-local /tmp. No effect on any output.
        if not os.environ.get("VLLM_RPC_BASE_PATH"):
            env["VLLM_RPC_BASE_PATH"] = "/tmp"
        os.environ.update(env)
        from .memory import apply_resource_environment   # expandable_segments / cpu_threads (before CUDA init)
        env.update(apply_resource_environment(self))
        return env


def load(manifest_path: Optional[str] = None, profile_path: Optional[str] = None,
         overrides: Optional[Dict[str, Any]] = None, require_paths: bool = False) -> Settings:
    mp = manifest_path or default_manifest_path()
    pp = profile_path or default_profile_path()
    with open(mp, encoding="utf-8") as f:
        man = yaml.safe_load(f)
    with open(pp, encoding="utf-8") as f:
        prof_raw = yaml.safe_load(f)
    missing: List[str] = []
    env_warn = envcompat.warn_conflicts(warn=False)  # LEAP_* wins, TRACECAP_* fallback (warned once by the CLI)
    prof = _expand(prof_raw, envcompat.effective_environ(), missing)   # fills ${TRACECAP_*} / ${LEAP_*} placeholders
    s = Settings(man, prof, os.path.abspath(mp), os.path.abspath(pp), dict(overrides or {}))
    s.warnings += env_warn
    for k, v in (overrides or {}).items():
        set_dotted(s.manifest, k, v)
        s.warnings.append(f"override {k}={v!r} (recorded in the resolved config)")
    errs, warns = validate(s.manifest, s.profile)
    s.warnings += warns
    if missing and require_paths:
        errs.append(f"machine profile uses unset environment variables: {sorted(set(missing))}")
    elif missing:
        s.warnings.append(f"unset environment variables in machine profile: {sorted(set(missing))}")
    if errs:
        raise TraceCapError("configuration invalid:\n  - " + "\n  - ".join(errs))
    return s


def validate(man: dict, prof: dict):
    errs, warns = [], []
    if man.get("manifest_version") != "tracecap-research-1":
        errs.append(f"unknown manifest_version {man.get('manifest_version')!r}")
    for dotted, allowed in ALLOWED.items():
        v = get(man, dotted)
        if v is not None and v not in allowed:
            errs.append(f"{dotted}={v!r} not in {sorted(allowed, key=str)}")
    if get(man, "temporal.factor_on") != 1.5 or get(man, "temporal.factor_off") != 1.0:
        errs.append("temporal factors are fixed: factor_on 1.5, factor_off 1.0")
    if get(man, "retrieval.rrf_k") != 60:
        errs.append("retrieval.rrf_k must be 60")
    hb = get(man, "retrieval.hybrid") or {}
    if (hb.get("bm25_weight"), hb.get("dense_weight")) != (0.5, 0.5):
        errs.append("Hybrid weights must be 0.5/0.5")
    for dotted, want in DECLARATIVE.items():
        v = get(man, dotted)
        if v is not None and v != want:
            errs.append(f"{dotted}={v!r}: declarative key, the code implements {want!r} (changing it needs a code change)")
    hr = get(man, "published_systems.hybrid_rag") or {}
    if hr and hr.get("qwen3_query_format") != QWEN3_QUERY_FORMAT:
        errs.append(f"published_systems.hybrid_rag.qwen3_query_format must be {QWEN3_QUERY_FORMAT!r} (Qwen3 model card)")
    if hr and (hr.get("rrf_k"), hr.get("first_stage_k")) != (60, 2000):
        errs.append("published_systems.hybrid_rag: rrf_k must be 60 and first_stage_k 2000")
    if get(man, "precision.quantization") not in (None, "none"):
        warns.append("NON-PROTOCOL: quantization enabled; every output will be labelled non-protocol")
    if get(man, "query2doc.variant") in AUDIT_ONLY_Q2D:
        warns.append("query2doc.variant is an audit-only format (v0 refuses on Qwen2.5-3B; v2 is raw completion)")
    fb = get(man, "retrieval.query_field_budget")
    if fb is not None:
        if not isinstance(fb, dict) or set(fb) - {"question", "history", "expansion"}:
            errs.append("retrieval.query_field_budget must be a mapping over question/history/expansion")
    rule = get(man, "lora.budget.rule")
    if rule == "tokens" and not get(man, "lora.budget.token_cap"):
        errs.append("lora.budget.rule=tokens requires lora.budget.token_cap")
    if rule == "legacy_step_cap" and not get(man, "lora.budget.step_cap"):
        errs.append("lora.budget.rule=legacy_step_cap requires lora.budget.step_cap")
    if rule == "epochs" and get(man, "lora.budget.step_cap"):
        warns.append("lora.budget.step_cap ignored with rule=epochs")
    for k, m in (man.get("models") or {}).items():
        if not m.get("revision"):
            warns.append(f"models.{k}: revision not pinned (resolved and locked by `leap models download`)")
    if man.get("status") == "frozen":
        if man.get("open_settings"):
            errs.append(f"status=frozen but open_settings remain: {man['open_settings']}")
        if any(not (m or {}).get("revision") for m in (man.get("models") or {}).values()):
            errs.append("status=frozen requires every model revision pinned")
    for dotted in man.get("open_settings") or []:
        if get(man, dotted) is None and dotted not in ("retrieval.query_field_budget",) and not dotted.startswith("splits."):
            errs.append(f"open setting {dotted} does not exist in the manifest")
    errs += validate_profile(prof, warns)
    return errs, warns


PROFILE_SECTIONS = {"profile", "paths", "resources", "slurm", "quota", "offline"}
RESOURCE_KEYS = {"gpu_request", "gpu_slice_gib", "gpu_budget_gib", "ram_budget_gib", "cpus_per_task", "cpu_threads",
                 "time_limit", "array_concurrency", "tensor_parallel", "vllm_max_num_seqs", "vllm_gpu_memory_utilization", "vllm_flashinfer_autotune",
                 "embed_batch_size", "expandable_segments", "enforce_memory_fraction", "teacher_tensor_parallel",
                 "teacher_max_model_len", "teacher_max_num_seqs", "teacher_route_to"}
QUOTA_KEYS = {"home_gib", "data_gib", "min_free_gib_before_download"}


def validate_profile(prof: dict, warns: List[str]) -> List[str]:
    """Machine profile = hardware only, GiB only (v0.4.0 Part C). Scientific settings can never come from a profile."""
    errs = []
    for k in prof:
        if k not in PROFILE_SECTIONS:
            errs.append(f"machine profile section {k!r} not allowed (hardware only: {sorted(PROFILE_SECTIONS)}); "
                        f"scientific settings live in the research manifest")
    for sec, allowed in (("resources", RESOURCE_KEYS), ("quota", QUOTA_KEYS)):
        for k in (prof.get(sec) or {}):
            if k.endswith("_gb"):
                errs.append(f"{sec}.{k}: v0.4.0 uses GiB (2^30 bytes) only; rename to {k[:-3]}_gib "
                            f"(1 GB = 0.931 GiB)")
            elif k not in allowed:
                errs.append(f"{sec}.{k}: unknown key (allowed: {sorted(allowed)})")
    r = prof.get("resources") or {}
    if r.get("cpus_per_task") and int(r["cpus_per_task"]) > 8:
        warns.append("cpus_per_task > 8 exceeds the UIT per-job limit")
    if r.get("ram_budget_gib") and float(r["ram_budget_gib"]) > 14.9:
        warns.append("ram_budget_gib > 14.9 GiB exceeds the UIT per-job limit of 16 GB")
    b, sl = r.get("gpu_budget_gib"), r.get("gpu_slice_gib")
    if b and sl and float(b) > float(sl) - 0.5:
        errs.append(f"resources.gpu_budget_gib {b} must leave >= 0.5 GiB of resources.gpu_slice_gib {sl} for the CUDA "
                    f"context (outside the allocator cap)")
    u = r.get("vllm_gpu_memory_utilization")
    if u is not None and not (0 < float(u) <= 0.95):
        errs.append("resources.vllm_gpu_memory_utilization must be in (0, 0.95]")
    return errs


# ------------------------------------------------------------------ provenance
SOFTWARE = ["numpy", "pandas", "pyarrow", "PyYAML", "bm25s", "scipy", "torch", "transformers", "peft", "accelerate",
            "vllm", "safetensors", "pylate", "sentence-transformers", "tokenizers"]


def software_versions() -> Dict[str, Optional[str]]:
    out = {"python": platform.python_version(), "leap": __version__, "tracecap": __version__,   # legacy key kept
           "platform": platform.platform()}
    for p in SOFTWARE:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def export_resolved(s: Settings, run_dir: str, stage: str, inputs: Optional[Dict[str, str]] = None,
                    extra: Optional[dict] = None) -> str:
    """Write <run_dir>/resolved_config.<stage>.json: resolved manifest + profile + versions + input hashes."""
    rec = {"label": LABEL, "stage": stage, "utc": utcnow(), "leap_version": __version__,
           "tracecap_version": __version__,                                  # legacy key kept for v0.4.0 readers
           "manifest_path": s.manifest_path, "manifest_file_sha256": sha256_file(s.manifest_path),
           "manifest_resolved_sha256": s.manifest_sha, "science_sha256": s.science_sha(),
           "profile_path": s.profile_path, "manifest": s.manifest, "profile": s.profile, "overrides": s.overrides,
           "warnings": s.warnings, "software": software_versions(), "inputs_sha256": inputs or {},
           "temporal_factor_on": s.m("temporal.factor_on"), "temporal_factor_off": s.m("temporal.factor_off"),
           "non_protocol": s.m("precision.quantization") not in (None, "none"),
           "argv": sys.argv, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), **(extra or {})}
    p = os.path.join(run_dir, f"resolved_config.{stage}.json")
    write_json(p, rec)
    return p


def disk_free_gib(path: str) -> Optional[float]:
    """Free disk space in GiB (2^30 bytes)."""
    p = path
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    try:
        return shutil.disk_usage(p or "/").free / 2**30
    except Exception:
        return None
