"""`leap doctor`: sanitized environment diagnostics (no patient data, no paths beyond the configured roots).

Reports: Python / uv / package versions, GPU name + free/total memory as seen by this job (respects
CUDA_VISIBLE_DEVICES and Slurm shard allocation), driver/CUDA, Slurm job context, disk free space + quota hints for the
configured roots, path permissions, offline settings, and (optionally) the synthetic test result.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from typing import Optional

from . import LABEL, __version__
from .config import disk_free_gib, software_versions


def _run(cmd, timeout=20) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return None


def gpu_info() -> dict:
    out = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "nvidia_smi": None, "torch": None}
    if shutil.which("nvidia-smi"):
        q = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                  "--format=csv,noheader"])
        out["nvidia_smi"] = q.splitlines() if q else None
        out["cuda_version_smi"] = next((l.split("CUDA Version:")[1].strip(" |") for l in (_run(["nvidia-smi"]) or "").splitlines()
                                        if "CUDA Version:" in l), None)
    try:
        import torch  # optional (GPU extras only)
        t = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda}
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            t.update({"device": torch.cuda.get_device_name(0), "free_gib": round(free / 2**30, 2),
                      "total_gib": round(total / 2**30, 2), "bf16": torch.cuda.is_bf16_supported()})
        out["torch"] = t
    except Exception as e:  # noqa: BLE001
        out["torch"] = f"not importable in this environment ({type(e).__name__})"
    return out


def slurm_info() -> dict:
    keys = ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_GPUS",
            "SLURM_JOB_PARTITION", "SLURM_STEP_GPUS")
    d = {k: os.environ.get(k) for k in keys if os.environ.get(k)}
    d["inside_slurm_job"] = "SLURM_JOB_ID" in os.environ
    d["sbatch_available"] = shutil.which("sbatch") is not None
    return d


def paths_info(S) -> dict:
    out = {}
    for k in ("datasets", "teacher", "adapters", "runs", "exchange", "hf_home", "tmp", "slurm_logs"):
        try:
            p = S.path(k)
        except Exception as e:  # noqa: BLE001
            out[k] = {"error": str(e)}
            continue
        ex = os.path.exists(p)
        out[k] = {"exists": ex, "writable": os.access(p if ex else os.path.dirname(p) or ".", os.W_OK),
                  "free_gib": disk_free_gib(p if ex else os.path.dirname(p) or ".")}
    q = _run(["quota", "-s"]) if shutil.which("quota") else None
    out["quota_command"] = q.splitlines()[-4:] if q else "quota command not available"
    return out


def report(S, synthetic_result: Optional[dict] = None) -> dict:
    return {"label": LABEL, "package_version": __version__, "python": sys.version.split()[0],
            "platform": platform.platform(), "uv": _run(["uv", "--version"]) if shutil.which("uv") else None,
            "software": software_versions(), "gpu": gpu_info(), "slurm": slurm_info(), "paths": paths_info(S),
            "offline": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME")},
            "manifest_status": S.m("status"), "open_settings": S.m("open_settings"),
            "manifest_sha256": S.manifest_sha, "synthetic_test": synthetic_result}


# ====================================================================== `leap doctor --gpu-test` (v0.4.0 Part C1f)
# SHIPPED SYNTHETIC text (invented; no patient data). Reference fingerprints were computed on Modal (A10G, sm_86) in
# the v0.4.0 environments; see resources/gpu_reference_v040.json and GPU_COMPATIBILITY.md.
GPU_TEST_PASSAGES = (
    "Synthetic visit 1: the patient reports intermittent chest pain on exertion; ECG shows no acute changes.",
    "Synthetic visit 2: metformin 500 mg twice daily was started for newly diagnosed type 2 diabetes mellitus.",
    "Synthetic visit 3: follow-up echocardiogram demonstrates a left ventricular ejection fraction of 55 percent.",
    "Synthetic visit 4: the patient was admitted with community-acquired pneumonia and treated with ceftriaxone.",
    "Synthetic visit 5: hemoglobin A1c decreased from 8.1 to 6.9 percent after three months of therapy.",
    "Synthetic visit 6: no known drug allergies; influenza vaccine administered in the left deltoid.",
)
GPU_TEST_QUERIES = ("When was metformin started for diabetes?", "What antibiotic was given for pneumonia?")
PROJ_DIM, PROJ_SEED = 256, 20261228
# Pass if cosine(projected test vector, projected reference) >= this for every text (bf16 kernels on another GPU
# architecture / library build). C1d measured OLD-vs-NEW environment cosine >= 0.9999 on real text.
GPU_TEST_MIN_COSINE = 0.999
ENV_MODELS = {"embed": ("nv_embed", "dr_ehr"), "train": ("qwen3",), "infer": ("medcpt",)}


def _project(E, dim: int = PROJ_DIM, seed: int = PROJ_SEED):
    """Seeded Gaussian random projection (Johnson-Lindenstrauss): preserves 1 - cosine to ~ +-12 % relative."""
    import numpy as np
    E = np.asarray(E, dtype=np.float64)
    R = np.random.default_rng(seed).standard_normal((E.shape[1], dim)) / np.sqrt(dim)
    P = E @ R
    return P / np.linalg.norm(P, axis=1, keepdims=True)


def _kernel_tests() -> dict:
    import torch
    import torch.nn.functional as F
    out = {}
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(1024, 1024, device="cuda", generator=g)
    b = torch.randn(1024, 1024, device="cuda", generator=g)
    ref = a.double() @ b.double()
    for dt in (torch.float32, torch.bfloat16):
        c = (a.to(dt) @ b.to(dt)).double()
        rel = float((c - ref).norm() / ref.norm())
        out[f"matmul_{str(dt).split('.')[-1]}_rel_err"] = rel
    q, k, v = (torch.randn(2, 8, 128, 64, device="cuda", generator=g, dtype=torch.bfloat16) for _ in range(3))
    s = F.scaled_dot_product_attention(q, k, v, is_causal=True).double()
    att = (q.double() @ k.double().transpose(-1, -2)) / 8.0
    att = att.masked_fill(torch.ones(128, 128, device="cuda", dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
    m = att @ v.double()
    out["sdpa_bf16_rel_err"] = float((s - m).norm() / m.norm())
    out["sdpa_backends"] = {"flash": torch.backends.cuda.flash_sdp_enabled(),
                            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                            "math": torch.backends.cuda.math_sdp_enabled()}
    # tiny forward + backward (random-init 2-layer transformer, no download)
    layer = torch.nn.TransformerEncoderLayer(256, 4, 512, batch_first=True, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(4, 32, 256, device="cuda", dtype=torch.bfloat16, generator=g, requires_grad=True)
    y = layer(x).float().pow(2).mean()
    y.backward()
    out["tiny_forward_backward_finite"] = bool(torch.isfinite(y).item() and torch.isfinite(x.grad).all().item())
    out["ok"] = (out["matmul_bfloat16_rel_err"] < 2e-2 and out["matmul_float32_rel_err"] < 1e-3
                 and out["sdpa_bf16_rel_err"] < 2e-2 and out["tiny_forward_backward_finite"])
    return out


def _encode(S, name: str):
    """(passages, queries) embeddings with the package encoders exactly as the pipeline loads them."""
    import numpy as np
    from . import encoders as E
    if name == "qwen3":
        enc = E.qwen3_embedder(S)
    else:
        enc = E.query_encoder(S, name)
    P = enc.passages(list(GPU_TEST_PASSAGES)) if hasattr(enc, "passages") else None
    if P is None and name == "medcpt":
        from .encoders import MedCPTArticleEncoder
        m = S.model("article_encoder")
        P = MedCPTArticleEncoder(m["id"], m.get("revision")).passages(list(GPU_TEST_PASSAGES)) \
            if hasattr(MedCPTArticleEncoder, "passages") else MedCPTArticleEncoder(m["id"], m.get("revision"))(list(GPU_TEST_PASSAGES))
    Q = enc.queries(list(GPU_TEST_QUERIES)) if hasattr(enc, "queries") else enc(list(GPU_TEST_QUERIES))
    del enc
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return np.asarray(P, dtype=np.float64), np.asarray(Q, dtype=np.float64)


def gpu_test(S, env: str, models: bool = True, write_reference: Optional[str] = None,
             reference: Optional[str] = None) -> dict:
    """GPU name, compute capability, arch-list match, CUDA / driver / torch / vLLM versions, matmul + SDPA kernels,
    tiny forward/backward, per-environment model fingerprints on SHIPPED SYNTHETIC text vs the reference
    (cosine >= GPU_TEST_MIN_COSINE, identical top-1 passage per query), and free memory vs the active profile."""
    import json as _json
    from .execfp import gpu_info as _gi, software
    from .memory import budget_gib, device_memory_gib, profile_name
    rep = {"label": LABEL, "env": env, "profile": profile_name(S), "software": software(), "gpu": _gi(), "ok": False}
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        rep["error"] = f"torch not importable ({type(e).__name__}): run inside the {env} environment"
        return rep
    rep["torch_cuda_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        rep["error"] = "no CUDA device visible (CUDA_VISIBLE_DEVICES / Slurm --gres)"
        return rep
    cc = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list()
    sm = f"sm_{cc[0]}{cc[1]}"
    rep["arch_list"] = arch
    rep["arch_match"] = sm in arch
    rep["arch_note"] = None if rep["arch_match"] else (
        f"{sm} kernels missing from this torch build ({arch}); install the v0.4.0 lockfile environment "
        f"(torch cu128 / cu130 builds contain sm_120)")
    dm = device_memory_gib()
    b = budget_gib(S)
    rep["memory"] = {"free_gib": round(dm[0], 2), "total_gib": round(dm[1], 2), "profile_budget_gib": b,
                     "free_covers_budget": (dm[0] >= b) if b else None}
    rep["kernels"] = _kernel_tests() if rep["arch_match"] else {"ok": False, "skipped": "arch mismatch"}
    fp = {}
    if models and rep["arch_match"]:
        refd = {}
        rp = reference or S.resource_file("gpu_reference_v040.json")
        if os.path.exists(rp):
            refd = _json.load(open(rp, encoding="utf-8")).get("models", {})
        import numpy as np
        for name in ENV_MODELS.get(env, ()):
            try:
                P, Q = _encode(S, name)
            except Exception as e:  # noqa: BLE001
                fp[name] = {"status": "skipped", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
                continue
            PP, PQ = _project(P), _project(Q)
            top1 = [int(i) for i in np.argmax(Q @ P.T, axis=1)]
            d = {"dim": int(P.shape[1]), "top1_passage_per_query": top1, "status": "computed"}
            if write_reference:
                d["proj_passages"] = np.round(PP, 6).tolist()
                d["proj_queries"] = np.round(PQ, 6).tolist()
            r = refd.get(name)
            if r:
                cp = (PP * np.asarray(r["proj_passages"])).sum(1)
                cq = (PQ * np.asarray(r["proj_queries"])).sum(1)
                d.update(min_cos_passages=float(cp.min()), min_cos_queries=float(cq.min()),
                         top1_equal=top1 == r["top1_passage_per_query"],
                         reference_env=r.get("env"), tolerance=GPU_TEST_MIN_COSINE)
                d["status"] = "pass" if (min(cp.min(), cq.min()) >= GPU_TEST_MIN_COSINE and d["top1_equal"]) else "FAIL"
            fp[name] = d
        if env == "infer":
            try:
                import vllm  # noqa: F401
                fp["vllm_import"] = {"status": "pass", "version": rep["software"].get("vllm")}
            except Exception as e:  # noqa: BLE001
                fp["vllm_import"] = {"status": "FAIL", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    rep["fingerprints"] = fp
    rep["ok"] = bool(rep["arch_match"] and rep["kernels"].get("ok")
                     and all(v.get("status") != "FAIL" for v in fp.values())
                     and rep["memory"]["free_covers_budget"] is not False)
    if write_reference:
        ref = {"label": LABEL, "note": "reference fingerprints on SHIPPED SYNTHETIC text (doctor.GPU_TEST_*); 256-d "
                                       "seeded random projections of L2-normalised embeddings",
               "proj_dim": PROJ_DIM, "proj_seed": PROJ_SEED, "env": {**rep["software"], **rep["gpu"]},
               "models": {k: {**v, "env": {**rep["software"], **rep["gpu"]}} for k, v in fp.items()
                          if v.get("status") in ("computed", "pass", "FAIL") and "proj_passages" in v}}
        old = {}
        if os.path.exists(write_reference):
            old = _json.load(open(write_reference, encoding="utf-8")).get("models", {})
        ref["models"] = {**old, **ref["models"]}
        with open(write_reference, "w", encoding="utf-8") as f:
            _json.dump(ref, f, indent=1)
        for v in fp.values():
            v.pop("proj_passages", None); v.pop("proj_queries", None)
    return rep
