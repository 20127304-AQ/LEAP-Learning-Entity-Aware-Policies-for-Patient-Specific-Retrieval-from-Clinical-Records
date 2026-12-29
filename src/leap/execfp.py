"""Execution fingerprints and per-run execution locks (v0.4.0 Part C6).

Hardware-only settings stay OUT of the science hash, but they can change generated text (batch composition,
tensor-parallel reductions, kernels) and embedding values (kernels, library versions). Therefore:

* every generative or embedding output records an EXECUTION FINGERPRINT (`fingerprint()`): GPU model + compute
  capability, tensor parallel, max_num_seqs, max_model_len, dtype, batch size, vLLM / torch / CUDA / transformers
  versions, profile name and budget;
* generative stages (teacher, q2d, concepts, policies, reader, judge) LOCK the output-affecting subset
  (`GEN_LOCK_FIELDS`) per run + stage in `<run>/<dataset>/EXEC_LOCK.json` (teacher: `<out>/EXEC_LOCK.json`). Resuming
  or reusing a generation-cache entry made under a different locked fingerprint is REFUSED (ExecMismatchError, exit
  2) instead of mixing outputs. `--accept-exec-change` records an explicit, logged exception (documented use: none in
  the paper protocol; one table = one profile);
* passage embeddings (`emb_<name>.json`) carry `exec` with the software/hardware identity (`EMB_LOCK_FIELDS`); a dense
  retrieval whose query encoder runs in a different identity than the document embeddings is refused unless an
  equivalence record covering both identities is given (`--accept-cross-env FILE`, format in GPU_COMPATIBILITY.md;
  the shipped v0.4.0 record covers torch 2.2.0/cu121 vs 2.8.0+cu128 on A10G, evidence/c1_equivalence.json).
Archived embeddings without `exec` (v0.3.0 / original preprocessing) are accepted and reported as `unknown`.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Dict, Optional

from .common import TraceCapError, sha256_obj, utcnow, write_json

GEN_LOCK_FIELDS = ("model", "revision", "adapter_mode", "dtype", "tensor_parallel", "max_num_seqs", "flashinfer_autotune",
                   "gpu_name", "vllm", "torch", "cuda", "transformers")
EMB_LOCK_FIELDS = ("encoder", "revision", "dtype", "torch", "cuda", "transformers", "compute_capability",
                   "embed_batch_size")
ENV_IDENTITY_FIELDS = ("torch", "cuda", "transformers", "compute_capability")


class ExecMismatchError(TraceCapError):
    """Output-affecting execution settings differ from the run's lock (refused; never mixed)."""


def _ver(p: str) -> Optional[str]:
    try:
        import importlib.metadata as md
        return md.version(p)
    except Exception:  # noqa: BLE001
        return None


def gpu_info() -> Dict[str, object]:
    d: Dict[str, object] = {"gpu_name": None, "compute_capability": None, "n_visible_gpus": 0, "driver": None}
    try:
        import torch
        if torch.cuda.is_available():
            d["n_visible_gpus"] = torch.cuda.device_count()
            d["gpu_name"] = torch.cuda.get_device_name(0)
            cc = torch.cuda.get_device_capability(0)
            d["compute_capability"] = f"sm_{cc[0]}{cc[1]}"
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        d["driver"] = out[0] if out else None
    except Exception:  # noqa: BLE001
        pass
    return d


def software() -> Dict[str, Optional[str]]:
    d = {"torch": _ver("torch"), "transformers": _ver("transformers"), "vllm": _ver("vllm"), "peft": _ver("peft"),
         "pylate": _ver("pylate"), "cuda": None}
    try:
        import torch
        d["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    return d


def fingerprint(S=None, kind: str = "generation", **settings) -> dict:
    """Full execution fingerprint (recorded in output metadata). `settings` = stage values such as model, revision,
    dtype, tensor_parallel, max_num_seqs, max_model_len, embed_batch_size, adapter_mode, encoder."""
    fp = {"kind": kind, **software(), **gpu_info()}
    if S is not None and hasattr(S, "p"):
        fp["profile"] = S.p("profile")
        fp["gpu_budget_gib"] = S.p("resources.gpu_budget_gib")
    fp.update({k: v for k, v in settings.items()})
    fp["utc"] = utcnow()
    return fp


def locked(fp: dict, fields) -> dict:
    return {k: fp.get(k) for k in fields}


def lock_sha(fp: dict, fields=GEN_LOCK_FIELDS) -> str:
    return sha256_obj(locked(fp, fields))


class ExecGuard:
    """Per run + stage lock of the output-affecting execution fields (generative stages)."""

    def __init__(self, lock_dir: str, stage: str, accept_change: bool = False):
        self.path = os.path.join(lock_dir, "EXEC_LOCK.json")
        self.stage, self.accept = stage, accept_change

    def _read(self) -> dict:
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def check(self, fp: Optional[dict], source: str = "engine") -> Optional[str]:
        """Compare `fp` with the lock (create the lock on first use). Records without a fingerprint (pre-v0.4.0 cache
        entries) are refused unless accept_change. Returns the lock sha."""
        locks = self._read()
        cur = locks.get(self.stage)
        if fp is None:
            if cur is None or self.accept:
                return cur["lock_sha256"] if cur else None
            raise ExecMismatchError(f"{self.stage}: a {source} record has no execution fingerprint (made before v0.4.0) "
                                    f"but the run is locked to {cur['locked']}; regenerate (--force) or pass "
                                    f"--accept-exec-change")
        want = locked(fp, GEN_LOCK_FIELDS)
        sha = sha256_obj(want)
        if cur is None:
            locks[self.stage] = {"locked": want, "lock_sha256": sha, "utc": utcnow(), "history": []}
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            write_json(self.path, locks)
            return sha
        if cur["lock_sha256"] == sha:
            return sha
        diff = {k: (cur["locked"].get(k), want.get(k)) for k in GEN_LOCK_FIELDS if cur["locked"].get(k) != want.get(k)}
        if not self.accept:
            raise ExecMismatchError(
                f"{self.stage}: execution settings differ from this run's lock ({self.path}) in {diff} "
                f"[{source}]. Outputs of different profiles are never mixed: resume on the locked profile, use a new "
                f"--run, or pass --accept-exec-change to record an explicit exception.")
        cur.setdefault("history", []).append({"utc": utcnow(), "accepted_change": diff, "source": source})
        write_json(self.path, locks)
        return cur["lock_sha256"]


# ------------------------------------------------------------------ embeddings across environments
def env_identity(fp: Optional[dict]) -> Optional[dict]:
    return None if not fp else {k: fp.get(k) for k in ENV_IDENTITY_FIELDS}


def _same_env(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ENV_IDENTITY_FIELDS)


def check_embedding_env(doc_meta: Optional[dict], query_fp: dict, encoder: str,
                        accept_file: Optional[str] = None) -> dict:
    """Doc embeddings (emb_<name>.json 'exec') vs the query encoder's current identity. Returns a log dict; raises
    ExecMismatchError when they differ and no matching equivalence record is supplied."""
    de = (doc_meta or {}).get("exec")
    q = env_identity(query_fp)
    if not de:
        return {"doc_env": "unknown (archived / pre-v0.4.0)", "query_env": q, "status": "accepted_unknown"}
    d = env_identity(de)
    if _same_env(d, q):
        return {"doc_env": d, "query_env": q, "status": "same_env"}
    if accept_file:
        rec = json.load(open(accept_file, encoding="utf-8"))
        envs = rec.get("envs") or []
        cover = lambda e: any(all(x.get(k) in (None, "*") or x.get(k) == e.get(k) for k in ENV_IDENTITY_FIELDS)
                              for x in envs)
        if rec.get("verdict") == "equivalent" and encoder in rec.get("encoders", []) and cover(d) and cover(q):
            return {"doc_env": d, "query_env": q, "status": "equivalence_record", "record": os.path.basename(accept_file)}
        raise ExecMismatchError(f"{accept_file} does not cover encoder {encoder} with doc env {d} and query env {q}")
    raise ExecMismatchError(
        f"{encoder}: document embeddings were made in {d} but the query encoder runs in {q}. Embeddings may cross "
        f"environments only with a recorded equivalence check (--accept-cross-env FILE, see GPU_COMPATIBILITY.md); "
        f"otherwise re-embed the documents here (`index embed --force`) or compute every query variant where the "
        f"documents were embedded.")
