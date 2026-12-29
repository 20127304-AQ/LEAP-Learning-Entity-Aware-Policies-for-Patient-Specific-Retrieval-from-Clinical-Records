"""Generation cache + export/import of generation jobs (for stages that do not fit one 24 GB shard).

Generation cache key = sha256 of {serialized prompt, model id, model revision, adapter sha256 (or none), decoding
parameters (temperature, top_p, max_tokens, stop, seed, repetition_penalty)}. A prediction is reused ONLY on an exact
key match (identical serialized input + revision + deterministic decoding), so distinct rankings that pack to the
same prompt share one call, and nothing else does.

Export:  <exchange>/<stage>/<batch>/jobs.jsonl + EXPORT.json (counts, jobs sha256, model, revision, decoding)
Run:     `leap offload run --batch-dir ...` on any machine with enough GPU memory (or your own engine) writes
         results.jsonl: {job_id, prompt_sha256, text, n_prompt_tokens, n_output_tokens, finish_reason, model, revision}
         EXPORT.json may carry `prompt_format: token_ids_no_special` (teacher batches: the prompt is tokenized with
         add_special_tokens=False and passed as token ids, as in the frozen teacher engine) and `engine` (recommended
         vLLM engine arguments, e.g. tensor_parallel_size 2, max_model_len 131072, enable_prefix_caching).
Import:  verifies EXPORT.json hash, every job answered exactly once, prompt hashes, model and revision; then
         inserts into the generation cache. Any mismatch aborts the import (nothing is written).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

from . import LABEL, __version__
from .common import TraceCapError, append_jsonl, read_json, read_jsonl, sha256_file, sha256_obj, sha256_text, utcnow, \
    write_json, write_jsonl

DECODE_KEYS = ("temperature", "top_p", "max_tokens", "stop", "seed", "repetition_penalty")


def decode_params(d: dict) -> dict:
    out = {k: d.get(k) for k in DECODE_KEYS}
    if out["stop"] is not None:
        out["stop"] = list(out["stop"])
    return out


def gen_key(prompt: str, model_id: str, revision: Optional[str], adapter_sha: Optional[str], decoding: dict) -> str:
    return sha256_obj({"prompt_sha256": sha256_text(prompt), "model": model_id, "revision": revision,
                       "adapter_sha256": adapter_sha, "decoding": decode_params(decoding)})


class GenCache:
    """Append-only JSONL cache, one file per model id. Safe to share between array tasks (append + fsync)."""

    def __init__(self, root: str, model_id: str):
        self.path = os.path.join(root, "gencache", model_id.replace("/", "__") + ".jsonl")
        self._mem: Dict[str, dict] = {}
        self._loaded_size = -1

    def _load(self):
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        if size != self._loaded_size:
            self._mem = {r["key"]: r for r in read_jsonl(self.path)}
            self._loaded_size = size

    def get(self, key: str) -> Optional[dict]:
        self._load()
        return self._mem.get(key)

    def put(self, key: str, rec: dict) -> None:
        self._load()
        if key in self._mem:
            return
        row = {"key": key, **rec}
        append_jsonl(self.path, row)
        self._mem[key] = row


def export_jobs(out_dir: str, stage: str, jobs: List[dict], model: dict, decoding: dict,
                extra: Optional[dict] = None) -> dict:
    """jobs: [{job_id, prompt, meta}] -> jobs.jsonl + EXPORT.json."""
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise TraceCapError("duplicate job ids in export")
    rows = [{"job_id": j["job_id"], "prompt": j["prompt"], "prompt_sha256": sha256_text(j["prompt"]),
             "seed": j.get("seed"), "meta": j.get("meta", {})} for j in jobs]
    os.makedirs(out_dir, exist_ok=True)
    write_jsonl(os.path.join(out_dir, "jobs.jsonl"), rows)
    exp = {"label": LABEL, "version": __version__, "utc": utcnow(), "stage": stage, "n_jobs": len(rows),
           "jobs_sha256": sha256_file(os.path.join(out_dir, "jobs.jsonl")), "model": model["id"],
           "revision": model.get("revision"), "decoding": decode_params(decoding),
           "note": "Run with the exact model revision and decoding. Return results.jsonl in this directory.",
           **(extra or {})}
    write_json(os.path.join(out_dir, "EXPORT.json"), exp)
    return exp


def verify_and_load_results(batch_dir: str) -> List[dict]:
    exp = read_json(os.path.join(batch_dir, "EXPORT.json"))
    jp = os.path.join(batch_dir, "jobs.jsonl")
    if sha256_file(jp) != exp["jobs_sha256"]:
        raise TraceCapError("jobs.jsonl changed after export")
    jobs = {j["job_id"]: j for j in read_jsonl(jp)}
    rp = os.path.join(batch_dir, "results.jsonl")
    if not os.path.exists(rp):
        raise TraceCapError(f"no results.jsonl in {batch_dir}")
    res = read_jsonl(rp)
    seen = set()
    for r in res:
        j = jobs.get(r.get("job_id"))
        if j is None:
            raise TraceCapError(f"result for unknown job {r.get('job_id')}")
        if r["job_id"] in seen:
            raise TraceCapError(f"duplicate result for job {r['job_id']}")
        seen.add(r["job_id"])
        if r.get("prompt_sha256") != j["prompt_sha256"]:
            raise TraceCapError(f"prompt hash mismatch for job {r['job_id']}")
        if r.get("model") != exp["model"] or str(r.get("revision")) != str(exp["revision"]):
            raise TraceCapError(f"job {r['job_id']}: model/revision {r.get('model')}@{r.get('revision')} != "
                                f"{exp['model']}@{exp['revision']}")
    missing = set(jobs) - seen
    if missing:
        raise TraceCapError(f"{len(missing)} exported jobs have no result (e.g. {sorted(missing)[:3]})")
    return [{**r, "prompt": jobs[r["job_id"]]["prompt"], "meta": jobs[r["job_id"]].get("meta", {}),
             "seed": jobs[r["job_id"]].get("seed")} for r in res]


def import_results(batch_dir: str, cache_root: str) -> dict:
    exp = read_json(os.path.join(batch_dir, "EXPORT.json"))
    rows = verify_and_load_results(batch_dir)
    cache = GenCache(cache_root, exp["model"])
    for r in rows:
        dec = dict(exp["decoding"])
        if r.get("seed") is not None:
            dec["seed"] = r["seed"]
        key = gen_key(r["prompt"], exp["model"], exp["revision"], None, dec)
        cache.put(key, {"text": r["text"], "n_prompt_tokens": r.get("n_prompt_tokens"),
                        "n_output_tokens": r.get("n_output_tokens"), "finish_reason": r.get("finish_reason"),
                        "model": exp["model"], "revision": exp["revision"],
                        "exec": r.get("exec"), "exec_sha256": r.get("exec_sha256"),
                        "source": f"import:{exp['stage']}", "utc": utcnow()})
    rec = {"stage": exp["stage"], "n_imported": len(rows), "results_sha256": sha256_file(os.path.join(batch_dir, "results.jsonl"))}
    write_json(os.path.join(batch_dir, "IMPORTED.json"), {**rec, "utc": utcnow()})
    return rec
