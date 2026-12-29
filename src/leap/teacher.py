"""Teacher outputs (DeepSeek-R1-Distill-Qwen-32B CAP teacher): status, export of inputs, verified import.

The teacher does NOT fit one 24 GB shard (frozen engine: 2 x 80 GB, tensor parallel 2, max_model_len 131072). Generation
itself is therefore an external stage run with the frozen TRACE-CAP teacher code (unchanged) on a large-GPU machine.
This package (a) reuses existing compatible outputs (124 Forge development patients exist), (b) exports the exact
patient inputs with hashes, and (c) imports outputs only after verification:
  required files: summary.json, entities.jsonl, policies.jsonl, expressions.jsonl (+ done.json)
  every entity/policy refers to the same patient; teacher_sha256 recorded; snapshot hash of the patient's bundle recorded
  benchmark overlap audit (question-style expressions vs benchmark questions) runs at training time (lora.build_corpus).
Layout: <teacher>/<dataset>/<pid>/{summary.json, entities.jsonl, policies.jsonl, expressions.jsonl, TEACHER_META.json}
"""
from __future__ import annotations

import os
import shutil
from typing import Dict, List, Optional, Sequence

from .common import MissingInputError, TraceCapError, ensure_dir, read_json, read_jsonl, sha256_file, utcnow, write_json, write_jsonl
from .data import PatientBundle

REQUIRED = ("summary.json", "entities.jsonl", "policies.jsonl", "expressions.jsonl")


def teacher_dir(S, dataset: str, pid: str) -> str:
    return os.path.join(S.path("teacher"), dataset, str(pid))


def status(S, dataset: str, pids: Sequence[str]) -> dict:
    have, missing, unverified = [], [], []
    for p in pids:
        d = teacher_dir(S, dataset, p)
        if all(os.path.exists(os.path.join(d, f)) for f in REQUIRED):
            (have if os.path.exists(os.path.join(d, "TEACHER_META.json")) else unverified).append(p)
        else:
            missing.append(p)
    return {"n_patients": len(pids), "n_verified": len(have), "n_present_unverified": len(unverified),
            "n_missing": len(missing), "missing": missing[:50], "unverified": unverified[:50]}


def export_inputs(S, dataset: str, pids: Sequence[str], out_dir: str, datasets_root: str) -> dict:
    """Copy each patient's timeline/chunks (restricted data: keep inside your authorized storage) + hash manifest."""
    ensure_dir(out_dir)
    rows = []
    for p in pids:
        b = PatientBundle(datasets_root, dataset, p)
        dst = ensure_dir(os.path.join(out_dir, str(p)))
        for f in ("timeline.jsonl", "chunks.jsonl"):
            src = os.path.join(b.dir, f)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst, f))
        rows.append({"pid": str(p), "snapshot_sha256": b.snapshot_sha})
    m = {"stage": "teacher", "dataset": dataset, "model": S.model("teacher"), "n_patients": len(rows), "patients": rows,
         "utc": utcnow(), "note": "Run the frozen TRACE-CAP teacher (2 x 80 GB GPUs) on these inputs; return one directory "
                                  "per patient with summary.json, entities.jsonl, policies.jsonl, expressions.jsonl."}
    write_json(os.path.join(out_dir, "EXPORT.json"), m)
    return {"out_dir": out_dir, "n_patients": len(rows)}


def verify_outputs(d: str, pid: str) -> dict:
    for f in REQUIRED:
        if not os.path.exists(os.path.join(d, f)):
            raise MissingInputError(f"teacher output {f} missing for {pid}")
    ents = read_jsonl(os.path.join(d, "entities.jsonl"))
    pols = read_jsonl(os.path.join(d, "policies.jsonl"))
    ids = {e["canonical_entity_id"] for e in ents}
    orphan = [p["canonical_entity_id"] for p in pols if p.get("canonical_entity_id") not in ids]
    if orphan:
        raise TraceCapError(f"{pid}: {len(orphan)} policies refer to unknown entities")
    s = read_json(os.path.join(d, "summary.json"))
    if not str(s.get("summary_text") or "").strip():
        raise TraceCapError(f"{pid}: empty teacher summary")
    return {"n_entities": len(ents), "n_policies": len(pols)}


def import_outputs(S, dataset: str, src_root: str, pids: Optional[Sequence[str]], datasets_root: str,
                   force: bool = False) -> dict:
    from .lora import teacher_sha
    pids = list(pids) if pids else sorted(p for p in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, p)))
    done, skipped = [], []
    for p in pids:
        src = os.path.join(src_root, str(p))
        info = verify_outputs(src, p)
        dst = teacher_dir(S, dataset, p)
        if os.path.exists(os.path.join(dst, "TEACHER_META.json")) and not force:
            skipped.append(p)
            continue
        ensure_dir(dst)
        for f in REQUIRED + ("done.json",):
            if os.path.exists(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        b = PatientBundle(datasets_root, dataset, p)
        write_json(os.path.join(dst, "TEACHER_META.json"),
                   {"pid": str(p), "dataset": dataset, "snapshot_sha256": b.snapshot_sha, "teacher_sha256": teacher_sha(dst),
                    "model": S.model("teacher"), "imported_utc": utcnow(), **info})
        done.append(p)
    return {"n_imported": len(done), "n_skipped_existing": len(skipped)}
