"""Adapter provenance: every adapter directory carries tracecap_adapter.json and is verified before use.

<adapters>/<dataset>/<split>/<pid>/
   adapter_model.safetensors     LoRA weights only (no tokenizer, no base weights)
   adapter_config.json
   tracecap_adapter.json          {scope: patient|shared, pid, dataset, split, snapshot_sha256, teacher_sha256,
                                   recipe_sha256, base_model, base_revision, adapter_sha256, training: {...}}
<adapters>/<dataset>/shared/<name>/ for shared adapters (scope=shared, train_pids/val_pids/fold).
verify_adapter() raises AdapterMismatchError on ANY mismatch (wrong patient, dataset, split, record snapshot,
teacher outputs, recipe, base revision or modified weights). A missing adapter is reported, never replaced by the
base model under the patient-adapter label.
"""
from __future__ import annotations

import os
from typing import Optional

from .common import AdapterMismatchError, MissingInputError, read_json, sha256_file, write_json

META = "tracecap_adapter.json"
WEIGHTS = "adapter_model.safetensors"


def adapter_dir(root: str, dataset: str, split: str, pid: str) -> str:
    return os.path.join(root, dataset, split, str(pid))


def shared_adapter_dir(root: str, dataset: str, name: str) -> str:
    return os.path.join(root, dataset, "shared", name)


def write_meta(d: str, meta: dict) -> dict:
    w = os.path.join(d, WEIGHTS)
    meta = {**meta, "adapter_sha256": sha256_file(w), "adapter_bytes": os.path.getsize(w)}
    write_json(os.path.join(d, META), meta)
    return meta


def verify_adapter(d: str, *, scope: str, dataset: str, pid: Optional[str] = None, split: Optional[str] = None,
                   snapshot_sha256: Optional[str] = None, teacher_sha256: Optional[str] = None,
                   recipe_sha256: Optional[str] = None, base_revision: Optional[str] = None,
                   check_weights: bool = True) -> dict:
    mp = os.path.join(d, META)
    if not os.path.exists(mp) or not os.path.exists(os.path.join(d, WEIGHTS)):
        raise MissingInputError(f"no verified adapter at {d}")
    m = read_json(mp)
    want = {"scope": scope, "dataset": dataset, "pid": None if pid is None else str(pid), "split": split,
            "snapshot_sha256": snapshot_sha256, "teacher_sha256": teacher_sha256, "recipe_sha256": recipe_sha256,
            "base_revision": base_revision}
    bad = {k: (m.get(k), v) for k, v in want.items() if v is not None and str(m.get(k)) != str(v)}
    if bad:
        raise AdapterMismatchError(f"adapter {d} rejected: " + "; ".join(f"{k}: adapter={a!r} expected={b!r}"
                                                                         for k, (a, b) in bad.items()))
    if check_weights and sha256_file(os.path.join(d, WEIGHTS)) != m.get("adapter_sha256"):
        raise AdapterMismatchError(f"adapter {d} rejected: weights modified after training (sha mismatch)")
    return m


def storage_estimate(n_adapters: int, bytes_per_adapter: int, quota_gib: float = 93.1) -> dict:
    tot = n_adapters * bytes_per_adapter
    return {"n_adapters": n_adapters, "bytes_per_adapter": bytes_per_adapter, "total_gib": round(tot / 2**30, 2),
            "quota_gib": quota_gib, "fits": tot / 2**30 < quota_gib}


def lora_param_count(hidden: int, intermediate: int, kv_dim: int, n_layers: int, r: int,
                     modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")) -> int:
    shape = {"q_proj": (hidden, hidden), "k_proj": (hidden, kv_dim), "v_proj": (hidden, kv_dim), "o_proj": (hidden, hidden),
             "gate_proj": (hidden, intermediate), "up_proj": (hidden, intermediate), "down_proj": (intermediate, hidden)}
    return n_layers * sum(r * (a + b) for a, b in (shape[m] for m in modules))
