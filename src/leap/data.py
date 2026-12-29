"""Prepared-data access: per-patient bundles and canonical question records.

Layout under <datasets>/<dataset>/ (machine profile `paths.datasets`):
  bundle/<pid>/chunks.jsonl        chunk_id, pid, visit_order, date, datetime, chunk_index, num_tokens, text
                                   (+ Chat section-bounded: note_id, unit=[note_id, label, occ])
  bundle/<pid>/emb.npy             MedCPT-Article embeddings (n x 768, L2-normalised, float16)
  bundle/<pid>/emb_<encoder>.npy   other dense encoders (nv_embed, dr_ehr, qwen3_embedding)
  bundle/<pid>/bm25_index/         bm25s index over THIS patient's chunks only
  bundle/<pid>/links.parquet       structural + trajectory link table (temporal resolver input)
  questions.jsonl                  canonical question records (restricted text; see fixtures/ for the schema)
  splits.json                      {"dev": [pid...], "test": [pid...], "frozen": bool, ...}
For Chat the section-bounded bundle directory is `bundle_sections/` (chunks never span two sections).

Units: Forge = visit_order, DS = visit_order of the note (note_id kept as metadata), Chat = "note_id|label|occ".
Patient isolation is enforced: a bundle refuses chunks of another patient.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import cached_property
from typing import Dict, Iterable, List, Optional

import numpy as np

from .common import MissingInputError, TraceCapError, read_json, read_jsonl, sha256_file

DATASETS = ("forge", "chat", "ds")
UNIT_TYPE = {"forge": "visit", "chat": "section", "ds": "note"}
BUNDLE_DIR = {"forge": "bundle", "chat": "bundle_sections", "ds": "bundle"}
EMB_FILE = {"medcpt": "emb.npy"}


class PatientIsolationError(TraceCapError):
    pass


def unit_key(dataset: str, chunk: dict) -> str:
    if dataset == "chat":
        u = chunk.get("unit")
        if not (isinstance(u, (list, tuple)) and len(u) == 3):
            raise TraceCapError(f"Chat chunk {chunk.get('chunk_id')} has no single section unit (section-bounded "
                                f"index required)")
        return f"{u[0]}|{u[1]}|{int(u[2])}"
    return str(int(chunk["visit_order"]))


class PatientBundle:
    def __init__(self, root: str, dataset: str, pid: str):
        self.dataset, self.pid = dataset, str(pid)
        self.dir = os.path.join(root, dataset, BUNDLE_DIR[dataset], self.pid)
        if not os.path.isdir(self.dir):
            raise MissingInputError(f"bundle not found: {self.dir}")
        self.chunks = read_jsonl(os.path.join(self.dir, "chunks.jsonl"))
        if not self.chunks:
            raise MissingInputError(f"empty bundle: {self.dir}")
        for c in self.chunks:
            if str(c["pid"]) != self.pid:
                raise PatientIsolationError(f"chunk {c['chunk_id']} belongs to {c['pid']}, not {self.pid}")
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        if len(set(self.chunk_ids)) != len(self.chunk_ids):
            raise TraceCapError(f"duplicate chunk ids in {self.dir}")
        self.rows = np.arange(len(self.chunks), dtype=np.int64)       # stable tie key = store row
        self.row_of = {c: i for i, c in enumerate(self.chunk_ids)}
        self.units = [unit_key(dataset, c) for c in self.chunks]
        self.unit_of = dict(zip(self.chunk_ids, self.units))
        self.dates = np.array([str(c.get("date") or "")[:10] for c in self.chunks])
        self._bm25 = None
        self._emb: Dict[str, np.ndarray] = {}
        self.synthetic = os.path.exists(os.path.join(self.dir, "SYNTHETIC"))

    # -------------------------------------------------------------- provenance
    @cached_property
    def snapshot_sha(self) -> str:
        """Hash of the eligible record snapshot (chunks.jsonl) — keys adapters, caches and teacher outputs."""
        return sha256_file(os.path.join(self.dir, "chunks.jsonl"))

    @cached_property
    def links(self):
        p = os.path.join(self.dir, "links.parquet")
        if not os.path.exists(p):
            return None
        import pandas as pd
        df = pd.read_parquet(p)
        if set(df["pid"].astype(str)) != {self.pid}:
            raise PatientIsolationError(f"links.parquet of {self.pid} is not patient-scoped")
        return df

    # -------------------------------------------------------------- BM25 (bm25s; identical calls to the frozen store)
    @property
    def bm25(self):
        if self._bm25 is None:
            import bm25s
            p = os.path.join(self.dir, "bm25_index")
            if not os.path.isdir(p):
                raise MissingInputError(f"BM25 index missing: {p} (run `leap index build`)")
            self._bm25 = bm25s.BM25.load(p, load_corpus=False)
            n = getattr(self._bm25, "scores", {}).get("num_docs") if isinstance(getattr(self._bm25, "scores", None), dict) else None
            if n is not None and int(n) != len(self.chunks):
                raise TraceCapError(f"BM25 index of {self.pid} has {n} docs, chunks.jsonl has {len(self.chunks)}")
        return self._bm25

    def bm25_scores(self, query: str, stopwords: str = "en") -> np.ndarray:
        import bm25s
        toks = bm25s.tokenize([query], stopwords=stopwords, return_ids=False, show_progress=False)
        toks = list(toks[0]) if toks else []
        ids = self.bm25.get_tokens_ids(toks)
        if not ids:
            return np.zeros(len(self.chunks), dtype=np.float64)
        return np.asarray(self.bm25.get_scores_from_ids(ids), dtype=np.float64)

    # -------------------------------------------------------------- dense
    def embeddings(self, encoder: str = "medcpt") -> np.ndarray:
        if encoder not in self._emb:
            p = os.path.join(self.dir, EMB_FILE.get(encoder, f"emb_{encoder}.npy"))
            if not os.path.exists(p):
                raise MissingInputError(f"embeddings for {encoder} missing: {p} (run `leap index embed`)")
            e = np.load(p).astype(np.float32)
            if e.shape[0] != len(self.chunks):
                raise TraceCapError(f"{p}: {e.shape[0]} rows != {len(self.chunks)} chunks")
            self._emb[encoder] = e
        return self._emb[encoder]

    def embedding_identity(self, encoder: str = "medcpt") -> Optional[str]:
        """sha256 of the passage-embedding file actually used (None if absent). Enters the score-cache identity so a
        rebuilt or re-embedded index (other model revision / max_length) can never silently reuse an old cache."""
        key = f"_embid_{encoder}"
        if key not in self.__dict__:
            p = os.path.join(self.dir, EMB_FILE.get(encoder, f"emb_{encoder}.npy"))
            self.__dict__[key] = sha256_file(p) if os.path.exists(p) else None
        return self.__dict__[key]

    def embedding_meta(self, encoder: str = "medcpt") -> Optional[dict]:
        """emb_<name>.json written by `leap index embed` (v0.4.0: includes the execution fingerprint `exec`);
        None for archived embeddings without a metadata file."""
        p = os.path.join(self.dir, EMB_FILE.get(encoder, f"emb_{encoder}.npy"))[:-4] + ".json"
        if not os.path.exists(p):
            return None
        import json as _json
        with open(p, encoding="utf-8") as f:
            return _json.load(f)

    def bm25_identity(self) -> Optional[str]:
        """sha256 over the BM25 index files (None if absent); enters the score-cache identity (v0.4.0)."""
        if "_bm25id" not in self.__dict__:
            d = os.path.join(self.dir, "bm25_index")
            fs = sorted(os.listdir(d)) if os.path.isdir(d) else []
            parts = "|".join(f"{f}:{sha256_file(os.path.join(d, f))}" for f in fs)
            self.__dict__["_bm25id"] = hashlib.sha256(parts.encode()).hexdigest() if fs else None
        return self.__dict__["_bm25id"]

    def dense_scores(self, qvec: np.ndarray, encoder: str = "medcpt") -> np.ndarray:
        return (self.embeddings(encoder) @ np.asarray(qvec, dtype=np.float32)).astype(np.float64)

    def eligible(self, cutoff: Optional[str]) -> np.ndarray:
        """Information cutoff (ISO date, inclusive). None -> all chunks eligible (no dataset has per-question
        cutoffs; one snapshot per patient). Chunks without a date are kept only when no cutoff is set."""
        if not cutoff:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([bool(d) and d <= str(cutoff)[:10] for d in self.dates], dtype=bool)


# ------------------------------------------------------------------ questions
REQUIRED_Q = ("qid", "pid", "dataset", "question")


def load_questions(datasets_root: str, dataset: str, split: Optional[str] = None, pids: Optional[Iterable[str]] = None,
                   qids: Optional[Iterable[str]] = None, limit: Optional[int] = None) -> List[dict]:
    p = os.path.join(datasets_root, dataset, "questions.jsonl")
    if not os.path.exists(p):
        raise MissingInputError(f"questions file missing: {p} (see README_UIT.md, step 2)")
    rows = read_jsonl(p)
    for r in rows:
        for k in REQUIRED_Q:
            if k not in r:
                raise TraceCapError(f"{p}: record {r.get('qid')} lacks field {k}")
        if r["dataset"] != dataset:
            raise TraceCapError(f"{p}: record {r['qid']} has dataset {r['dataset']}")
    if split:
        rows = [r for r in rows if r.get("split") == split]
    if pids:
        ps = {str(x) for x in pids}
        rows = [r for r in rows if str(r["pid"]) in ps]
    if qids:
        qs = set(qids)
        rows = [r for r in rows if r["qid"] in qs]
    rows.sort(key=lambda r: (str(r["pid"]), r["qid"]))
    return rows[:limit] if limit else rows


def load_split(datasets_root: str, dataset: str) -> Optional[dict]:
    p = os.path.join(datasets_root, dataset, "splits.json")
    return read_json(p) if os.path.exists(p) else None


def list_patients(datasets_root: str, dataset: str) -> List[str]:
    d = os.path.join(datasets_root, dataset, BUNDLE_DIR[dataset])
    if not os.path.isdir(d):
        return []
    return sorted(p for p in os.listdir(d) if os.path.exists(os.path.join(d, p, "chunks.jsonl")))
