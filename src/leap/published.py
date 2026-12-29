"""Published comparison systems (Table 1, native configurations only — no temporal multiplier, no LEAP parts).

dr_ehr_large : DR.EHR-large dense retrieval over the same chunks; query = original question (+ permitted Chat history);
               query prefix from the manifest; max_length 1024 is an ADAPTATION (model card 512).
hybrid_rag   : BM25 top-K  +  Qwen3-Embedding-8B top-K  -> RRF (k=60) over the union -> Reason-ModernColBERT rerank of
               the first `rerank_depth` candidates (default: all); candidates outside the reranked depth and chunks
               outside the union are appended in RRF / store-row order, so the FULL ranking is always recoverable.
               The reranked list is scored BEFORE any chronological reordering (readers reorder separately).
Both use the SAME information-cutoff eligibility as the LEAP systems (PatientBundle.eligible(question cutoff);
chunks after the cutoff are removed before ranking) — v0.4.0 fix; no dataset currently sets a per-question cutoff, so
rankings on the current data are unchanged.
Outputs: rankings/<system>__native__native.jsonl, same record schema as the LEAP systems (+ stage scores).
Passage embeddings: <bundle>/emb_dr_ehr.npy, emb_qwen3.npy (built by `leap index embed`).
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from .common import MissingInputError, TraceCapError, append_part, ensure_dir, read_merged, sha256_obj
from .data import PatientBundle
from .queries import compose

PUBLISHED = ("dr_ehr_large", "hybrid_rag")


def _order(scores: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.lexsort((rows, -scores))


class SyntheticColBERT:
    """Synthetic tests only: late-interaction max-sim over hashed word vectors."""
    synthetic = True

    def _tok(self, t):
        ws = re.findall(r"[a-z0-9]+", str(t).lower())[:128]
        v = np.zeros((max(len(ws), 1), 64), dtype=np.float32)
        for i, w in enumerate(ws):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[i, h % 64] = 1.0
        return v

    def scores(self, query: str, docs: Sequence[str]) -> np.ndarray:
        q = self._tok(query)
        return np.array([float((q @ self._tok(d).T).max(axis=1).sum()) for d in docs])


class PyLateColBERT:
    def __init__(self, model_id: str, revision: Optional[str], device: Optional[str] = None):
        from pylate import models
        self.model = models.ColBERT(model_name_or_path=model_id, revision=revision, device=device)

    def scores(self, query: str, docs: Sequence[str]) -> np.ndarray:
        from pylate import rank
        qe = self.model.encode([query], is_query=True)
        de = self.model.encode(list(docs), is_query=False)
        r = rank.rerank(documents_ids=[list(range(len(docs)))], queries_embeddings=qe, documents_embeddings=[de])[0]
        out = np.full(len(docs), -np.inf)
        for d in r:
            out[int(d["id"])] = float(d["score"])
        return out


def _query_text(S, q: dict) -> str:
    hist = [str(h) for h in (q.get("history") or [])] if q["dataset"] == "chat" and "retrieval" in S.m("chat_history.used_for") else []
    return compose(q["question"], hist)["dense_text"]


def rank_dr_ehr(S, b: PatientBundle, qtext: str, encoder, cutoff: Optional[str] = None) -> dict:
    if getattr(encoder, "synthetic", False):
        P = encoder([c["text"] for c in b.chunks])
    else:
        P = b.embeddings("dr_ehr")
    s = (P @ encoder([qtext])[0].astype(np.float32)).astype(np.float64)
    elig = b.eligible(cutoff)
    s = np.where(elig, s, -np.inf)
    o = _order(s, b.rows)
    o = o[elig[o]]
    return {"order": o, "scores": s, "stages": {"dense": [float(s[j]) for j in o]}}


def rank_hybrid_rag(S, b: PatientBundle, qtext: str, qwen3, colbert, cutoff: Optional[str] = None) -> dict:
    cfg = S.m("published_systems.hybrid_rag")
    K, k = int(cfg["first_stage_k"]), int(cfg["rrf_k"])
    elig = b.eligible(cutoff)
    n = len(b.chunks)
    bm = np.where(elig, b.bm25_scores(qtext, S.m("retrieval.bm25.stopwords", "en")), -np.inf)
    P = qwen3([c["text"] for c in b.chunks]) if getattr(qwen3, "synthetic", False) else b.embeddings("qwen3")
    qv = (qwen3([qtext])[0] if getattr(qwen3, "synthetic", False) else qwen3.queries([qtext])[0]).astype(np.float32)
    de = np.where(elig, (P @ qv).astype(np.float64), -np.inf)
    ob, od = _order(bm, b.rows)[: min(K, int(elig.sum()))], _order(de, b.rows)[: min(K, int(elig.sum()))]
    rrf = np.zeros(n)
    for o in (ob, od):
        for r, j in enumerate(o):
            rrf[j] += 1.0 / (k + r + 1)
    union = np.flatnonzero(rrf > 0)
    rrf_order = union[np.lexsort((b.rows[union], -rrf[union]))]
    depth = len(rrf_order) if cfg.get("rerank_depth", "all") == "all" else int(cfg["rerank_depth"])
    head = rrf_order[:depth]
    cs = colbert.scores(qtext, [b.chunks[j]["text"] for j in head]) if len(head) else np.array([])
    head_sorted = head[np.lexsort((np.arange(len(head)), -cs))] if len(head) else head
    rest = [j for j in rrf_order[depth:]]
    tail = [j for j in np.flatnonzero(elig) if rrf[j] == 0]          # outside union: store-row order
    order = np.array(list(head_sorted) + rest + tail, dtype=np.int64)
    cmap = dict(zip(head.tolist(), cs.tolist()))
    rb = {int(j): r + 1 for r, j in enumerate(ob)}
    rd = {int(j): r + 1 for r, j in enumerate(od)}
    return {"order": order, "scores": rrf, "stages": {"colbert": [cmap.get(int(j)) for j in order],
                                                       "rrf": [float(rrf[j]) for j in order],
                                                       "bm25": [None if not np.isfinite(bm[j]) else float(bm[j]) for j in order],
                                                       "qwen3": [None if not np.isfinite(de[j]) else float(de[j]) for j in order],
                                                       "bm25_rank": [rb.get(int(j)) for j in order],
                                                       "qwen3_rank": [rd.get(int(j)) for j in order],
                                                       "rrf_k": k, "first_stage_k": K,
                                                       "n_union": int(len(union)), "rerank_depth": depth}}


def stage_published(S, dataset: str, system: str, questions: Sequence[dict], out: str, datasets_root: str,
                    encoder=None, colbert=None, force: bool = False, part: Optional[str] = None,
                    accept_cross_env: Optional[str] = None) -> dict:
    if system not in PUBLISHED:
        raise ValueError(system)
    path = os.path.join(ensure_dir(os.path.join(out, "rankings")), f"{system}__native__native.jsonl")
    cfg_sha = sha256_obj({"cfg": S.m(f"published_systems.{system}"), "m": S.model("dr_ehr" if system == "dr_ehr_large" else "qwen3_embedding"),
                          "cb": S.model("colbert") if system == "hybrid_rag" else None})
    have = {r["qid"]: r.get("inputs_sha256") for r in read_merged(path)}
    st = {"n": 0, "n_skipped": 0}
    bundles: Dict[str, PatientBundle] = {}
    for q in questions:
        pid = str(q["pid"])
        if pid not in bundles:
            bundles = {pid: PatientBundle(datasets_root, dataset, pid)}
        b = bundles[pid]
        if b.synthetic != bool(getattr(encoder, "synthetic", False)):
            raise TraceCapError("synthetic encoders only with synthetic bundles (and vice versa)")
        if getattr(encoder, "exec", None) and pid not in st.setdefault("_env_checked", []):
            from .execfp import check_embedding_env
            en = "dr_ehr" if system == "dr_ehr_large" else "qwen3"
            s_ = check_embedding_env(b.embedding_meta(en), encoder.exec, en, accept_cross_env)["status"]
            st["_env_checked"].append(pid)
            st.setdefault("embedding_env", {})[s_] = st.get("embedding_env", {}).get(s_, 0) + 1
        qt = _query_text(S, q)
        cut = q.get("cutoff")
        emb_id = b.embedding_identity("dr_ehr" if system == "dr_ehr_large" else "qwen3")
        inp = sha256_obj({"q": qt, "snap": b.snapshot_sha, "cfg": cfg_sha, **({"cutoff": cut} if cut else {}),
                          "emb": emb_id})
        if have.get(q["qid"]) == inp and not force:
            st["n_skipped"] += 1
            continue
        try:
            r = (rank_dr_ehr(S, b, qt, encoder, cut) if system == "dr_ehr_large"
                 else rank_hybrid_rag(S, b, qt, encoder, colbert, cut))
        except MissingInputError as e:
            append_part(path, {"qid": q["qid"], "pid": pid, "system": system, "status": "MISSING_INPUT", "detail": str(e),
                               "inputs_sha256": None}, part)
            continue
        ids = [b.chunk_ids[j] for j in r["order"]]
        units = [b.unit_of[c] for c in ids]
        append_part(path, {"qid": q["qid"], "pid": pid, "system": system, "retriever": "native", "state": "native",
                            "factor": None, "temporal": "native_only", "status": "ok", "dataset": dataset,
                            "chunk_ranking": ids, "chunk_units": units, "unit_ranking": list(dict.fromkeys(units)),
                            "stage_scores": r["stages"], "full": True, "n_patient_chunks": len(b.chunk_ids),
                            "n_eligible": int(b.eligible(cut).sum()), "cutoff": cut,
                            "inputs_sha256": inp, "adaptation": (f"max_length {S.m('published_systems.dr_ehr_large.max_length')} (card 512)"
                                           if system == "dr_ehr_large" else None)},
                    part)
        st["n"] += 1
    st.pop("_env_checked", None)
    return st
