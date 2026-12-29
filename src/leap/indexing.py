"""Index building: section-bounded Chat bundles, BM25 indexes, passage embeddings, Chat gold-section mapping.

Forge and DS: the validated processed bundles (chunks.jsonl, emb.npy = MedCPT-Article, bm25_index/, links.parquet)
are reused as-is (preferred; `leap data validate` checks hashes). Chat retrieval needs SECTION-BOUNDED chunks: a chunk
never spans two sections; section rank = rank of its best chunk. `build_chat_sections` derives them from the Chat
timeline (one row per note) with the label-independent segmentation of the preflight (ported verbatim below):
  L1 25 fixed top-level headers at line start ('Label:'); L2 the same labels not at line start split the enclosing L1
  section; text before the first header = '_preamble'. Unit = (note_id, canonical label, occurrence in note).
  Chunking: MedCPT-Article tokenizer offsets, <=400 tokens, 50 overlap, inside each unit only.
Gold mapping (`map_chat_gold`, preflight rule): see function docstring. Counts on the full data are expected to be
5,678 single / 2,136 multi / 214 partially mapped / 8 unresolved (checked by `leap data validate`).
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from .common import TraceCapError, ensure_dir, read_jsonl, sha256_file, utcnow, write_json, write_jsonl

TOP_HEADERS = ["Admission ID", "Chartdate", "Name", "Admission Date", "Date of Birth", "Service", "Attending",
               "Allergies", "Chief Complaint", "Major Surgical or Invasive Procedure", "History of Present Illness",
               "Past Medical History", "Social History", "Family History", "Physical Exam", "Pertinent Results",
               "Brief Hospital Course", "Medications on Admission", "Discharge Medications", "Discharge Disposition",
               "Facility", "Discharge Diagnosis", "Discharge Condition", "Discharge Instructions", "Followup Instructions"]
_ALT = "|".join(sorted((h.replace(" ", r"[ \t]+") for h in TOP_HEADERS), key=len, reverse=True))
HEADER_REGEX = r"(?m)^[ \t]*(" + _ALT + r")[ \t]*:"
SUB_REGEX = r"(?i)(?<![A-Za-z])(" + _ALT + r")[ \t]*:"
MAXT, OVL = 400, 50


def canon(h: str) -> str:
    return re.sub(r"\s+", " ", h).strip().lower()


def segment(text: str) -> List[dict]:
    """-> units {label, occ, start, end, level} covering text without overlap (label-independent)."""
    l1 = [(m.start(), canon(m.group(1))) for m in re.finditer(HEADER_REGEX, text)]
    l1_starts = {s for s, _ in l1}
    cuts = [(s, n, "L1") for s, n in l1]
    for m in re.finditer(SUB_REGEX, text):
        s = m.start(1)
        line_start = text.rfind("\n", 0, s) + 1
        if text[line_start:s].strip() == "":
            continue
        if s not in l1_starts and l1 and s > l1[0][0]:
            cuts.append((s, canon(m.group(1)), "L2"))
    cuts.sort()
    units = []
    if not cuts or cuts[0][0] > 0:
        e = cuts[0][0] if cuts else len(text)
        if text[:e].strip():
            units.append({"label": "_preamble", "start": 0, "end": e, "level": "L0"})
    for k, (s, n, lv) in enumerate(cuts):
        e = cuts[k + 1][0] if k + 1 < len(cuts) else len(text)
        units.append({"label": n, "start": s, "end": e, "level": lv})
    occ: Dict[str, int] = {}
    for u in units:
        u["occ"] = occ.get(u["label"], 0)
        occ[u["label"]] = u["occ"] + 1
    return units


def chunk_span(tokenizer, text: str, a: int, b: int, maxt: int = MAXT, ovl: int = OVL) -> List[dict]:
    sub = text[a:b]
    enc = tokenizer(sub, return_offsets_mapping=True, add_special_tokens=False, truncation=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    n = len(ids)
    out, start = [], 0
    while start < n:
        end = min(start + maxt, n)
        cs, ce = offs[start][0], offs[end - 1][1]
        out.append({"start_char": a + int(cs), "end_char": a + int(ce), "num_tokens": int(end - start)})
        if end == n:
            break
        start = end - ovl
    return out


def _dt(r: dict) -> Optional[str]:
    v = r.get("visit_datetime") or r.get("charttime") or r.get("datetime") or r.get("date")
    return None if v in (None, "", "nan") else str(v)


def build_bm25(d: str, texts: Sequence[str], stopwords: str = "en") -> None:
    import bm25s
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize(list(texts), stopwords=stopwords, show_progress=False), show_progress=False)
    bm.save(os.path.join(d, "bm25_index"))


def build_chat_sections(datasets_root: str, pid: str, tokenizer, article_encoder=None, force: bool = False) -> dict:
    """<root>/chat/bundle/<pid>/timeline.jsonl -> <root>/chat/bundle_sections/<pid>/ (chunks, units, emb, bm25, links)."""
    from .vendored.links import build_links
    src = os.path.join(datasets_root, "chat", "bundle", str(pid), "timeline.jsonl")
    d = os.path.join(datasets_root, "chat", "bundle_sections", str(pid))
    if os.path.exists(os.path.join(d, "store_meta.json")) and not force:
        m = json.load(open(os.path.join(d, "store_meta.json")))
        if m.get("timeline_sha256") == sha256_file(src):
            return {"pid": pid, "skipped": True, **{k: m[k] for k in ("n_units", "n_chunks")}}
    tl = sorted(read_jsonl(src), key=lambda r: int(r["visit_order"]))
    chunks, units = [], []
    for r in tl:
        t = str(r["text"])
        for u in segment(t):
            uid = [str(r["note_id"]), u["label"], u["occ"]]
            units.append({"unit": uid, "visit_order": int(r["visit_order"]), "start": u["start"], "end": u["end"],
                          "level": u["level"]})
            for k, c in enumerate(chunk_span(tokenizer, t, u["start"], u["end"])):
                dt = _dt(r)
                chunks.append({"chunk_id": f"{pid}_v{r['visit_order']}_s{len(units) - 1}_chunk{k}", "pid": str(pid),
                               "visit_order": int(r["visit_order"]), "date": dt[:10] if dt else None, "datetime": dt,
                               "note_id": str(r["note_id"]), "unit": uid, "unit_index": len(units) - 1,
                               "chunk_index": k, "text": t[c["start_char"]:c["end_char"]], **c})
    keys = [tuple(u["unit"]) for u in units]
    if len(set(keys)) != len(keys):
        raise TraceCapError(f"duplicate section unit ids for {pid}")
    bad = sum(1 for c in chunks if not (units[c["unit_index"]]["start"] <= c["start_char"] and
                                         c["end_char"] <= units[c["unit_index"]]["end"]))
    if bad:
        raise TraceCapError(f"{bad} chunks span two sections for {pid}")
    ensure_dir(d)
    write_jsonl(os.path.join(d, "chunks.jsonl"), chunks)
    write_json(os.path.join(d, "units.json"), units)
    build_bm25(d, [c["text"] for c in chunks])
    raw = [{**c, "subject_id": pid, "charttime": c["datetime"], "note_seq": int(c["visit_order"])} for c in chunks]
    build_links(raw, "mimic").to_parquet(os.path.join(d, "links.parquet"), index=False)
    if article_encoder is not None:
        E = article_encoder([c["text"] for c in chunks])
        np.save(os.path.join(d, "emb.npy"), E.astype(np.float16))
        if getattr(article_encoder, "synthetic", False):
            open(os.path.join(d, "SYNTHETIC"), "w").write("synthetic_hash vectors\n")
    meta = {"pid": str(pid), "dataset": "chat", "section_bounded": True, "n_units": len(units), "n_chunks": len(chunks),
            "units_without_chunk": len(units) - len({c["unit_index"] for c in chunks}),
            "timeline_sha256": sha256_file(src), "chunks_sha256": sha256_file(os.path.join(d, "chunks.jsonl")),
            "chunking": {"max_tokens": MAXT, "overlap": OVL}, "embedded": article_encoder is not None}
    write_json(os.path.join(d, "store_meta.json"), meta)
    return meta


def map_chat_gold(units: Sequence[dict], note_texts: Dict[str, str], gold_items: Sequence[dict]) -> dict:
    """Preflight gold rule. Per gold section label of a note: exactly one unit with that canonical label -> mapped;
    several -> partial (ambiguous repeated heading); none -> label text found inside a unit -> partial (label text only)
    else not found. Question status: any item without note_id or not found and nothing mapped -> unresolved;
    any partial / not found -> partially_mapped; else single (one unit) | multi. Only single/multi are scored."""
    gu, partial, notfound, n = [], False, False, 0
    for it in gold_items:
        if not it.get("note_id"):
            notfound = True
            continue
        nid = str(it["note_id"])
        for lab in it.get("sections") or []:
            n += 1
            c = [u for u in units if u["unit"][0] == nid and u["unit"][1] == canon(lab)]
            if len(c) == 1:
                gu.append(tuple(c[0]["unit"]))
            elif len(c) > 1:
                partial = True
            else:
                txt = note_texts.get(nid, "")
                pat = r"[ \t]+".join(re.escape(w) for w in lab.split())
                ms = [m.start(1) for m in re.finditer(rf"(?im)(?<![A-Za-z])({pat})(?![A-Za-z])", txt)]
                if any(u["unit"][0] == nid and any(u["start"] <= a < u["end"] for a in ms) for u in units):
                    partial = True
                else:
                    notfound = True
    gu = sorted(set(gu))
    if notfound and not gu:
        status = "unresolved"
    elif notfound or partial:
        status = "partially_mapped"
    else:
        status = "single" if len(gu) == 1 else "multi"
    return {"status": status, "gold_units": ["|".join([a, b, str(c)]) for a, b, c in gu], "n_items": n}


def embed_passages(datasets_root: str, dataset: str, pid: str, name: str, encoder, revision: Optional[str],
                   force: bool = False, max_length: Optional[int] = None, exec_fp: Optional[dict] = None) -> dict:
    """Write <bundle>/emb_<name>.npy (+ emb_<name>.json with model revision, passage max_length, chunks hash and the
    number of truncated passages). Skips verified output only when chunks hash, revision AND max_length match; an
    existing file made with another setting is refused unless --force (never silently reused)."""
    from .data import PatientBundle
    b = PatientBundle(datasets_root, dataset, pid)
    p, mp = os.path.join(b.dir, f"emb_{name}.npy"), os.path.join(b.dir, f"emb_{name}.json")
    if os.path.exists(mp) and not force:
        m = json.load(open(mp))
        same = (m.get("chunks_sha256") == b.snapshot_sha and m.get("revision") == revision
                and m.get("max_length") == max_length)
        if same and os.path.exists(p):
            return {**m, "skipped": True}
        raise TraceCapError(f"{p} exists with chunks/revision/max_length {m.get('chunks_sha256', '')[:12]}/"
                            f"{m.get('revision')}/{m.get('max_length')} != {b.snapshot_sha[:12]}/{revision}/{max_length}; "
                            f"rerun with --force to rebuild it (score caches keyed on the old file become stale)")
    texts = [c["text"] for c in b.chunks]
    E = encoder.passages(texts) if hasattr(encoder, "passages") else encoder(texts)
    n_trunc = None
    if max_length and hasattr(encoder, "n_tokens"):
        try:
            n_trunc = int(sum(encoder.n_tokens(t, query=False) > max_length for t in texts))
        except TypeError:
            n_trunc = int(sum(encoder.n_tokens(t) > max_length for t in texts))
    np.save(p, np.asarray(E, dtype=np.float16))
    m = {"encoder": name, "revision": revision, "n": int(len(E)), "dim": int(np.asarray(E).shape[1]),
         "chunks_sha256": b.snapshot_sha, "dtype": "float16", "max_length": max_length, "n_truncated": n_trunc}
    if exec_fp is not None:                 # v0.4.0 C6: environment the vectors were computed in
        m["exec"] = exec_fp
    write_json(mp, m)
    return m


# ------------------------------------------------------------------ index rebuild check (`leap index build`, v0.4.0)
BM25_FILES = ("data.csc.index.npy", "indices.csc.index.npy", "indptr.csc.index.npy", "vocab.index.json", "params.index.json")
MEDCPT_MIN_COSINE = 0.99999


def _bm25_probe_scores(index_dir: str, probes: Sequence[str], stopwords: str) -> List[np.ndarray]:
    import bm25s
    bm = bm25s.BM25.load(index_dir, load_corpus=False)
    out = []
    for q in probes:
        toks = bm25s.tokenize([q], stopwords=stopwords, return_ids=False, show_progress=False)
        ids = bm.get_tokens_ids(list(toks[0]) if toks else [])
        out.append(np.asarray(bm.get_scores_from_ids(ids), dtype=np.float64) if ids else np.zeros(0))
    return out


def rebuild_index(datasets_root: str, dataset: str, pid: str, retriever: str, encoder=None, force: bool = False,
                  label: Optional[str] = None, stopwords: str = "en") -> dict:
    """Rebuild one patient's BM25 index or MedCPT passage embeddings from the EXISTING chunks.jsonl (never re-chunks)
    in a temporary directory and compare with the installed (archive) index:
      bm25   identical  <=> same vocabulary and identical BM25 score vectors for probe queries (first 16 words of up
                            to 50 chunks + every vocabulary-covering chunk text); the index arrays are also compared;
      medcpt identical  <=> every row cosine(new, archive) >= 0.99999 (archive emb.npy is float16).
    Identical -> the archive index is kept (nothing written). Not identical -> REFUSED (exit 2) unless --force with an
    explicit --label: then the archive copy is kept as <name>.archive_<sha12> and INDEX_BUILD.json records the label.
    An absent index is written (label recorded). Score caches key on the index/embedding file hashes, so a replaced
    index can never silently reuse old caches."""
    import shutil
    import tempfile
    from .data import PatientBundle
    b = PatientBundle(datasets_root, dataset, pid)
    texts = [c["text"] for c in b.chunks]
    rec = {"pid": str(pid), "dataset": dataset, "retriever": retriever, "n_chunks": len(texts),
           "chunks_sha256": b.snapshot_sha, "identical": False, "written": False, "refused": False, "label": label}
    with tempfile.TemporaryDirectory(prefix=".rebuild_", dir=b.dir) as tmp:
        if retriever == "bm25":
            build_bm25(tmp, texts, stopwords)
            new, old = os.path.join(tmp, "bm25_index"), os.path.join(b.dir, "bm25_index")
            existing = os.path.isdir(old)
            if existing:
                vo = json.load(open(os.path.join(old, "vocab.index.json")))
                vn = json.load(open(os.path.join(new, "vocab.index.json")))
                probes = [" ".join(t.split()[:16]) for t in texts[:50]]
                so, sn = _bm25_probe_scores(old, probes, stopwords), _bm25_probe_scores(new, probes, stopwords)
                rec["probe_queries"] = len(probes)
                rec["scores_identical"] = all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(so, sn))
                rec["max_abs_score_diff"] = float(max((np.abs(x - y).max() for x, y in zip(so, sn) if x.size and x.shape == y.shape),
                                                      default=0.0))
                rec["vocab_identical"] = vo == vn
                rec["arrays_identical"] = all(np.array_equal(np.load(os.path.join(old, f)), np.load(os.path.join(new, f)))
                                              for f in BM25_FILES if f.endswith(".npy"))
                rec["identical"] = bool(rec["scores_identical"] and rec["vocab_identical"])
            target, staged = old, new
        elif retriever == "medcpt":
            if encoder is None:
                raise TraceCapError("index build --retriever medcpt needs the MedCPT article encoder")
            E = np.asarray(encoder(texts), dtype=np.float32)
            old = os.path.join(b.dir, "emb.npy")
            existing = os.path.exists(old)
            if existing:
                A = np.load(old).astype(np.float32)
                if A.shape != E.shape:
                    rec["shape_mismatch"] = [list(A.shape), list(E.shape)]
                else:
                    cos = (A * E).sum(1) / np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(E, axis=1), 1e-12)
                    rec["min_cosine"] = float(cos.min()) if cos.size else None
                    rec["mean_cosine"] = float(cos.mean()) if cos.size else None
                    rec["n_below_threshold"] = int((cos < MEDCPT_MIN_COSINE).sum())
                    rec["identical"] = bool(cos.size and cos.min() >= MEDCPT_MIN_COSINE)
            staged = os.path.join(tmp, "emb.npy")
            np.save(staged, E.astype(np.float16))
            target = old
        else:
            raise TraceCapError(f"index build supports bm25 | medcpt, not {retriever}")
        rec["threshold"] = MEDCPT_MIN_COSINE if retriever == "medcpt" else "identical scores"
        if rec["identical"]:
            return rec
        if existing and not (force and label):
            rec["refused"] = True
            rec["reason"] = ("rebuilt index differs from the installed archive index; kept the archive. Use --force "
                             "--label NEW_LABEL to replace it (recorded), and a new run name for retrieval.")
            return rec
        if existing:
            h = (sha256_file(old) if os.path.isfile(old) else
                 sha256_file(os.path.join(old, "params.index.json")))[:12]
            bak = f"{target}.archive_{h}"
            if not os.path.exists(bak):
                shutil.move(target, bak)
            else:
                shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
            rec["archive_backup"] = os.path.basename(bak)
        shutil.move(staged, target)
        rec["written"] = True
    write_json(os.path.join(b.dir, f"INDEX_BUILD_{retriever}.json"), {**rec, "utc": utcnow()})
    return rec
