# VENDORED COPY — frozen TRACE-Lite module (internal provenance; see src/tracecap/vendored/VENDORED.md).
# The body below these two header lines is byte-identical to the frozen source; do not edit (checked by `trace-cap check vendored`).
"""TRACE-Lite linking sidecar (one parquet per store, NO chunk text).

Two clearly separated layers (column prefixes):
  STRUCTURAL (deterministic; no prefix): chunk_id, row, pid, doc_id (note_id / visit_id), doc_position (1..N by
      date within patient), n_docs, admission_id (MIMIC hadm_id / Internal-829 episode), admission_position,
      date (ISO day), datetime, day_offset (days from the patient's first record), chunk_index, n_chunks_in_doc,
      prev_chunk_id / next_chunk_id (same doc only, by chunk_index), num_tokens.
  CLINICAL TRAJECTORY (heuristic; prefix `traj_`): traj_section_at_start, traj_sections ('|'-joined),
      traj_phase_at_start, traj_phases ('|'-joined), traj_doc_kind.
No entity graph is built; cross-visit trajectories are formed at query time (retrieval.py, feature D).

Internal-829 has no admission ids: admission_id = episode = maximal run of visits whose consecutive gap
is <= EPISODE_GAP_DAYS (deterministic rule, documented).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd

from . import LABEL
from .sections import annotate_document

STRUCTURAL_COLUMNS = ["chunk_id", "row", "pid", "doc_id", "doc_position", "n_docs", "admission_id",
                      "admission_position", "n_admissions", "date", "datetime", "day_offset", "chunk_index",
                      "n_chunks_in_doc", "prev_chunk_id", "next_chunk_id", "num_tokens"]
TRAJECTORY_COLUMNS = ["traj_section_at_start", "traj_sections", "traj_phase_at_start", "traj_phases", "traj_doc_kind"]
EPISODE_GAP_DAYS = 2.0


def _flavour(dataset: str) -> str:
    return "internal" if dataset == "internal829" else "mimic"


def build_links(chunks: Sequence[dict], dataset: str, doc_texts: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """chunks: store rows in store order (row index = position). doc_texts: optional {doc_id: full text}."""
    internal = dataset == "internal829"
    idf = "person_id" if internal else "subject_id"
    recs = []
    for row, c in enumerate(chunks):
        if internal:
            doc_id = f"{c['person_id']}_v{int(c['visit_order'])}"
            dt = c.get("visit_datetime")
        else:
            doc_id = c["note_id"]
            dt = c.get("charttime")
        recs.append({"chunk_id": c["chunk_id"], "row": row, "pid": str(c[idf]), "doc_id": doc_id,
                     "datetime": None if dt is None else str(dt),
                     "storetime": None if internal else c.get("storetime"),
                     "doc_seq": int(c["visit_order"]) if internal else int(c.get("note_seq", 0)),
                     "hadm_id": None if internal else c.get("hadm_id"),
                     "chunk_index": int(c.get("chunk_index", 0)),
                     "n_chunks_in_doc": int(c.get("num_chunks_in_note", c.get("num_chunks_in_visit", c.get("num_chunks", 0))) or 0),
                     "num_tokens": int(c.get("num_tokens") or max(1, int(len(str(c.get("text", "")).split()) * 1.3))),
                     "start_char": int(c.get("start_char", 0)), "end_char": int(c.get("end_char", 0))})
    df = pd.DataFrame(recs)
    df["ts"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["st"] = pd.to_datetime(df["storetime"], errors="coerce")
    df["date"] = df["ts"].dt.strftime("%Y-%m-%d")

    # ---- doc positions (1..N by date within patient)
    docs = df.groupby("doc_id").agg(pid=("pid", "first"), ts=("ts", "min"), st=("st", "min"),
                                    doc_seq=("doc_seq", "first"), hadm_id=("hadm_id", "first")).reset_index()
    docs = docs.sort_values(["pid", "ts", "st", "doc_seq", "doc_id"], na_position="last")
    docs["doc_position"] = docs.groupby("pid").cumcount() + 1
    docs["n_docs"] = docs.groupby("pid")["doc_id"].transform("count")
    first_ts = docs.groupby("pid")["ts"].transform("min")
    docs["day_offset"] = (docs["ts"].dt.normalize() - first_ts.dt.normalize()).dt.days
    # ---- admission groups
    if internal:
        gap = docs.groupby("pid")["ts"].diff().dt.total_seconds() / 86400.0
        new_ep = gap.isna() | (gap > EPISODE_GAP_DAYS)
        docs["admission_position"] = new_ep.astype(int).groupby(docs["pid"]).cumsum()
        docs["admission_id"] = docs["pid"] + "_ep" + docs["admission_position"].astype(str)
    else:
        docs["admission_id"] = docs["hadm_id"].astype("Int64").astype(str)
        adm = docs.groupby(["pid", "admission_id"])["ts"].min().reset_index().sort_values(["pid", "ts", "admission_id"])
        adm["admission_position"] = adm.groupby("pid").cumcount() + 1
        docs = docs.merge(adm[["pid", "admission_id", "admission_position"]], on=["pid", "admission_id"])
    docs["n_admissions"] = docs.groupby("pid")["admission_position"].transform("max")
    df = df.merge(docs[["doc_id", "doc_position", "n_docs", "day_offset", "admission_id", "admission_position",
                        "n_admissions"]], on="doc_id", how="left")

    # ---- prev / next (same doc only, by chunk_index)
    df = df.sort_values(["doc_id", "chunk_index", "row"])
    df["prev_chunk_id"] = df.groupby("doc_id")["chunk_id"].shift(1)
    df["next_chunk_id"] = df.groupby("doc_id")["chunk_id"].shift(-1)

    # ---- CLINICAL TRAJECTORY (heuristic) annotations
    fl = _flavour(dataset)
    ann = {}
    for doc_id, g in df.groupby("doc_id", sort=False):
        rows = g["row"].tolist()
        cs = [chunks[r] for r in rows]
        a = annotate_document((doc_texts or {}).get(doc_id), cs, fl)
        for r, x in zip(rows, a):
            ann[r] = x
    df["traj_section_at_start"] = df["row"].map(lambda r: ann[r]["section_at_start"])
    df["traj_sections"] = df["row"].map(lambda r: "|".join(ann[r]["sections"]))
    df["traj_phase_at_start"] = df["row"].map(lambda r: ann[r]["phase_at_start"])
    df["traj_phases"] = df["row"].map(lambda r: "|".join(ann[r]["phases"]))
    df["traj_doc_kind"] = df["row"].map(lambda r: ann[r]["doc_kind"])
    df = df.sort_values("row").reset_index(drop=True)
    out = df[STRUCTURAL_COLUMNS + TRAJECTORY_COLUMNS].copy()
    out["day_offset"] = out["day_offset"].astype("Int64")
    out.attrs["label"] = LABEL
    return out


def links_metadata(df: pd.DataFrame, dataset: str) -> dict:
    secs = df["traj_sections"].str.split("|")
    known = secs.apply(lambda s: any(x != "unknown" for x in s))
    from collections import Counter
    sc = Counter(x for s in secs for x in s)
    return {"label": LABEL, "dataset": dataset, "n_chunks": int(len(df)), "n_patients": int(df["pid"].nunique()),
            "n_docs": int(df["doc_id"].nunique()), "structural_columns": STRUCTURAL_COLUMNS,
            "trajectory_columns_heuristic": TRAJECTORY_COLUMNS,
            "admission_rule": "hadm_id" if dataset != "internal829" else f"episode gap > {EPISODE_GAP_DAYS} days",
            "section_coverage_known": round(float(known.mean()), 4),
            "section_at_start_unknown_rate": round(float((df["traj_section_at_start"] == "unknown").mean()), 4),
            "section_counts": dict(sc.most_common()),
            "phase_at_start_counts": df["traj_phase_at_start"].value_counts().to_dict(),
            "doc_kind_counts": df["traj_doc_kind"].value_counts().to_dict()}


def check_links(df: pd.DataFrame) -> dict:
    """Integrity: prev/next symmetry, same-doc, same-patient, contiguous positions."""
    by_id = df.set_index("chunk_id")
    errs = {"asym": 0, "cross_doc": 0, "cross_patient": 0, "noncontig_doc_pos": 0, "noncontig_chunk_index": 0}
    nxt = df.dropna(subset=["next_chunk_id"])
    for cid, n in zip(nxt["chunk_id"], nxt["next_chunk_id"]):
        if by_id.at[n, "prev_chunk_id"] != cid:
            errs["asym"] += 1
        if by_id.at[n, "doc_id"] != by_id.at[cid, "doc_id"]:
            errs["cross_doc"] += 1
        if by_id.at[n, "pid"] != by_id.at[cid, "pid"]:
            errs["cross_patient"] += 1
    prv = df.dropna(subset=["prev_chunk_id"])
    for cid, p in zip(prv["chunk_id"], prv["prev_chunk_id"]):
        if by_id.at[p, "next_chunk_id"] != cid:
            errs["asym"] += 1
    pos = df.drop_duplicates("doc_id").groupby("pid")["doc_position"].apply(sorted)
    errs["noncontig_doc_pos"] = int(sum(list(v) != list(range(1, len(v) + 1)) for v in pos))
    ci = df.groupby("doc_id")["chunk_index"].apply(sorted)
    errs["noncontig_chunk_index"] = int(sum(list(v) != list(range(len(v))) for v in ci))
    errs["n_first_chunks_without_prev"] = int(df["prev_chunk_id"].isna().sum())
    errs["n_docs"] = int(df["doc_id"].nunique())
    return errs
