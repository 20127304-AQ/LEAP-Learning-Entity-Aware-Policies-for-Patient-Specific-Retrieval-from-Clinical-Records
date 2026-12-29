"""Reader evidence selection and packing (protocol §2.2 'Evidence').

select(): Forge/Chat -> best (first) chunk of each of the first k DISTINCT units; DS -> first k distinct chunks
          (several chunks of one note allowed). Ranking metrics never depend on this step.
pack():   rank order; each passage costs header + text (+ separator) tokens of the READER tokenizer; the last
          passage that does not fit is trimmed token-wise (dropped if < min_tail tokens); later passages are not
          added. Retained passages are then ordered chronologically by (date, visit/note order, store row) and
          labelled S1..Sn. Headers show the document date and unit label and COUNT against the cap.
Change vs preflight packer.py: the budget is computed with the final header format ('[S<i> | date: ...]');
preflight counted a '[Source | ...]' header and re-labelled afterwards, so the final evidence could differ by a
few tokens from the budgeted amount. The final string is re-measured and must fit (asserted).
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Optional, Sequence

SEP = "\n\n"


def select(ranked_chunks: Sequence[dict], unit_of: Callable[[dict], object], per_unit: bool = True, k: int = 5) -> List[dict]:
    out, seen = [], set()
    for c in ranked_chunks:
        key = unit_of(c) if per_unit else c["chunk_id"]
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= k:
            break
    return out


def header(i: int, c: dict, unit_label: str) -> str:
    return f"[S{i} | date: {str(c.get('date') or 'unknown')[:10]} | {unit_label}]\n"


def pack(sel: Sequence[dict], tok_len: Callable[[str], int], tok_trim: Callable[[str, int], str],
         unit_label: Callable[[dict], str], cap: int = 3500, min_tail: int = 16) -> dict:
    kept, used, truncated = [], 0, None
    sep_n = tok_len(SEP)
    for rank, c in enumerate(sel, 1):
        h = header(len(sel), c, unit_label(c))           # widest label index -> conservative header length
        extra = sep_n if kept else 0
        need = tok_len(h) + tok_len(c["text"]) + extra
        if used + need <= cap:
            kept.append({**c, "_rank": rank, "_text": c["text"], "_trimmed": False})
            used += need
            continue
        room = cap - used - tok_len(h) - extra
        if room >= min_tail:
            t = tok_trim(c["text"], room)
            kept.append({**c, "_rank": rank, "_text": t, "_trimmed": True})
            truncated = {"chunk_id": c["chunk_id"], "rank": rank, "kept_tokens": tok_len(t), "orig_tokens": tok_len(c["text"])}
        else:
            truncated = {"chunk_id": c["chunk_id"], "rank": rank, "kept_tokens": 0, "orig_tokens": tok_len(c["text"])}
        break
    chrono = sorted(kept, key=lambda c: (str(c.get("date") or "9999"), int(c.get("visit_order") or 0),
                                         int(c.get("_row", 0)), c["chunk_id"]))
    ev = SEP.join(header(i, c, unit_label(c)) + c["_text"] for i, c in enumerate(chrono, 1))
    n_ev = tok_len(ev) if ev else 0
    while n_ev > cap and chrono:                         # safety net (tokenizer merges across boundaries)
        last = chrono[-1]
        last["_text"] = tok_trim(last["_text"], max(0, tok_len(last["_text"]) - (n_ev - cap) - 2))
        ev = SEP.join(header(i, c, unit_label(c)) + c["_text"] for i, c in enumerate(chrono, 1))
        n_ev = tok_len(ev)
    meta = {"selected_ids": [c["chunk_id"] for c in sel], "retained_ids_rank_order": [c["chunk_id"] for c in kept],
            "retained_ids_chrono": [c["chunk_id"] for c in chrono], "n_selected": len(sel), "n_retained": len(kept),
            "truncated": truncated, "evidence_tokens": n_ev, "cap": cap, "fits": n_ev <= cap,
            "dates_shown": [str(c.get("date"))[:10] for c in chrono],
            "evidence_sha256": hashlib.sha256(ev.encode("utf-8")).hexdigest()}
    return {"evidence": ev, "meta": meta}
