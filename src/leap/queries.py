"""Query composition and per-field truncation accounting (same rules for Original, Query2doc and LEAP).

Fields, always in this order: question (current), history (permitted earlier CONTENT questions, Chat only),
expansion (Query2doc pseudo-document). Because the question comes first, the query-encoder cap removes expansion
first, then history, never the question (unless the question alone exceeds the cap).
  BM25 text (Original / LEAP question channel): "<question> <history...>"            (full text, no cap)
  BM25 text (Query2doc): official repro: (base query x sparse_repeat) + pseudo-document     (full text, no cap)
  Dense text: "<question> <history...>" [+ dense_join + pseudo-document]                   (encoder cap applies)
Optional fixed per-field budget (manifest retrieval.query_field_budget, e.g. {question: 48, history: 16,
expansion: null}) trims each field to its token budget BEFORE joining; null = no per-field limit.
The encoder cap itself (retrieval.query_encoder_max_tokens) is applied by the encoder (special tokens included).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence


def base_query(question: str, history: Sequence[str] = ()) -> str:
    parts = [str(question).strip()] + [str(h).strip() for h in history if str(h).strip()]
    return " ".join(parts)


def _trim_tokens(tok, text: str, n: Optional[int]) -> str:
    if n is None or not text:
        return text
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    if len(offs) <= n:
        return text
    return text[: offs[n - 1][1]] if n > 0 else ""


def compose(question: str, history: Sequence[str] = (), expansion: str = "", *, sparse_repeat: int = 5,
            dense_join: str = " [SEP] ", field_budget: Optional[dict] = None, tok=None) -> Dict[str, object]:
    """-> {bm25_text, dense_text, spans (char spans of fields inside dense_text), fields}."""
    q = str(question).strip()
    hist = [str(h).strip() for h in history if str(h).strip()]
    exp = str(expansion or "").strip()
    if field_budget:
        if tok is None:
            raise ValueError("a per-field budget needs the query-encoder tokenizer")
        q = _trim_tokens(tok, q, field_budget.get("question"))
        if field_budget.get("history") is not None:
            h = _trim_tokens(tok, " ".join(hist), field_budget["history"])
            hist = [h] if h else []
        exp = _trim_tokens(tok, exp, field_budget.get("expansion"))
    bq = base_query(q, hist)
    bm25 = " ".join([bq] * sparse_repeat + [exp]) if exp else bq
    dense = bq + (dense_join + exp if exp else "")
    spans = {"question": (0, len(q))}
    if hist:
        spans["history"] = (len(q) + 1, len(bq))
    if exp:
        spans["expansion"] = (len(bq) + len(dense_join), len(dense))
    return {"bm25_text": bm25, "dense_text": dense, "spans": spans,
            "fields": {"question": q, "history": hist, "expansion": exp}}


def truncation_report(tok, dense_text: str, spans: Dict[str, tuple], cap: int, prefix: str = "") -> dict:
    """Count tokens of each field that survive the encoder cap (special tokens and any prefix included)."""
    text = prefix + dense_text
    full = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    kept = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=cap)
    sh = len(prefix)

    def per_field(offs):
        c = {k: 0 for k in spans}
        c["other"] = 0
        for a, b in offs:
            if b <= a:
                continue            # special tokens have empty offsets
            a -= sh
            for k, (s, e) in spans.items():
                if s <= a < e:
                    c[k] += 1
                    break
            else:
                c["other"] += 1
        return c
    tot, ret = per_field(full["offset_mapping"]), per_field(kept["offset_mapping"])
    return {"cap": cap, "n_tokens_with_specials": len(full["input_ids"]), "truncated": len(full["input_ids"]) > cap,
            "total": {k: v for k, v in tot.items()}, "retained": {k: v for k, v in ret.items()},
            "dropped": {k: tot[k] - ret[k] for k in tot}}
