"""Table 2 QA: reader inputs, generation (local or export/import), answer extraction, judging, QA scores.

Conditions per reader: none (no retrieval), gold (annotated units), and retrieved = Hybrid ranking of
original | query2doc | trace_cap in state off | on. The temporal boost acts ONLY through the ranking; reader decoding,
answers and judge scores are never modified. A prediction is reused only for an identical serialized prompt +
reader revision + decoding (generation cache), so ON/OFF pairs that pack to the same prompt share one call.
Gold evidence: annotated units in chronological order, each unit's chunks in source order, packed under the same cap
and date format; truncation is logged. Chat partial/unresolved gold sets get no gold condition (kept elsewhere).
Output isolation (v0.4.0): every qa/<reader>/<tag>.* file is MERGED by qid (base file, or this shard's
<tag>.<kind>.shard<I>of<N>.jsonl part file with --shard); readers use the merged view, so subset / sharded runs never
overwrite other questions. The reader consumes the stored ranking of the requested state as is (it never re-applies
the temporal multiplier).
Prompts are rendered with the Qwen2.5 ChatML renderer (byte-identical to the reader tokenizer's chat template for
system+user turns; verified by `leap check prompts --reader ...`).
"""
from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Optional, Sequence

from .common import (MissingInputError, TraceCapError, merge_write_jsonl, output_exists, read_json, read_merged,
                     sha256_obj, sha256_text)
from .data import PatientBundle
from .packing import pack, select
from .prompts import reader_messages, render_qwen25
from .readers import extract_answer, score_mcq, token_f1

READER_CONDITIONS = ("none", "gold", "retrieved")


def unit_label(dataset: str, c: dict) -> str:
    if dataset == "chat":
        return f"note {c.get('note_id')} section {c['unit'][1]}"
    if dataset == "ds":
        return f"note {c.get('note_id') or c['visit_order']}"
    return f"visit {c['visit_order']}"


def evidence_for(S, dataset: str, q: dict, b: PatientBundle, cond: str, ranking: Optional[dict],
                 tok_len: Callable, tok_trim: Callable) -> Optional[dict]:
    cap = int(S.m("readers.evidence_cap_tokens"))
    if cond == "none":
        return None
    if cond == "retrieved":
        chunks = [{**b.chunks[b.row_of[c]], "_row": b.row_of[c]} for c in ranking["chunk_ranking"]]
        per_unit = dataset != "ds"
        k = int(S.m("readers.units_per_question") if per_unit else S.m("readers.ds_chunks_per_question"))
        sel = select(chunks, lambda c: b.unit_of[c["chunk_id"]], per_unit=per_unit, k=k)
    else:
        if not q.get("gold_evidence_eligible", True):
            return {"excluded": True}
        gold = set(q.get("gold_units") or [])
        sel = sorted(({**c, "_row": i} for i, c in enumerate(b.chunks) if b.units[i] in gold),
                     key=lambda c: (str(c.get("date") or "9999"), int(c.get("visit_order") or 0), c["_row"]))
    p = pack(sel, tok_len, tok_trim, lambda c: unit_label(dataset, c), cap=cap, min_tail=int(S.m("readers.min_tail_tokens")))
    if cond == "gold":
        p["meta"]["gold_truncated"] = p["meta"]["n_retained"] < len(sel) or p["meta"]["truncated"] is not None
    return p


def build_reader_prompts(S, dataset: str, questions: Sequence[dict], cond: str, ranking_file: Optional[str],
                         tokenizer, datasets_root: str) -> List[dict]:
    tl = lambda s: len(tokenizer(s, add_special_tokens=False)["input_ids"])

    def tt(s, n):
        enc = tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        return s if len(offs) <= n else s[: offs[n - 1][1]] if n > 0 else ""
    rk = {}
    if cond == "retrieved":
        for r in read_merged(ranking_file):
            rk[r["qid"]] = r
    out, bundles = [], {}
    for q in questions:
        if not q.get("qa_eligible", True):
            continue
        if q["pid"] not in bundles:
            bundles = {q["pid"]: PatientBundle(datasets_root, dataset, q["pid"])}
        b = bundles[q["pid"]]
        r = rk.get(q["qid"])
        if cond == "retrieved" and (r is None or r.get("status") != "ok"):
            out.append({"qid": q["qid"], "pid": q["pid"], "status": "MISSING_RANKING"})
            continue
        ev = evidence_for(S, dataset, q, b, cond, r, tl, tt)
        if ev is not None and ev.get("excluded"):
            out.append({"qid": q["qid"], "pid": q["pid"], "status": "gold_excluded"})
            continue
        hist = q.get("history") or [] if (dataset == "chat" and "reader" in S.m("chat_history.used_for")) else []
        msgs = reader_messages(dataset, q["question"], ev["evidence"] if ev else None, hist, q.get("options"))
        prompt = render_qwen25(msgs)
        n_prompt = tl(prompt)
        out.append({"qid": q["qid"], "pid": q["pid"], "status": "ok", "prompt": prompt, "prompt_sha256": sha256_text(prompt),
                    "n_prompt_tokens": n_prompt, "fits": n_prompt + int(S.m("readers.max_new_tokens")) <= int(S.m("readers.max_model_len")),
                    "evidence_meta": ev["meta"] if ev else None})
    return out


def reader_decoding(S) -> dict:
    return {"temperature": 0.0, "max_tokens": int(S.m("readers.max_new_tokens")), "stop": None, "seed": 0}


def score_answer(S, dataset: str, q: dict, text: str) -> dict:
    if dataset == "chat":
        return {"mcq": score_mcq(text, q["correct_option"])}
    ex = extract_answer(text, S.m("readers.answer_line_patterns"))
    return {"extraction": ex, "token_f1": token_f1(ex["answer"], q.get("reference_answer") or "")}


# ------------------------------------------------------------------ judge (Prometheus-2-8x7B, frozen protocol)
RESULT_RE = re.compile(r"\[RESULT\]\s*\(?\s*([1-5])\b")


def judge_protocol(S) -> dict:
    return read_json(S.resource_file(S.m("judge.protocol_file")))


def judge_user_content(P: dict, question: str, response: str, reference: str) -> str:
    body = P["prompt_template"].format(instruction=P["instruction"].format(question=question), response=response,
                                       reference_answer=reference, rubric=P["rubric"])
    return P["system"] + "\n\n" + body


def judge_seed(S, prompt: str, index: Optional[int] = None) -> int:
    if S.m("judge.seed_rule") == "shuffled_index":
        if index is None:
            raise TraceCapError("seed_rule shuffled_index needs the shuffled judgment index")
        return 1000 + index
    return 1000 + int(sha256_text(prompt)[:12], 16) % 1_000_000


def parse_judgment(text: str) -> Optional[int]:
    ms = RESULT_RE.findall(text or "")
    return int(ms[-1]) if ms else None


def judge_decoding(P: dict, seed: int) -> dict:
    sp = P["sampling"]
    return {"temperature": sp["temperature"], "top_p": sp["top_p"], "repetition_penalty": sp["repetition_penalty"],
            "max_tokens": sp["max_tokens"], "stop": None, "seed": seed}


def correct_from_score(score: Optional[int], threshold: int = 4) -> float:
    return float(score is not None and score >= threshold)


# ------------------------------------------------------------------ stages
def cond_tag(cond: str, system: Optional[str] = None, state: Optional[str] = None) -> str:
    return cond if cond in ("none", "gold") else f"{system}__hybrid__{state}"


def qa_conditions() -> List[tuple]:
    out = [("none", None, None)]
    for s in ("original", "query2doc", "trace_cap"):
        for st in ("off", "on"):
            out.append(("retrieved", s, st))
    out.append(("gold", None, None))
    return out


def stage_read(S, dataset: str, reader: str, questions: Sequence[dict], cond: str, system: Optional[str],
               state: Optional[str], out: str, datasets_root: str, gen, tokenizer, export_dir: Optional[str] = None,
               part: Optional[str] = None) -> dict:
    """Build prompts (shared evidence for both readers), generate (or export misses), extract + score answers.
    Writes qa/<reader>/<tag>.answers.jsonl (one row per eligible question; MISSING when no prediction yet)."""
    import os
    from .common import ensure_dir
    if cond == "retrieved" and (system is None or state is None):
        raise TraceCapError("--cond retrieved requires --system (original|query2doc|trace_cap) and --state (off|on)")
    if cond != "retrieved" and (system is not None or state is not None):
        raise TraceCapError(f"--cond {cond} takes no --system/--state (they apply to --cond retrieved only)")
    tag = cond_tag(cond, system, state)
    rk = os.path.join(out, "rankings", f"{system}__hybrid__{state}.jsonl") if cond == "retrieved" else None
    if rk and not output_exists(rk):
        raise MissingInputError(f"ranking missing: {rk} (run `leap retrieve --system {system} --retriever hybrid`)")
    rows = build_reader_prompts(S, dataset, questions, cond, rk, tokenizer, datasets_root)
    qd = ensure_dir(os.path.join(out, "qa", reader))
    merge_write_jsonl(os.path.join(qd, f"{tag}.prompts_meta.jsonl"),
                      [{k: v for k, v in r.items() if k != "prompt"} for r in rows], part)
    ok = [r for r in rows if r["status"] == "ok"]
    unfit = [r["qid"] for r in ok if not r["fits"]]
    if unfit:
        raise TraceCapError(f"{len(unfit)} prompts exceed max_model_len for {reader} (e.g. {unfit[:3]})")
    dec = reader_decoding(S)
    res = gen.generate([r["prompt"] for r in ok], dec) if ok else []
    qmap = {q["qid"]: q for q in questions}
    ans, n_missing = [], 0
    for r in rows:
        if r["status"] != "ok":
            ans.append({"qid": r["qid"], "pid": r["pid"], "status": r["status"]})
    for r, g in zip(ok, res):
        if g is None:
            n_missing += 1
            ans.append({"qid": r["qid"], "pid": r["pid"], "status": "MISSING", "prompt_sha256": r["prompt_sha256"]})
            continue
        ans.append({"qid": r["qid"], "pid": r["pid"], "status": "ok", "prompt_sha256": r["prompt_sha256"],
                    "text": g["text"], "reused": bool(g.get("cached")), **score_answer(S, dataset, qmap[r["qid"]], g["text"])})
    merge_write_jsonl(os.path.join(qd, f"{tag}.answers.jsonl"), ans, part)
    exp = None
    if export_dir and hasattr(gen, "export_misses"):
        exp = gen.export_misses(os.path.join(export_dir, f"read_{dataset}_{reader}_{tag}"), f"read:{reader}", dec)
    return {"tag": tag, "n_prompts": len(ok), "n_missing": n_missing, "n_reused": sum(1 for a in ans if a.get("reused")),
            "max_prompt_tokens": max((r["n_prompt_tokens"] for r in ok), default=0),
            "exported": exp["n_jobs"] if exp else 0, "status_counts": _counts(r["status"] for r in rows)}


def _counts(it) -> dict:
    c: Dict[str, int] = {}
    for x in it:
        c[x] = c.get(x, 0) + 1
    return c


def judge_prompt(P: dict, tokenizer_apply, question: str, response: str, reference: str) -> str:
    """Prometheus input: single user turn (system + blank line + absolute-grading body) through the judge chat template."""
    return tokenizer_apply([{"role": "user", "content": judge_user_content(P, question, response, reference)}])


def stage_judge(S, dataset: str, reader: str, tag: str, questions: Sequence[dict], out: str, gen, tokenizer_apply,
                export_dir: Optional[str] = None, part: Optional[str] = None) -> dict:
    """Open-answer datasets only (Forge, DS). The judge sees question, extracted answer, reference and rubric; the
    score is never modified. One retry (seed + 500000) when no [RESULT] can be parsed."""
    import os
    if dataset == "chat":
        return {"skipped": "chat is multiple choice (no judge)"}
    P = judge_protocol(S)
    qd = os.path.join(out, "qa", reader)
    ans = read_merged(os.path.join(qd, f"{tag}.answers.jsonl"))
    qmap = {q["qid"]: q for q in questions}
    items, prompts = [], []
    for a in ans:
        if a.get("status") != "ok" or a["qid"] not in qmap:
            continue
        q = qmap[a["qid"]]
        p = judge_prompt(P, tokenizer_apply, q["question"], a["extraction"]["answer"], q.get("reference_answer") or "")
        items.append(a); prompts.append(p)
    seeds = [judge_seed(S, p) for p in prompts]
    dec = judge_decoding(P, 0)
    res = gen.generate(prompts, dec, seeds=seeds) if prompts else []
    retry_i = [i for i, r in enumerate(res) if r is not None and parse_judgment(r["text"]) is None]
    res2 = {}
    if retry_i and int(S.m("judge.max_retries")) > 0:
        rr = gen.generate([prompts[i] for i in retry_i], dec, seeds=[seeds[i] + 500000 for i in retry_i])
        res2 = dict(zip(retry_i, rr))
    rows, n_missing = [], 0
    thr = int(S.m("judge.correct_threshold"))
    for i, (a, p, r) in enumerate(zip(items, prompts, res)):
        if r is None:
            n_missing += 1
            rows.append({"qid": a["qid"], "pid": a["pid"], "status": "MISSING", "judge_prompt_sha256": sha256_text(p)})
            continue
        sc, retried = parse_judgment(r["text"]), False
        if sc is None and i in res2 and res2[i] is not None:
            sc, retried = parse_judgment(res2[i]["text"]), True
        rows.append({"qid": a["qid"], "pid": a["pid"], "status": "ok", "judge_prompt_sha256": sha256_text(p),
                     "seed": seeds[i], "score": sc, "retried": retried, "parse_failed": sc is None,
                     "correct": correct_from_score(sc, thr)})
    merge_write_jsonl(os.path.join(qd, f"{tag}.judge.jsonl"), rows, part)
    exp = None
    if export_dir and hasattr(gen, "export_misses"):
        exp = gen.export_misses(os.path.join(export_dir, f"judge_{dataset}_{reader}_{tag}"), "judge", dec)
    return {"tag": tag, "n": len(items), "n_missing": n_missing, "n_parse_failed": sum(r.get("parse_failed", False) for r in rows),
            "exported": exp["n_jobs"] if exp else 0}


def stage_qa_score(S, dataset: str, reader: str, tag: str, questions: Sequence[dict], out: str,
                   part: Optional[str] = None) -> dict:
    """Merge answers (+ judge) -> qa/<reader>/<tag>.scored.jsonl with `correct` (judge >= 4 | MCQ letter) and token_f1."""
    import os
    qd = os.path.join(out, "qa", reader)
    ans = {a["qid"]: a for a in read_merged(os.path.join(qd, f"{tag}.answers.jsonl"))}
    jud = {j["qid"]: j for j in read_merged(os.path.join(qd, f"{tag}.judge.jsonl"))}
    rows = []
    for q in questions:
        if not q.get("qa_eligible", True):
            continue
        a = ans.get(q["qid"])
        if a is None or a.get("status") in ("MISSING", "MISSING_RANKING"):
            rows.append({"qid": q["qid"], "pid": q["pid"], "status": "MISSING"}); continue
        if a["status"] != "ok":
            rows.append({"qid": q["qid"], "pid": q["pid"], "status": a["status"]}); continue
        if dataset == "chat":
            m = a["mcq"]
            rows.append({"qid": q["qid"], "pid": q["pid"], "status": "ok", "correct": float(m["correct"]),
                         "invalid": bool(m["invalid"])})
        else:
            j = jud.get(q["qid"])
            rows.append({"qid": q["qid"], "pid": q["pid"], "status": "ok" if j and j.get("status") == "ok" else "MISSING_JUDGE",
                         "correct": j.get("correct") if j and j.get("status") == "ok" else None,
                         "judge_score": j.get("score") if j else None, "token_f1": a["token_f1"],
                         "extraction_branch": a["extraction"]["branch"]})
    merge_write_jsonl(os.path.join(qd, f"{tag}.scored.jsonl"), rows, part)
    return {"tag": tag, "counts": _counts(r["status"] for r in rows)}
