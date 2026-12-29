"""Prompt strings and renderers.

Section A is copied VERBATIM from the frozen Qwen2.5 port of the TRACE-CAP prompts (internal) (the Qwen2.5 port whose
ChatML renderer is byte-identical to `tokenizer.apply_chat_template(..., add_generation_prompt=True)`); the CAP
concept/policy prompts are used IDENTICALLY for LoRA training and inference. Section B adds the Query2doc prompt
variants and the reader prompts (from the preflight reader check), plus a renderer WITHOUT the injected default system message.
tests/test_prompts.py checks the verbatim copies against recorded hashes.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import List, Optional, Sequence, Tuple


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# =============================================================================== A. VERBATIM (Qwen port)
ENTITY_TYPES = ("diagnosis", "medication", "procedure", "lab", "symptom", "event", "other")


QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
QWEN_IM_START, QWEN_EOT = "<|im_start|>", "<|im_end|>"


def render_qwen25(messages: Sequence[dict]) -> str:
    msgs = list(messages)
    out = ""
    if not msgs or msgs[0]["role"] != "system":
        out += f"{QWEN_IM_START}system\n{QWEN_DEFAULT_SYSTEM}{QWEN_EOT}\n"
    for m in msgs:
        out += f"{QWEN_IM_START}{m['role']}\n{m['content']}{QWEN_EOT}\n"
    return out + f"{QWEN_IM_START}assistant\n"


CHAT_FAMILY = "qwen2.5"            # this copy targets Qwen2.5-3B-Instruct
render_chat = render_qwen25
BOS = ""                           # Qwen2.5: no BOS (Llama: "<|begin_of_text|>")
EOT = QWEN_EOT                     # end-of-turn appended to LoRA completions; vLLM stop string
STOP = [QWEN_EOT, "<|endoftext|>"]
PAD_TOKEN = "<|endoftext|>"        # Llama recipe used "<|finetune_right_pad_id|>"


def _msgs(system: str, user: str) -> List[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]



def parse_json(text: str):
    """Lenient JSON extraction: strips <think>..</think> and ``` fences, then tries the whole text, the outermost
    {...} and the outermost [...]."""
    t = (text or "")
    if "</think>" in t:
        t = t.split("</think>")[-1]
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    cands = [t]
    if "{" in t:
        cands.append(t[t.find("{"): t.rfind("}") + 1])
    if "[" in t:
        cands.append(t[t.find("["): t.rfind("]") + 1])
    for c in cands:
        if not c:
            continue
        try:
            return json.loads(c)
        except Exception:
            pass
    return None


def parse_entities(text: str, max_entities: int = 5) -> List[Tuple[str, str]]:
    obj = parse_json(text)
    if isinstance(obj, dict):
        obj = obj.get("entities") if isinstance(obj.get("entities"), list) else [obj]
    out, seen = [], set()
    for it in obj if isinstance(obj, list) else []:
        if isinstance(it, dict):
            e = str(it.get("entity") or it.get("name") or "").strip()
            t = str(it.get("type") or "other").strip().lower().replace(" ", "_")
        elif isinstance(it, str):
            e, t = it.strip(), "other"
        else:
            continue
        if t in ("lab_finding", "imaging_finding", "vital_sign"):
            t = "lab" if t != "imaging_finding" else "procedure"
        t = t if t in ENTITY_TYPES else "other"
        if e and e.lower() not in seen and len(e) <= 120:
            seen.add(e.lower())
            out.append((e, t))
    return out[:max_entities]


def _strs(v) -> List[str]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()]


def parse_policy(text: str) -> Optional[dict]:
    """Parse a generated policy. Returns {keywords, search_trajectories, temporal_ranges(raw list)} or None if the
    output is not a JSON object."""
    obj = parse_json(text)
    if not isinstance(obj, dict):
        return None
    tr = obj.get("temporal_ranges", [])
    if not isinstance(tr, list):
        tr = [tr] if tr else []
    return {"keywords": _strs(obj.get("keywords", [])),
            "search_trajectories": _strs(obj.get("search_trajectories", [])),
            "temporal_ranges": tr}



# =============================================================================== TRACE-CAP additions
# TRACE-CAP Pilot (frozen 124-patient subset). Two policy-prompt changes, used IDENTICALLY in LoRA training
# (code/build_corpus_cap.py) and inference (cap.py): (a) no "(type: ...)" in the user turn; (b) no temporal_ranges in
# the schema / target. Concept extraction prompt: drops standalone modifiers, trend and temporal words.
CONCEPT_SYSTEM_CAP = (
    "You are a clinical information-extraction assistant. You are given a summary of ONE patient's record and a "
    "clinician's question about that patient. List the clinical concepts the QUESTION asks about: conditions, "
    "medications, procedures or imaging, lab tests, symptoms, clinical findings, clinical events. Each concept must be "
    "a short clinical noun phrase copied from the question (you may expand an abbreviation using the summary, but never "
    "add concepts that the question does not mention). Leave out modifiers, trend and change words and time words: do "
    "NOT output words such as 'worsening', 'improvement', 'trend', 'change', 'progression', 'recent', 'latest', "
    "'first', 'last', 'initial', 'follow-up', 'history', 'status', 'management', 'independence' or any date, either "
    "alone or inside a concept (write 'renal function', not 'worsening renal function'). Respond with ONLY a JSON list "
    "(no extra text, no markdown fences) of 1 to 5 objects of the form "
    "{\"entity\": \"<concept from the question>\", \"type\": \"<type>\"}, where <type> is exactly one of: "
    + ", ".join(ENTITY_TYPES) + ".\n\n"
    "Examples:\n"
    "Question: What antibiotic was started for the pneumonia on 2019-02-03?\n"
    "[{\"entity\": \"antibiotic\", \"type\": \"medication\"}, {\"entity\": \"pneumonia\", \"type\": \"diagnosis\"}]\n"
    "Question: How did the creatinine trend after lisinopril was stopped?\n"
    "[{\"entity\": \"creatinine\", \"type\": \"lab\"}, {\"entity\": \"lisinopril\", \"type\": \"medication\"}]\n"
    "Question: Was there worsening of the patient's heart failure symptoms at the most recent visit?\n"
    "[{\"entity\": \"heart failure\", \"type\": \"diagnosis\"}]"
)

# words that cannot form a concept on their own (code-side filter after parsing; DESIGN §3)
CAP_NONCONCEPT_WORDS = {
    "worsening", "worsened", "worse", "improvement", "improving", "improved", "better", "trend", "trends", "trending",
    "change", "changes", "changed", "progression", "progressive", "recent", "recently", "latest", "last", "first",
    "initial", "follow", "up", "followup", "history", "status", "management", "independence", "independent",
    "stable", "stability", "new", "ongoing", "current", "prior", "previous", "subsequent", "date", "dates", "time",
    "visit", "visits", "day", "days", "week", "weeks", "month", "months", "year", "years", "patient", "patients",
    "overall", "course", "outcome", "outcomes", "level", "levels", "result", "results", "value", "values", "the", "a",
    "an", "of", "in", "on", "at", "to", "for", "and", "or", "with", "s", "patient's"}


def build_concept_messages_cap(question: str, summary: str) -> List[dict]:
    return _msgs(CONCEPT_SYSTEM_CAP, f"Patient summary:\n{summary.strip()}\n\nQuestion: {question.strip()}")


def is_concept_cap(phrase: str) -> bool:
    toks = re.findall(r"[a-z0-9']+", str(phrase or "").lower())
    toks = [t for t in toks if not re.fullmatch(r"\d+", t)]
    return any(t not in CAP_NONCONCEPT_WORDS for t in toks)


POLICY_SYSTEM_CAP = (
    "You are a clinical evidence-retrieval planning assistant for ONE specific patient.\n"
    "Patient summary:\n{summary}\n\n"
    "Given ONE clinical entity, respond with ONLY a JSON object (no extra text, no markdown fences) describing how to "
    "find the notes that document this entity in this patient's record. The JSON must have exactly these keys: "
    "\"keywords\" (3-8 short search terms that appear verbatim in the notes), \"search_trajectories\" (1-3 short "
    "search phrases)."
)


def build_policy_messages_cap(summary: str, entity_name: str) -> List[dict]:
    return _msgs(POLICY_SYSTEM_CAP.format(summary=summary.strip()), f"Entity: {entity_name.strip()}")


def build_policy_prompt_cap(summary: str, entity_name: str) -> str:
    """THE shared CAP builder (LoRA training == inference). Raw Llama-3 string (single BOS)."""
    return render_chat(build_policy_messages_cap(summary, entity_name))


def policy_target_text_cap(policy: dict) -> str:
    """CAP LoRA completion: {keywords, search_trajectories} (no temporal_ranges)."""
    return json.dumps({"keywords": list(policy.get("keywords") or []),
                       "search_trajectories": list(policy.get("search_trajectories") or [])}, ensure_ascii=False)


def parse_policy_cap(text: str) -> Optional[dict]:
    """-> {keywords, search_trajectories, temporal_ranges: []} or None (not a JSON object). Any generated
    temporal_ranges are ignored (CAP has no policy dates)."""
    obj = parse_json(text)
    if not isinstance(obj, dict):
        return None
    return {"keywords": _strs(obj.get("keywords", [])), "search_trajectories": _strs(obj.get("search_trajectories", [])),
            "temporal_ranges": [], "ignored_keys": sorted(set(obj) - {"keywords", "search_trajectories"})}


# =============================================================================== B. additions (this package)
def render_qwen25_no_system(messages: Sequence[dict]) -> str:
    """ChatML WITHOUT the template's injected default system message (Query2doc variant V3). Identical to
    render_qwen25 for conversations that start with a system turn; for user-first conversations the
    '<|im_start|>system\\nYou are Qwen, ...<|im_end|>\\n' block is simply absent."""
    out = ""
    for m in messages:
        out += f"{QWEN_IM_START}{m['role']}\n{m['content']}{QWEN_EOT}\n"
    return out + f"{QWEN_IM_START}assistant\n"


# ---- Query2doc (the frozen Query2doc pilot prompt (internal) text; 4 MS-MARCO demos, seed 42)
Q2D_INSTRUCTION = "Write a passage that answers the given query:"


def q2d_user_content(question: str, demos) -> str:
    """VERBATIM logic of q2d_prompt.user_content (paper Table 11 format)."""
    blocks = [Q2D_INSTRUCTION] + [f"Query: {d['query']}\nPassage: {d['passage']}" for d in demos] + \
             [f"Query: {question}\nPassage:"]
    return "\n\n".join(blocks)


def q2d_prompt(question: str, demos, variant: str) -> str:
    """Serialized prompt for each audited format (the generator receives this exact string, no template call).
    v0_original_user_turn  original single user turn; Qwen template injects its default system message (refuses)
    v1_chat_fewshot        system = instruction; each demo = user 'Query: q' / assistant passage; final user turn
    v2_raw_completion      original user-turn text as a raw completion prompt (no chat markup)
    v3_no_default_system   original single user turn, default system message REMOVED (smallest change)"""
    if variant == "v0_original_user_turn":
        return render_qwen25([{"role": "user", "content": q2d_user_content(question, demos)}])
    if variant == "v3_no_default_system":
        return render_qwen25_no_system([{"role": "user", "content": q2d_user_content(question, demos)}])
    if variant == "v1_chat_fewshot":
        m = [{"role": "system", "content": Q2D_INSTRUCTION}]
        for d in demos:
            m += [{"role": "user", "content": f"Query: {d['query']}"}, {"role": "assistant", "content": d["passage"]}]
        m.append({"role": "user", "content": f"Query: {question}"})
        return render_qwen25(m)
    if variant == "v2_raw_completion":
        return q2d_user_content(question, demos)
    raise ValueError(f"unknown Query2doc variant {variant}")


# ---- readers (preflight reader-check system prompts, unchanged)
READER_SYS_OPEN = ("You are a clinical question-answering assistant. You are given a question about ONE patient and, when "
                   "available, dated evidence excerpts from that patient's records in chronological order. Base your answer on "
                   "the excerpts; if they are insufficient, say so. Answer concisely (1-4 sentences). End with a final line "
                   "exactly in this format:\nFINAL ANSWER: <your concise answer>")
READER_SYS_MCQ = ("You are a clinical question-answering assistant. You are given a multiple-choice question about ONE patient "
                  "and, when available, dated evidence excerpts from that patient's discharge summaries in chronological order. "
                  "Respond with ONLY the letter (A, B, C, D or E) of the correct option.")
NO_EVIDENCE = "(No evidence excerpts are provided.)"


def reader_messages(dataset: str, question: str, evidence: Optional[str], history: Sequence[str] = (),
                    options: Optional[dict] = None) -> List[dict]:
    """Chat history = earlier CONTENT questions only (no answers, no source turns). The preflight reader check also showed the
    correct option text of earlier turns; that is a reference answer and is NOT shown here (documented change)."""
    ev = evidence if evidence else NO_EVIDENCE
    if dataset == "chat":
        hist = ("Earlier questions in this conversation:\n" + "\n".join(f"Q: {h}" for h in history) + "\n\n") if history else ""
        opts = "\n".join(f"{k}. {v}" for k, v in (options or {}).items())
        user = f"{hist}Evidence excerpts:\n{ev}\n\nQuestion: {question}\nOptions:\n{opts}\n\nAnswer with one letter."
        return [{"role": "system", "content": READER_SYS_MCQ}, {"role": "user", "content": user}]
    user = f"Evidence excerpts:\n{ev}\n\nQuestion: {question}"
    return [{"role": "system", "content": READER_SYS_OPEN}, {"role": "user", "content": user}]
