"""Teacher GENERATION (`leap teacher generate`): package port of the frozen 4-phase CAP teacher, without Modal.

Source: the frozen TRACE-CAP stage-1 generator (DeepSeek-R1-Distill-Qwen-32B; vLLM; 2 x 80 GB, tensor parallel 2,
max_model_len 131072, prefix caching). Prompts, parsers and validators are the VENDORED frozen modules
(`vendored/teacher_prompts.py` = MAP/REDUCE summary prompts, `vendored/cap_teacher_prompts.py` = MENTION/MERGE/POLICY),
byte-identical bodies (`leap check vendored`); the template hashes are in PROMPT_TEMPLATE_SHA256 and are written
to every patient's done.json. The phase logic below is a line-by-line port of the frozen `run_batch`:
  P1  summary MAP (12k-token windows; skipped for patients with a reused summary) + MENTIONS (6k-token windows)
  P2  summary REDUCE (3 candidates, strict validation, demo salvage, relaxed salvage) + BLOCK MERGE (<=250 items)
  P3  PATIENT MERGE (only if > 1 block; per type, chunks of <= 250 sorted by name)
  P4  POLICY (one call per canonical entity; source-visit excerpts <= 2,500 tokens)
Generation = the frozen capped two-phase scheme: think up to cap (stop at </think>), then prompt + think.rstrip() +
"\\n</think>\\n\\n" and answer up to cap; temperature 0.6, top_p 0.95, per-prompt seeds, one retry (seed + 100000) for
invalid outputs. Prompts are passed as TOKEN IDS encoded without special tokens (exactly as the frozen engine).
Dates and chunk ids are filled in code.

Differences to the frozen run (documented, none changes a prompt or a decoding parameter):
  * seeds follow the frozen formula evaluated on the batch actually processed; the default batch is ONE patient
    (--batch-patients 1), so a patient's outputs do not depend on which other patients are processed with it (the
    frozen run batched several patients, so its seeds differ; with sampling at T = 0.6 byte identity is not expected);
  * checkpoints = the exact-match generation cache (prompt sha256 + model + revision + decoding incl. seed), so a
    re-run resumes and skips every completed call; finished patients (done.json) are skipped unless --force;
  * existing summaries: the frozen run reused external Teacher summaries when present; here only with
    --reuse-summaries DIR (DIR/<pid>/summary.json); default = generate;
  * the patient's chunks are the package retrieval bundle (Chat: section-bounded `bundle_sections`), the timeline is
    <datasets>/<dataset>/bundle/<pid>/timeline.jsonl (visit_order 1..N, visit_datetime ISO for all three datasets;
    Chat/DS note text keeps its month-day-year dates, the [Visit | date] headers are ISO as in Forge).
Backends: local vLLM (`--tensor-parallel N`, default 2) or `--export`: every missing call is exported to
<exchange>/teacher_<dataset>_<group>/ batches (one batch per decoding group), run with `leap offload run` on a
2 x 80 GB machine, imported with `leap offload import`, and `teacher generate --export` is re-run; each round
advances to the next dependent step (at most ~16 rounds: 4 phases x think/answer x first attempt/retry).
Outputs: <out>/<pid>/{summary.json, entities.jsonl, policies.jsonl, expressions.jsonl, done.json, teacher_raw/raw.json}
(the verified `leap teacher import` format). teacher_raw contains think traces: restricted, keep private.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Sequence

from . import LABEL, LEGACY_LABEL, __version__
from .common import TraceCapError, ensure_dir, log, read_jsonl, sha256_obj, write_json
from .exchange import GenCache, decode_params, export_jobs, gen_key

MAX_LEN = 131072
WINDOW_TOKENS = 12000          # summary map windows
MENTION_WINDOW_TOKENS = 6000   # CAP mention windows
POLICY_NOTE_TOKENS = 2500      # context budget per policy call (NOT an entity cap)
VISIT_EXCERPT_TOKENS = 700     # longer source visits are shown as an excerpt around the mention
MERGE_ITEMS = 250
CAPS = {"map": (1536, 3000), "reduce": (2048, 6000), "mention": (1024, 6000), "merge": (1024, 3000),
        "policy": (512, 600)}
N_REDUCE_CANDIDATES = 3
SEED = 20261201
TEMPERATURE, TOP_P = 0.6, 0.95
ENGINE = {"dtype": "bfloat16", "max_model_len": MAX_LEN, "gpu_memory_utilization": 0.92, "enable_prefix_caching": True,
          "seed": 0, "max_num_seqs": 128, "tensor_parallel_size": 2}   # frozen engine (2 x 80 GB)
THINK_SEP = "\n</think>\n\n"


def engine_settings(S, tensor_parallel: Optional[int] = None) -> dict:
    """vLLM engine for the teacher from the machine profile (hardware only; v0.4.0 Part C4):
    resources.teacher_tensor_parallel (frozen 2), teacher_max_model_len (frozen 131072; machine_large_gpu: the measured
    1 x 80 GB KV capacity), teacher_max_num_seqs (frozen 128), gpu_memory_utilization = gpu_budget_gib / device GiB
    (frozen 0.92 when the profile has no budget). Model, revision, bf16, prompts, decoding and phase logic never change."""
    from .memory import vllm_utilization
    p = (lambda k, d=None: S.p(f"resources.{k}", d)) if hasattr(S, "p") else (lambda k, d=None: d)
    eng = dict(ENGINE)
    eng["tensor_parallel_size"] = int(tensor_parallel or p("teacher_tensor_parallel") or ENGINE["tensor_parallel_size"])
    eng["max_model_len"] = int(p("teacher_max_model_len") or MAX_LEN)
    eng["max_num_seqs"] = int(p("teacher_max_num_seqs") or ENGINE["max_num_seqs"])
    u = vllm_utilization(S) if hasattr(S, "p") and (p("gpu_budget_gib") or p("vllm_gpu_memory_utilization")) else None
    if u:
        eng["gpu_memory_utilization"] = u
    if hasattr(S, "p"):
        from .memory import vllm_kernel_kwargs
        eng.update(vllm_kernel_kwargs(S))
    return eng


def request_context(n_prompt_tokens: int, kind: str, n_sep_tokens: int = 4) -> int:
    """Context one request needs: prompt + think cap + '</think>' separator + answer cap (the two-phase scheme feeds
    prompt + think into the answer call). Never truncated, never reduced: requests above max_model_len are routed."""
    return int(n_prompt_tokens) + CAPS[kind][0] + n_sep_tokens + CAPS[kind][1]
PROMPT_FORMAT = "token_ids_no_special"   # prompts are tokenized with add_special_tokens=False (frozen engine)


def _vendored():
    """Import the vendored prompt modules (teacher_prompts needs pydantic: available in the `infer` environment)."""
    from .vendored import cap_teacher_prompts as C
    from .vendored import teacher_prompts as T
    return T, C


def template_sha() -> Dict[str, str]:
    """sha256 of every frozen prompt template string, computed from the vendored module SOURCE (no import, so it also
    works without pydantic)."""
    import ast
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendored")
    out = {}
    for fn, names, pre in (("teacher_prompts.py", ("MAP_PROMPT", "REDUCE_PROMPT", "POLICY_PROMPT"), "demo."),
                           ("cap_teacher_prompts.py", ("MENTION_PROMPT", "MERGE_PROMPT", "POLICY_PROMPT"), "cap.")):
        tree = ast.parse(open(os.path.join(d, fn), encoding="utf-8").read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in names:
                val = ast.literal_eval(node.value)
                out[pre + node.targets[0].id] = hashlib.sha256(val.encode("utf-8")).hexdigest()
    return out


PROMPT_TEMPLATE_SHA256 = template_sha()
USED_TEMPLATES = ("demo.MAP_PROMPT", "demo.REDUCE_PROMPT", "cap.MENTION_PROMPT", "cap.MERGE_PROMPT", "cap.POLICY_PROMPT")


class Pending(Exception):
    """Raised when a phase needs generation results that are not available yet (export mode)."""


# ====================================================================== engine
class TeacherEngine:
    """Two-phase capped generation with the exact-match generation cache. Local vLLM (export=False) or export."""

    def __init__(self, S, export: bool = False, tensor_parallel: Optional[int] = None, cache_root: Optional[str] = None,
                 tokenizer=None, query_tokenizer=None, llm=None):
        m = S.model("teacher")
        self.model = m
        self.model_id, self.revision = m["id"], m.get("revision")
        self.export = export
        self.cache = GenCache(cache_root or S.path("runs"), self.model_id)
        self.misses: Dict[str, dict] = {}
        self.n_generated = 0
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self.tok = tokenizer
        if query_tokenizer is None:
            from transformers import AutoTokenizer
            q = S.model("query_encoder")
            query_tokenizer = AutoTokenizer.from_pretrained(q["id"], revision=q.get("revision"))
        self.qtok = query_tokenizer
        self.llm = llm
        self.engine_kwargs = engine_settings(S, tensor_parallel)
        tensor_parallel = self.engine_kwargs["tensor_parallel_size"]
        self.max_model_len = self.engine_kwargs["max_model_len"]
        self.route_to = S.p("resources.teacher_route_to") if hasattr(S, "p") else None
        self.profile = S.p("profile") if hasattr(S, "p") else None
        from .execfp import fingerprint, lock_sha
        self.exec = fingerprint(S, "generation", model=self.model_id, revision=self.revision, dtype="bfloat16",
                                tensor_parallel=tensor_parallel, max_num_seqs=self.engine_kwargs["max_num_seqs"],
                                max_model_len=self.max_model_len, adapter_mode="none",
                                flashinfer_autotune=self.engine_kwargs.get("enable_flashinfer_autotune", "vllm-default"),
                                gpu_memory_utilization=self.engine_kwargs["gpu_memory_utilization"])
        self.exec_sha = lock_sha(self.exec)
        self.guard = None                      # ExecGuard(out_root, f"teacher_{dataset}") set by generate()
        self.n_sep = None
        if not export and llm is None:
            from vllm import LLM
            if S.m("precision.quantization") not in (None, "none"):
                raise TraceCapError("quantized generation is not implemented in the protocol path")
            from .memory import preflight, vllm_spawn_environment
            self.preflight = preflight(S, "vllm:teacher", tp=tensor_parallel)
            vllm_spawn_environment()
            t0 = time.time()
            self.llm = LLM(model=self.model_id, revision=self.revision, **self.engine_kwargs)
            log(f"teacher {self.model_id}@{str(self.revision)[:8]} loaded in {time.time() - t0:.0f}s "
                f"(tensor_parallel={tensor_parallel})")

    # ------------------------------------------------------------ frozen helpers
    def base(self, user: str) -> str:
        b = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        if not b.rstrip().endswith("<think>"):
            b = b + "<think>\n"
        return b

    def ntok(self, s: str) -> int:
        return len(self.tok.encode(s, add_special_tokens=False))

    def qntok(self, s: str) -> int:
        return len(self.qtok(s, add_special_tokens=True)["input_ids"])

    # ------------------------------------------------------------ cached completion
    @staticmethod
    def _dec(kind: str, step: int, seed: int) -> dict:
        if step == 1:
            return {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": CAPS[kind][0], "stop": ["</think>"],
                    "seed": seed, "repetition_penalty": None}
        return {"temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": CAPS[kind][1], "stop": None, "seed": seed,
                "repetition_penalty": None}

    def complete(self, prompts: Sequence[str], decs: Sequence[dict], kinds: Sequence[str], step: int) -> List[Optional[dict]]:
        out: List[Optional[dict]] = [None] * len(prompts)
        todo = []
        if self.guard is not None and self.llm is not None:   # live engine first: never adopt another profile's cache
            self.guard.check(self.exec, source="teacher engine")
        for i, (p, d) in enumerate(zip(prompts, decs)):
            k = gen_key(p, self.model_id, self.revision, None, d)
            hit = self.cache.get(k)
            if hit is not None:
                if self.guard is not None:
                    self.guard.check(hit.get("exec"), source="teacher generation-cache hit")
                out[i] = hit
            else:
                todo.append((i, k))
        if not todo:
            return out
        if self.llm is None:                       # export mode: collect misses grouped by decoding (minus seed)
            for i, k in todo:
                d = decs[i]
                g = f"{kinds[i]}_step{step}"
                grp = self.misses.setdefault(g, {"decoding": {**d, "seed": None}, "jobs": {}})
                grp["jobs"][k[:24]] = {"job_id": k[:24], "prompt": prompts[i], "seed": d["seed"],
                                       "meta": {"kind": kinds[i], "step": step}}
            return out
        SamplingParams = getattr(self.llm, "sampling_params_factory", None)   # test engines provide their own
        if SamplingParams is None:
            from vllm import SamplingParams
        sps = [SamplingParams(temperature=decs[i]["temperature"], top_p=decs[i]["top_p"], max_tokens=decs[i]["max_tokens"],
                              stop=decs[i]["stop"], seed=decs[i]["seed"]) for i, _ in todo]
        ids = [{"prompt_token_ids": self.tok.encode(prompts[i], add_special_tokens=False)} for i, _ in todo]
        t0 = time.time()
        res = self.llm.generate(ids, sps, use_tqdm=False)
        dt = time.time() - t0
        for (i, k), r in zip(todo, res):
            o = r.outputs[0]
            rec = {"text": o.text, "n_prompt_tokens": len(r.prompt_token_ids), "n_output_tokens": len(o.token_ids),
                   "finish_reason": o.finish_reason, "model": self.model_id, "revision": self.revision,
                   "decoding": decode_params(decs[i]), "batch_seconds": round(dt, 3), "source": "teacher_generate",
                   "exec": self.exec, "exec_sha256": self.exec_sha}
            self.cache.put(k, rec)
            out[i] = {**rec, "key": k}
        self.n_generated += len(todo)
        return out

    def gen(self, jobs):
        """jobs: list of (user, kind, seed) -> (results, wall). Frozen two-phase scheme. Raises Pending (export)."""
        if not jobs:
            return [], 0.0
        t0 = time.time()
        bases = [self.base(u) for u, _, _ in jobs]
        kinds = [k for _, k, _ in jobs]
        self.check_context(bases, kinds)
        r1 = self.complete(bases, [self._dec(k, 1, s) for _, k, s in jobs], kinds, 1)
        if any(r is None for r in r1):
            raise Pending(f"{sum(r is None for r in r1)} think calls pending")
        thinks = [r["text"] for r in r1]
        p2 = [b + t.rstrip() + "\n</think>\n\n" for b, t in zip(bases, thinks)]
        r2 = self.complete(p2, [self._dec(k, 2, s) for _, k, s in jobs], kinds, 2)
        if any(r is None for r in r2):
            raise Pending(f"{sum(r is None for r in r2)} answer calls pending")
        out = []
        for i, (_, k, s) in enumerate(jobs):
            out.append({"kind": k, "think": thinks[i], "text": r2[i]["text"].strip(),
                        "think_tokens": r1[i].get("n_output_tokens"),
                        "think_capped": r1[i].get("finish_reason") == "length",
                        "answer_tokens": r2[i].get("n_output_tokens"), "input_tokens": self.ntok(bases[i]),
                        "answer_finish": r2[i].get("finish_reason"), "seed": s,
                        "prompt_sha256": hashlib.sha256(bases[i].encode("utf-8")).hexdigest()})
        return out, time.time() - t0

    def check_context(self, bases: Sequence[str], kinds: Sequence[str]) -> None:
        """Pre-flight: every request must fit max_model_len with its FULL generation budget; otherwise stop before any
        call (ResourceError, exit 3) and name the profile to route to. Prompts are never truncated."""
        from .memory import ResourceError
        if self.n_sep is None:
            self.n_sep = self.ntok(THINK_SEP) + 2
        worst = max(((request_context(self.ntok(b), k, self.n_sep), k) for b, k in zip(bases, kinds)), default=(0, None))
        if worst[0] > self.max_model_len:
            raise ResourceError(
                f"teacher {worst[1]} request needs {worst[0]} tokens of context (prompt + think cap + answer cap) > "
                f"max_model_len {self.max_model_len} of profile '{self.profile}'. Route this patient to "
                f"{self.route_to or 'configs/machine_2x80gb.yaml (tensor parallel 2, max_model_len 131072)'}; "
                f"prompts and generation budgets are never reduced (see `leap teacher context`).")

    def gen_retry(self, jobs, validate):
        """validate(i, text) -> parsed or None. One retry (seed + 100000) for invalid outputs."""
        res, w1 = self.gen(jobs)
        vals = [validate(i, r["text"]) for i, r in enumerate(res)]
        for r in res:
            r["attempt"] = 1
        bad = [i for i, v in enumerate(vals) if v is None]
        w2 = 0.0
        if bad:
            res2, w2 = self.gen([(jobs[i][0], jobs[i][1], jobs[i][2] + 100000) for i in bad])
            for i, r in zip(bad, res2):
                r["attempt"] = 2
                r["first_attempt"] = {k: res[i][k] for k in ("text", "think_tokens", "answer_tokens", "input_tokens",
                                                             "think_capped", "answer_finish")}
                res[i], vals[i] = r, validate(i, r["text"])
        return res, vals, w1 + w2

    def export_misses(self, exchange_root: str, dataset: str, group: str) -> List[dict]:
        out = []
        for g, grp in sorted(self.misses.items()):
            d = os.path.join(exchange_root, f"teacher_{dataset}_{group}_{g}")
            exp = export_jobs(d, f"teacher:{g}", list(grp["jobs"].values()), self.model, grp["decoding"],
                              extra={"prompt_format": PROMPT_FORMAT, "engine": self.engine_kwargs,
                                     "offload_hint": "leap offload run --batch-dir DIR --tensor-parallel "
                                                     f"{self.engine_kwargs['tensor_parallel_size']} --max-model-len "
                                                     f"{self.engine_kwargs['max_model_len']}"})
            out.append({"batch_dir": d, "n_jobs": exp["n_jobs"], "group": g})
        return out


# ====================================================================== patient data
def load_patient(datasets_root: str, dataset: str, pid: str, ntok) -> dict:
    """Timeline (visits 1..N) + retrieval chunks of one patient, as the frozen generator expects."""
    from .data import BUNDLE_DIR, PatientBundle
    tp = os.path.join(datasets_root, dataset, "bundle", str(pid), "timeline.jsonl")
    if not os.path.exists(tp):                     # fall back to the retrieval bundle directory (e.g. synthetic Chat)
        tp = os.path.join(datasets_root, dataset, BUNDLE_DIR[dataset], str(pid), "timeline.jsonl")
    if not os.path.exists(tp):
        raise TraceCapError(f"timeline missing for {dataset}/{pid}: {tp}")
    vis = sorted(read_jsonl(tp), key=lambda v: int(v["visit_order"]))
    orders = [int(v["visit_order"]) for v in vis]
    if orders != list(range(1, len(vis) + 1)):
        raise TraceCapError(f"{dataset}/{pid}: visit_order must be 1..N (got {orders[:5]}...)")
    for v in vis:
        if not v.get("visit_datetime") and (v.get("datetime") or v.get("date")):
            v["visit_datetime"] = v.get("datetime") or v.get("date")   # synthetic fixtures; real timelines carry it
        if not str(v.get("visit_datetime") or "")[:10]:
            raise TraceCapError(f"{dataset}/{pid}: visit {v['visit_order']} has no visit_datetime")
    chunks = PatientBundle(datasets_root, dataset, pid).chunks
    return {"vis": vis, "chunks": chunks}


def _windows(ntoks: List[int], cap: int) -> List[List[int]]:
    wins, cur, cur_n = [], [], 0
    for i, n in enumerate(ntoks):
        if cur and cur_n + n > cap:
            wins.append(cur); cur, cur_n = [], 0
        cur.append(i); cur_n += n + 2
    if cur:
        wins.append(cur)
    return wins


def run_batch(E: TeacherEngine, patients: Dict[str, dict], existing_summaries: Dict[str, dict], tag: str,
              out_root: str, label: str = LEGACY_LABEL) -> dict:   # legacy label retained (teacher_sha256)
    """Port of the frozen run_batch for the patients in `patients` (pid -> load_patient()). Raises Pending in export
    mode when a phase still needs results; completed calls are always taken from the generation cache."""
    T, C = _vendored()
    t_all = time.time()
    pids = list(patients)
    walls = {}
    pts = {}
    for p in pids:
        vis, chunks = patients[p]["vis"], patients[p]["chunks"]
        rend = [T.render_visit(v) for v in vis]
        ntoks = [E.ntok(r) for r in rend]
        byv: Dict[int, List[dict]] = {}
        for c in chunks:
            byv.setdefault(int(c["visit_order"]), []).append(c)
        pts[p] = dict(vis=vis, rend=rend, ntoks=ntoks, wins=_windows(ntoks, WINDOW_TOKENS),
                      mwins=_windows(ntoks, MENTION_WINDOW_TOKENS),
                      d0=str(vis[0]["visit_datetime"])[:10], d1=str(vis[-1]["visit_datetime"])[:10],
                      vtext={int(v["visit_order"]): str(v["text"]) for v in vis},
                      vlow={int(v["visit_order"]): " ".join(str(v["text"]).lower().split()) for v in vis},
                      corpus=" ".join(" ".join(str(v["text"]).lower().split()) for v in vis),
                      dates={int(v["visit_order"]): str(v["visit_datetime"])[:10] for v in vis}, chunks_by_visit=byv)
        log(f"[teacher] {p}: {len(vis)} visits, {sum(ntoks)} tokens, {len(pts[p]['wins'])} map windows, "
            f"{len(pts[p]['mwins'])} mention windows, summary {'reused' if p in existing_summaries else 'generate'}")

    # ================================================================ P1 map + mentions
    jobs, meta = [], []
    for p in pids:
        P = pts[p]
        if p not in existing_summaries:
            for k, w in enumerate(P["wins"]):
                notes = "\n\n".join(P["rend"][i] for i in w)
                jobs.append((T.fill(T.MAP_PROMPT, A=P["vis"][w[0]]["visit_order"], B=P["vis"][w[-1]]["visit_order"],
                                    N=len(P["vis"]), NOTES=notes), "map", SEED + len(jobs)))
                meta.append(("map", p, k))
        for k, w in enumerate(P["mwins"]):
            notes = "\n\n".join(P["rend"][i] for i in w)
            lo, hi = P["vis"][w[0]]["visit_order"], P["vis"][w[-1]]["visit_order"]
            jobs.append((C.fill(C.MENTION_PROMPT, A=lo, B=hi, N=len(P["vis"]), NOTES=notes), "mention",
                         SEED + 50000 + len(jobs)))
            meta.append(("mention", p, k))

    def v1(i, text):
        kind, p, k = meta[i]
        if kind == "map":
            try:
                return T.WindowOut(**T.parse_json(text)).model_dump()
            except Exception:
                return None
        w = pts[p]["mwins"][k]
        ms, st = C.parse_mentions(text, pts[p]["vis"][w[0]]["visit_order"], pts[p]["vis"][w[-1]]["visit_order"])
        return {"mentions": ms, "parse": st} if ms else None
    res1, vals1, walls["p1"] = E.gen_retry(jobs, v1)
    maps = {p: [] for p in pids}
    mentions = {p: [] for p in pids}
    mstats = {p: {"windows": 0, "windows_failed": 0, "lines": 0, "bad_format": 0, "visit_out_of_window": 0} for p in pids}
    for (kind, p, k), r, v in zip(meta, res1, vals1):
        if kind == "map":
            if v is not None:
                maps[p].append(v)
        else:
            mstats[p]["windows"] += 1
            if v is None:
                mstats[p]["windows_failed"] += 1
                continue
            for a in ("lines", "bad_format", "visit_out_of_window"):
                mstats[p][a] += v["parse"][a]
            for m in v["mentions"]:
                mentions[p].append({**m, "window": k})

    # ---------------- window concepts -> patient concept items (identical normalised concept names)
    items = {}
    for p in pids:
        P = pts[p]
        it = {}
        for m in mentions[p]:
            m["grounded_in_visit"] = " ".join(m["mention_text"].lower().split()) in P["vlow"].get(m["visit_order"], "")
            key = C.norm_expr(m["concept"])
            if not key:
                continue
            x = it.setdefault(key, {"key": key, "names": {}, "types": {}, "surface": [], "mentions": [],
                                    "first_visit": m["visit_order"]})
            x["names"][m["concept"]] = x["names"].get(m["concept"], 0) + 1
            x["types"][m["type"]] = x["types"].get(m["type"], 0) + 1
            if m["mention_text"] not in x["surface"]:
                x["surface"].append(m["mention_text"])
            x["mentions"].append(m)
            x["first_visit"] = min(x["first_visit"], m["visit_order"])
        lst = sorted(it.values(), key=lambda x: (x["first_visit"], x["key"]))
        for x in lst:
            x["name"] = max(x["names"].items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
            x["type"] = max(x["types"].items(), key=lambda kv: kv[1])[0]
            x["surface"] = sorted(x["surface"], key=lambda s: -sum(1 for m in x["mentions"] if m["mention_text"] == s))
        items[p] = lst

    # ================================================================ P2 reduce + block merge
    def uf_find(par, a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    blocks = {p: [list(range(i, min(i + MERGE_ITEMS, len(items[p])))) for i in range(0, len(items[p]), MERGE_ITEMS)]
              for p in pids}
    jobs, meta2 = [], []
    for p in pids:
        if p in existing_summaries:
            continue
        ws = [f"### Window {k + 1}\n" + json.dumps(m, ensure_ascii=False) for k, m in enumerate(maps[p])]
        u = T.fill(T.REDUCE_PROMPT, N=len(pts[p]["vis"]), D0=pts[p]["d0"], D1=pts[p]["d1"], WINDOWS="\n\n".join(ws))
        for c in range(N_REDUCE_CANDIDATES):
            jobs.append((u, "reduce", SEED + 7000 + len(jobs))); meta2.append(("reduce", p, c))
    for p in pids:
        for b, idx in enumerate(blocks[p]):
            if len(idx) < 2:
                continue
            its = [{"name": items[p][i]["name"], "type": items[p][i]["type"], "surface": items[p][i]["surface"]}
                   for i in idx]
            jobs.append((C.fill(C.MERGE_PROMPT, SCOPE=f"block {b + 1} of {len(blocks[p])}",
                                ITEMS=C.render_merge_items(its)), "merge", SEED + 30000 + len(jobs)))
            meta2.append(("merge", p, b))

    def v_red(text, strict=True):
        try:
            r = T.ReduceOut(**T.parse_json(text)).model_dump()
        except Exception:
            return None
        wc = T.summary_word_count(r)
        r["_word_count"] = wc
        if strict and not (300 <= wc <= 600 and 15 <= len(r["entities"]) <= 40):
            return None
        return r

    def v2(i, text):
        kind, p, b = meta2[i]
        if kind == "reduce":
            return v_red(text)
        return C.parse_merge(text, len(blocks[p][b]))
    res2, vals2, walls["p2"] = E.gen_retry(jobs, v2)
    salv = {}
    for i, (kind, p, b) in enumerate(meta2):   # reduce salvage (demo rule): schema-valid candidate w/ most words
        if kind == "reduce" and vals2[i] is None:
            cands = [v_red(res2[i]["text"], strict=False)]
            if res2[i].get("first_attempt"):
                cands.append(v_red(res2[i]["first_attempt"]["text"], strict=False))
            cands = [c for c in cands if c is not None]
            salv[i] = max(cands, key=lambda c: c["_word_count"]) if cands else None
    summaries = {}
    for p in pids:
        if p in existing_summaries:
            summaries[p] = {**existing_summaries[p], "cap_summary_source": "existing Teacher summary (reused)"}
    for p in pids:
        if p in summaries:
            continue
        idx = [i for i, m in enumerate(meta2) if m[0] == "reduce" and m[1] == p]
        good = [i for i in idx if vals2[i] is not None]
        if good:
            r, strict_ok, ch = vals2[good[0]], True, good[0]
        else:
            sv = [(i, salv.get(i)) for i in idx if salv.get(i) is not None]
            salvage_kind = "demo_salvage"
            if not sv:   # frozen DEVIATION D1: relaxed salvage — summary fields only (CAP ignores the reduce entities)
                from typing import List as _L

                class _Relaxed(T.ReduceOut):
                    entities: _L[T.Ent] = []
                for i in idx:
                    for txt in [res2[i]["text"]] + ([res2[i]["first_attempt"]["text"]] if res2[i].get("first_attempt") else []):
                        try:
                            o = T.parse_json(txt)
                            o = {**o, "entities": []} if isinstance(o, dict) else o
                            rr = _Relaxed(**o).model_dump()
                            rr["_word_count"] = T.summary_word_count(rr)
                            sv.append((i, rr))
                        except Exception:
                            pass
                salvage_kind = "relaxed_summary_fields_only"
            if not sv:
                log(f"[teacher] REDUCE FAILED for {p}")
                continue
            ch, r = max(sv, key=lambda t: t[1]["_word_count"]); strict_ok = False
            log(f"[teacher] {p}: summary via {salvage_kind}")
        summaries[p] = {"label": label, "pid": p, "summary_text": T.render_summary(r), "sections": {
            "background": r["background"], "main_problems": r["main_problems"],
            "key_hospital_course": r["key_hospital_course"], "recent_status": r["recent_status"]},
            "key_dates": r["key_dates"], "word_count": r["_word_count"], "summary_valid_strict": strict_ok,
            "chosen_candidate": idx.index(ch), "n_visits": len(pts[p]["vis"]), "date_start": pts[p]["d0"],
            "date_end": pts[p]["d1"], "teacher": E.model_id, "n_windows": len(pts[p]["wins"]),
            "cap_summary_source": "generated with trace_demo MAP/REDUCE prompts"}
    par = {p: list(range(len(items[p]))) for p in pids}
    gname = {p: {} for p in pids}
    merge_stats = {p: {"block_calls": 0, "block_failed": 0, "block_groups": 0, "patient_calls": 0,
                       "patient_failed": 0, "patient_groups": 0} for p in pids}
    for i, (kind, p, b) in enumerate(meta2):
        if kind != "merge":
            continue
        merge_stats[p]["block_calls"] += 1
        if vals2[i] is None:
            merge_stats[p]["block_failed"] += 1; continue
        for g in vals2[i]:
            mem = [blocks[p][b][k - 1] for k in g["members"]]
            merge_stats[p]["block_groups"] += 1
            for m in mem[1:]:
                par[p][uf_find(par[p], m)] = uf_find(par[p], mem[0])
            gname[p][uf_find(par[p], mem[0])] = g["name"]

    def groups_of(p):
        gs = {}
        for i in range(len(items[p])):
            gs.setdefault(uf_find(par[p], i), []).append(i)
        return gs

    # ================================================================ P3 patient merge (only if > 1 block)
    pm_chunks = {}
    for p in pids:
        if len(blocks[p]) <= 1:
            continue
        ents = []
        for root, mem in groups_of(p).items():
            types = {}
            for i in mem:
                for t, c in items[p][i]["types"].items():
                    types[t] = types.get(t, 0) + c
            nm = gname[p].get(root) or items[p][mem[0]]["name"]
            surf = []
            for i in mem:
                for s in items[p][i]["surface"]:
                    if s not in surf:
                        surf.append(s)
            ents.append({"root": root, "name": nm, "type": max(types.items(), key=lambda kv: kv[1])[0], "surface": surf})
        bytype = {}
        for e in ents:
            bytype.setdefault(e["type"], []).append(e)
        ch = []
        for t, es in sorted(bytype.items()):
            es = sorted(es, key=lambda e: C.norm_expr(e["name"]))
            for k in range(0, len(es), MERGE_ITEMS):
                if len(es[k:k + MERGE_ITEMS]) >= 2:
                    ch.append(es[k:k + MERGE_ITEMS])
        pm_chunks[p] = ch
    jobs, meta3 = [], []
    for p, ch in pm_chunks.items():
        for c, es in enumerate(ch):
            jobs.append((C.fill(C.MERGE_PROMPT, SCOPE=f"whole record, {es[0]['type']} concepts, part {c + 1}",
                                ITEMS=C.render_merge_items(es)), "merge", SEED + 40000 + len(jobs)))
            meta3.append((p, c))
    res3, vals3, walls["p3"] = E.gen_retry(jobs, lambda i, t: C.parse_merge(t, len(pm_chunks[meta3[i][0]][meta3[i][1]])))
    for i, (p, c) in enumerate(meta3):
        merge_stats[p]["patient_calls"] += 1
        v = vals3[i]
        if v is None:
            merge_stats[p]["patient_failed"] += 1; continue
        es = pm_chunks[p][c]
        for g in v:
            roots = [es[k - 1]["root"] for k in g["members"]]
            merge_stats[p]["patient_groups"] += 1
            for r_ in roots[1:]:
                par[p][uf_find(par[p], r_)] = uf_find(par[p], roots[0])
            gname[p][uf_find(par[p], roots[0])] = g["name"]

    # ---------------- canonical entities (dates + chunk ids in code)
    entities = {}
    for p in pids:
        P = pts[p]
        out = []
        for root, mem in groups_of(p).items():
            ms = [m for i in mem for m in items[p][i]["mentions"]]
            types = {}
            for m in ms:
                types[m["type"]] = types.get(m["type"], 0) + 1
            cname = gname[p].get(root) or items[p][mem[0]]["name"]
            al, seen = [], {C.norm_expr(cname)}
            cand = [m["mention_text"] for m in ms] + [items[p][i]["name"] for i in mem]
            for s in cand:
                n = C.norm_expr(s)
                if n and n not in seen and " ".join(s.lower().split()) in P["corpus"]:
                    seen.add(n); al.append(s)
            occ = {}
            for m in sorted(ms, key=lambda m: (m["visit_order"], not m["grounded_in_visit"])):
                k = (m["visit_order"], m["assertion"])
                if k in occ:
                    continue
                ml = " ".join(m["mention_text"].lower().split())
                cid = None
                for c in P["chunks_by_visit"].get(m["visit_order"], []):
                    if ml and ml in " ".join(c["text"].lower().split()):
                        cid = c["chunk_id"]; break
                occ[k] = {"visit_order": m["visit_order"], "date": P["dates"][m["visit_order"]],
                          "assertion": m["assertion"], "mention_text": m["mention_text"], "chunk_id": cid}
            occs = sorted(occ.values(), key=lambda o: (o["visit_order"], o["assertion"]))
            out.append({"canonical_name": cname, "entity_type": max(types.items(), key=lambda kv: kv[1])[0],
                        "aliases": al, "occurrences": occs, "n_mentions": len(ms), "first_visit": occs[0]["visit_order"]})
        out.sort(key=lambda e: (e["first_visit"], C.norm_expr(e["canonical_name"])))
        for k, e in enumerate(out):
            e["canonical_entity_id"] = f"{p}_E{k:04d}"
        entities[p] = out

    # ================================================================ P4 policies
    jobs4, meta4, ecorp = [], [], {}
    for p in pids:
        if p not in summaries:
            continue
        P = pts[p]
        for e in entities[p]:
            vos = sorted({o["visit_order"] for o in e["occurrences"]})
            ecorp[e["canonical_entity_id"]] = " ".join(P["vlow"][v] for v in vos)
            order = [vos[0], vos[-1]]
            for a in ("confirmed", "suspected", "negated", "historical"):
                for o in e["occurrences"]:
                    if o["assertion"] == a:
                        order.append(o["visit_order"]); break
            rest = [v for v in vos if v not in order]
            if rest:
                step = max(1, len(rest) // 12)
                order += rest[::step] + rest
            sel, used, seen = [], 0, set()
            for v in order:
                if v in seen:
                    continue
                seen.add(v)
                hdr = f"[Visit {v} | {str(P['vis'][v - 1]['visit_datetime'])[:16]}]\n"
                txt = P["vtext"][v].strip()
                nt = P["ntoks"][v - 1]
                if nt > VISIT_EXCERPT_TOKENS:
                    mt = next((o["mention_text"] for o in e["occurrences"] if o["visit_order"] == v), "")
                    pos = max(0, txt.lower().find(mt.lower())) if mt else 0
                    span = int(len(txt) * VISIT_EXCERPT_TOKENS / nt)
                    s0 = max(0, pos - span // 2)
                    txt = ("..." if s0 > 0 else "") + txt[s0:s0 + span] + ("..." if s0 + span < len(txt) else "")
                    nt = VISIT_EXCERPT_TOKENS
                if sel and used + nt > POLICY_NOTE_TOKENS:
                    continue
                sel.append((v, hdr + txt)); used += nt
                if used >= POLICY_NOTE_TOKENS:
                    break
            sel.sort()
            acount = {}
            for o in e["occurrences"]:
                acount[o["assertion"]] = acount.get(o["assertion"], 0) + 1
            u = C.fill(C.POLICY_PROMPT, N=len(P["vis"]), SUMMARY=summaries[p]["summary_text"], ENTITY=e["canonical_name"],
                       TYPE=e["entity_type"], ALIASES=", ".join(json.dumps(a) for a in e["aliases"][:12]) or "(entity name only)",
                       ASSERTIONS=", ".join(f"{a} x{c}" for a, c in sorted(acount.items())), NVIS=len(vos),
                       NOTES="\n\n".join(t for _, t in sel))
            jobs4.append((u, "policy", SEED + 20000 + len(jobs4)))
            meta4.append((p, e["canonical_entity_id"], [v for v, _ in sel]))

    def v4(i, text):
        pol, info = C.validate_policy(C.parse_json(text), ecorp[meta4[i][1]], E.qntok)
        return pol
    res4, vals4, walls["p4"] = E.gen_retry(jobs4, v4)
    policies = {p: {} for p in pids}
    praw = {p: [] for p in pids}
    for i, (p, eid, shown) in enumerate(meta4):
        _, info = C.validate_policy(C.parse_json(res4[i]["text"]), ecorp[eid], E.qntok)
        praw[p].append({"entity_id": eid, "shown_visits": shown, "info": info, **res4[i]})
        if vals4[i] is not None:
            policies[p][eid] = {**vals4[i], "attempts": res4[i]["attempt"], "check": info}

    # ---------------- write per-patient outputs (teacher import format)
    stats = {}
    for p in pids:
        d = os.path.join(out_root, str(p))
        ensure_dir(os.path.join(d, "teacher_raw"))
        prov = {"generator": f"leap {__version__} teacher generate (port of the frozen CAP stage-1 teacher)",
                "model": E.model_id, "revision": E.revision, "prompt_template_sha256": {k: PROMPT_TEMPLATE_SHA256[k]
                                                                                       for k in USED_TEMPLATES},
                "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "caps": CAPS, "seed_base": SEED},
                "engine": E.engine_kwargs, "prompt_format": PROMPT_FORMAT, "batch": tag}
        if p not in summaries:
            st = {"pid": p, "failure": "no summary", **prov}
            write_json(os.path.join(d, "done.json"), st); stats[p] = st; continue
        qx = C.finalise_expressions(entities[p], policies[p])
        write_json(os.path.join(d, "summary.json"), summaries[p])
        with open(os.path.join(d, "entities.jsonl"), "w", encoding="utf-8") as f:
            for e in entities[p]:
                f.write(json.dumps({"label": label, "pid": p, **e}, ensure_ascii=False) + "\n")
        with open(os.path.join(d, "policies.jsonl"), "w", encoding="utf-8") as f:
            for e in entities[p]:
                eid = e["canonical_entity_id"]
                if eid in policies[p]:
                    pl = policies[p][eid]
                    f.write(json.dumps({"label": label, "pid": p, "canonical_entity_id": eid,
                                        "canonical_name": e["canonical_name"], "keywords": pl["keywords"],
                                        "search_trajectories": pl["search_trajectories"],
                                        "attempts": pl["attempts"], "check": pl["check"]}, ensure_ascii=False) + "\n")
        with open(os.path.join(d, "expressions.jsonl"), "w", encoding="utf-8") as f:
            for e in entities[p]:
                eid = e["canonical_entity_id"]
                if eid in policies[p]:
                    f.write(json.dumps({"label": label, "pid": p, "canonical_entity_id": eid,
                                        "canonical_name": e["canonical_name"],
                                        "question_expressions": qx.get(eid, []),
                                        "question_expressions_proposed": policies[p][eid]["question_expressions_raw"]},
                                       ensure_ascii=False) + "\n")
        mine1 = [dict(r, meta=list(m)) for m, r in zip(meta, res1) if m[1] == p]
        mine2 = [dict(r, meta=list(m)) for m, r in zip(meta2, res2) if m[1] == p]
        mine3 = [dict(r, meta=list(m)) for m, r in zip(meta3, res3) if m[0] == p]
        with open(os.path.join(d, "teacher_raw", "raw.json"), "w", encoding="utf-8") as f:
            json.dump({"p1": mine1, "p2": mine2, "p3": mine3, "p4": praw[p], "mentions": mentions[p]}, f, ensure_ascii=False)
        allr = mine1 + mine2 + mine3 + praw[p]
        allr2 = allr + [r["first_attempt"] for r in allr if r.get("first_attempt")]
        tk = {}
        for r in allr2:
            kind = r.get("kind", "retry")
            for a in ("input_tokens", "think_tokens", "answer_tokens"):
                tk.setdefault(kind, {}).setdefault(a, 0)
                tk[kind][a] += r.get(a) or 0
        tot = {a: sum(r.get(a) or 0 for r in allr2) for a in ("input_tokens", "think_tokens", "answer_tokens")}
        n_occ = sum(len(e["occurrences"]) for e in entities[p])
        st = {"pid": p, "batch": tag, "n_visits": len(pts[p]["vis"]), "n_tokens_record": sum(pts[p]["ntoks"]),
              "n_mention_windows": len(pts[p]["mwins"]), "mentions": mstats[p], "n_mentions": len(mentions[p]),
              "n_mentions_grounded_in_visit": sum(m["grounded_in_visit"] for m in mentions[p]),
              "n_window_concepts": len(items[p]), "n_blocks": len(blocks[p]), "merge": merge_stats[p],
              "n_entities": len(entities[p]), "n_occurrences": n_occ,
              "n_occurrences_with_chunk": sum(o["chunk_id"] is not None for e in entities[p] for o in e["occurrences"]),
              "n_aliases": sum(len(e["aliases"]) for e in entities[p]),
              "n_policies": len(policies[p]), "n_policy_calls": len(praw[p]),
              "n_policy_first_attempt_ok": sum(1 for r in praw[p] if r["attempt"] == 1 and r["entity_id"] in policies[p]),
              "n_question_expressions": sum(len(v) for v in qx.values()),
              "n_question_expressions_proposed": sum(len(v["question_expressions_raw"]) for v in policies[p].values()),
              "summary_source": summaries[p]["cap_summary_source"], "summary_words": summaries[p].get("word_count"),
              "summary_valid_strict": summaries[p].get("summary_valid_strict"),
              "tokens": tot, "tokens_by_kind": tk, "think_capped": sum(bool(r.get("think_capped")) for r in allr2),
              **prov}
        write_json(os.path.join(d, "done.json"), st)
        stats[p] = st
    return {"tag": tag, "stats": stats, "walls": walls, "batch_seconds": time.time() - t_all}


# ====================================================================== driver
def generate(S, dataset: str, pids: Sequence[str], out_root: str, *, export: bool = False,
             tensor_parallel: Optional[int] = None, batch_patients: int = 1, reuse_summaries: Optional[str] = None,
             force: bool = False, engine: Optional[TeacherEngine] = None, do_import: bool = False,
             accept_exec_change: bool = False) -> dict:
    """Generate teacher outputs for `pids` into out_root/<pid>/ (resumable). Export mode returns the batches to run."""
    from .execfp import ExecGuard
    ds_root = S.path("datasets")
    E = engine or TeacherEngine(S, export=export, tensor_parallel=tensor_parallel)
    E.guard = ExecGuard(out_root, f"teacher_{dataset}", accept_change=accept_exec_change)
    todo = [p for p in pids if force or not os.path.exists(os.path.join(out_root, str(p), "done.json"))]
    done_before = [p for p in pids if p not in todo]
    batches = [todo[k:k + max(1, int(batch_patients))] for k in range(0, len(todo), max(1, int(batch_patients)))]
    finished, pending, failed = [], [], []
    for bi, batch in enumerate(batches):
        pts = {p: load_patient(ds_root, dataset, p, E.ntok) for p in batch}
        ex = {}
        if reuse_summaries:
            for p in batch:
                f = os.path.join(reuse_summaries, str(p), "summary.json")
                if os.path.exists(f):
                    ex[p] = json.load(open(f, encoding="utf-8"))
        tag = f"{dataset}_{'_'.join(batch) if len(batch) <= 3 else f'b{bi}'}"
        try:
            r = run_batch(E, pts, ex, tag, out_root)
        except Pending as e:
            pending += batch
            log(f"[teacher] batch {tag}: pending ({e})")
            continue
        for p, st in r["stats"].items():
            (failed if st.get("failure") else finished).append(p)
    rep = {"dataset": dataset, "out": out_root, "n_requested": len(pids), "n_already_done": len(done_before),
           "n_finished_now": len(finished), "n_failed": len(failed), "failed": failed, "n_pending": len(pending),
           "n_generated_calls": E.n_generated, "prompt_template_sha256": {k: PROMPT_TEMPLATE_SHA256[k] for k in USED_TEMPLATES},
           "mode": "export" if export else "vllm"}
    if export and E.misses:
        rep["exported_batches"] = E.export_misses(S.path("exchange"), dataset, "gen")
        rep["next"] = (f"run each batch with `leap offload run --batch-dir DIR --tensor-parallel "
                       f"{E.engine_kwargs['tensor_parallel_size']} --max-model-len {E.engine_kwargs['max_model_len']}`, "
                       f"then `leap offload import --batch-dir DIR`, then re-run this command")
    rep["engine"] = {k: E.engine_kwargs[k] for k in ("tensor_parallel_size", "max_model_len", "max_num_seqs",
                                                     "gpu_memory_utilization")}
    rep["exec"] = E.exec
    if do_import and (finished or done_before):
        from .teacher import import_outputs
        ok = [p for p in pids if os.path.exists(os.path.join(out_root, str(p), "summary.json"))]
        rep["import"] = import_outputs(S, dataset, out_root, ok, ds_root, force=force)
    return rep


# ====================================================================== context requirements (`teacher context`, CPU)
def context_report(S, dataset: str, pids: Sequence[str], archived_root: Optional[str] = None,
                   engine: Optional[TeacherEngine] = None, max_model_len: Optional[int] = None) -> dict:
    """Per request: required context = prompt tokens (exact tokenizer + chat template) + think cap + separator + answer
    cap. P1 MAP / MENTION prompts are rendered exactly. Later phases embed earlier outputs, so they are BOUNDED by the
    template plus the upstream configured generation budgets ('bound'): REDUCE = template + one MAP answer cap per map
    window; MERGE = template + the patient's MENTION answer caps (<= all mention output); POLICY = template + REDUCE
    answer cap (summary) + POLICY_NOTE_TOKENS + VISIT_EXCERPT_TOKENS + 12 aliases. Where archived teacher outputs exist
    (archived_root/<pid>/summary.json + entities.jsonl), POLICY is also measured with the archived summary/entities and
    MERGE with the archived entities rendered as merge items ('archived'). Returns per-patient maxima and the dataset
    distribution per phase, and which requests exceed `max_model_len` (default: the active profile's)."""
    import numpy as np
    T, C = _vendored()
    E = engine or TeacherEngine(S, export=True)
    mml = int(max_model_len or E.max_model_len)
    sep = E.ntok(THINK_SEP) + 2
    ds_root = S.path("datasets")
    per, dist = [], {}
    def add(phase, n_prompt, kind, pid, src):
        need = request_context(n_prompt, kind, sep)
        dist.setdefault(phase, []).append(need)
        return need
    for pid in pids:
        P = load_patient(ds_root, dataset, pid, E.ntok)
        vis = P["vis"]
        rend = [T.render_visit(v) for v in vis]
        ntoks = [E.ntok(r) for r in rend]
        wins, mwins = _windows(ntoks, WINDOW_TOKENS), _windows(ntoks, MENTION_WINDOW_TOKENS)
        d0, d1 = str(vis[0]["visit_datetime"])[:10], str(vis[-1]["visit_datetime"])[:10]
        row = {"pid": pid, "n_visits": len(vis), "note_tokens": int(sum(ntoks)), "max_visit_tokens": int(max(ntoks)),
               "n_map_windows": len(wins), "n_mention_windows": len(mwins)}
        mp = [E.ntok(E.base(T.fill(T.MAP_PROMPT, A=vis[w[0]]["visit_order"], B=vis[w[-1]]["visit_order"], N=len(vis),
                                   NOTES="\n\n".join(rend[i] for i in w)))) for w in wins]
        mn = [E.ntok(E.base(C.fill(C.MENTION_PROMPT, A=vis[w[0]]["visit_order"], B=vis[w[-1]]["visit_order"],
                                   N=len(vis), NOTES="\n\n".join(rend[i] for i in w)))) for w in mwins]
        row["map_max"] = max(add("map", n, "map", pid, "exact") for n in mp)
        row["mention_max"] = max(add("mention", n, "mention", pid, "exact") for n in mn)
        red0 = E.ntok(E.base(T.fill(T.REDUCE_PROMPT, N=len(vis), D0=d0, D1=d1, WINDOWS="")))
        red = red0 + sum(CAPS["map"][1] + E.ntok(f"### Window {k + 1}\n") + 2 for k in range(len(wins)))
        row["reduce_bound"] = add("reduce_bound", red, "reduce", pid, "bound")
        mg0 = E.ntok(E.base(C.fill(C.MERGE_PROMPT, SCOPE="block 1 of 1", ITEMS="")))
        row["merge_bound"] = add("merge_bound", mg0 + len(mwins) * CAPS["mention"][1], "merge", pid, "bound")
        po0 = E.ntok(E.base(C.fill(C.POLICY_PROMPT, N=len(vis), SUMMARY="", ENTITY="", TYPE="", ALIASES="",
                                   ASSERTIONS="", NVIS=0, NOTES="")))
        row["policy_bound"] = add("policy_bound", po0 + CAPS["reduce"][1] + POLICY_NOTE_TOKENS + VISIT_EXCERPT_TOKENS
                                  + 12 * 24 + 64, "policy", pid, "bound")
        ad = os.path.join(archived_root, str(pid)) if archived_root else None
        if ad and os.path.exists(os.path.join(ad, "summary.json")) and os.path.exists(os.path.join(ad, "entities.jsonl")):
            summ = json.load(open(os.path.join(ad, "summary.json"), encoding="utf-8"))
            ents = read_jsonl(os.path.join(ad, "entities.jsonl"))
            st = E.ntok(summ.get("summary_text", ""))
            row["archived_summary_tokens"] = st
            pol = []
            for e in ents:
                al = ", ".join(json.dumps(a) for a in (e.get("aliases") or [])[:12]) or "(entity name only)"
                u = C.fill(C.POLICY_PROMPT, N=len(vis), SUMMARY=summ.get("summary_text", ""),
                           ENTITY=e.get("canonical_name", ""), TYPE=e.get("entity_type", ""), ALIASES=al,
                           ASSERTIONS="confirmed x1", NVIS=1, NOTES="")
                pol.append(E.ntok(E.base(u)) + POLICY_NOTE_TOKENS + VISIT_EXCERPT_TOKENS)
            if pol:
                row["policy_archived_max"] = max(add("policy_archived", n, "policy", pid, "archived") for n in pol)
            its = [{"name": e.get("canonical_name", ""), "type": e.get("entity_type", ""),
                    "surface": list(e.get("aliases") or [])[:4] or [e.get("canonical_name", "")]} for e in ents]
            if its:
                n = E.ntok(E.base(C.fill(C.MERGE_PROMPT, SCOPE="whole record, part 1",
                                         ITEMS=C.render_merge_items(its[:MERGE_ITEMS]))))
                row["merge_archived"] = add("merge_archived", n, "merge", pid, "archived")
        keys = [k for k in row if k.endswith(("_max", "_bound", "_archived"))]
        row["max_required"] = max(row[k] for k in keys)
        row["max_required_exact_or_archived"] = max(row[k] for k in keys if not k.endswith("_bound"))
        row["fits_max_model_len"] = row["max_required"] <= mml
        row["fits_without_bounds"] = row["max_required_exact_or_archived"] <= mml
        per.append(row)
    summ = {}
    for ph, v in dist.items():
        a = np.asarray(v)
        summ[ph] = {"n_requests": int(a.size), "min": int(a.min()), "p50": int(np.percentile(a, 50)),
                    "p90": int(np.percentile(a, 90)), "p99": int(np.percentile(a, 99)), "max": int(a.max()),
                    "n_over_max_model_len": int((a > mml).sum())}
    return {"dataset": dataset, "n_patients": len(per), "max_model_len": mml, "profile": E.profile,
            "caps_think_answer": CAPS, "separator_tokens": sep, "phases": summ,
            "n_patients_over": sum(not r["fits_max_model_len"] for r in per),
            "n_patients_over_exact_or_archived": sum(not r["fits_without_bounds"] for r in per),
            "longest_patients": sorted(per, key=lambda r: -r["max_required"])[:5], "patients": per}
