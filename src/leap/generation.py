"""Text generation backends with the exact-match generation cache.

VLLMGenerator  vLLM offline engine, bf16, greedy unless the caller's decoding says otherwise. LoRA adapters are
               passed per request (LoRARequest) and must have been verified (adapters.verify_adapter) first.
               gpu_memory_utilization = machine profile override, else resources.gpu_budget_gib / total device GiB
               (machine_uit_24gb: 22.0 / 95.59 -> 0.2301 on the RTX PRO 6000), so one job stays below its budget.
               max_num_seqs = resources.vllm_max_num_seqs (explicit: the vLLM default depends on the GPU type).
               Every record carries the execution fingerprint (`exec`); an ExecGuard (execfp.py) refuses to mix outputs
               of different locked execution settings within one run + stage (resume or generation-cache reuse).
SyntheticGenerator  deterministic canned outputs for SYNTHETIC tests only (never valid for results).
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Sequence

from .common import TraceCapError, log, sha256_text, utcnow
from .exchange import GenCache, decode_params, gen_key


class AdapterRef:
    def __init__(self, name: str, path: str, sha256: str, int_id: int):
        self.name, self.path, self.sha256, self.int_id = name, path, sha256, int_id


def gpu_mem_utilization(settings) -> Optional[float]:
    """vLLM gpu_memory_utilization derived from resources.gpu_budget_gib (GiB) / visible device GiB (memory.py)."""
    from .memory import vllm_utilization
    return vllm_utilization(settings)


class VLLMGenerator:
    def __init__(self, settings, model_key: str, *, enable_lora: bool = False, max_model_len: int = 4096,
                 max_lora_rank: int = 16, max_loras: int = 2, cache_root: Optional[str] = None, seed: int = 0):
        self.settings = settings
        m = settings.model(model_key)
        self.model_id, self.revision = m["id"], m.get("revision")
        if settings.m("precision.quantization") not in (None, "none"):
            raise TraceCapError("quantized generation is not implemented in the protocol path")
        from .execfp import fingerprint, lock_sha
        from .memory import VLLM_MODEL_WORKLOAD, preflight, tensor_parallel
        tp = tensor_parallel(settings)
        self.preflight = preflight(settings, VLLM_MODEL_WORKLOAD.get(model_key, "vllm:policy"), tp=tp)
        kw = dict(model=self.model_id, revision=self.revision, dtype="bfloat16", max_model_len=max_model_len, seed=seed,
                  tensor_parallel_size=tp)
        util = gpu_mem_utilization(settings)
        if util:
            kw["gpu_memory_utilization"] = util
        mns = settings.p("resources.vllm_max_num_seqs")
        if mns:
            kw["max_num_seqs"] = int(mns)
        from .memory import vllm_kernel_kwargs
        kw.update(vllm_kernel_kwargs(settings))
        if enable_lora:
            kw.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=max_loras)
        self.exec = fingerprint(settings, "generation", model=self.model_id, revision=self.revision, dtype="bfloat16",
                                tensor_parallel=tp, max_num_seqs=kw.get("max_num_seqs", "vllm-default"),
                                max_model_len=max_model_len, gpu_memory_utilization=util,
                                flashinfer_autotune=kw.get("enable_flashinfer_autotune", "vllm-default"),
                                adapter_mode="lora" if enable_lora else "none")
        self.exec_sha = lock_sha(self.exec)
        self.guard = None                      # set by the CLI: ExecGuard(run dir, stage)
        from .memory import vllm_spawn_environment
        vllm_spawn_environment()               # expandable_segments is for torch workloads only (2x start-up spike)
        from vllm import LLM                   # imported only after the pre-load check passed
        t0 = time.time()
        self.llm = LLM(**kw)
        self.load_s = time.time() - t0
        self.engine_kwargs = kw
        self.cache = GenCache(cache_root or settings.path("runs"), self.model_id)
        log(f"vLLM {self.model_id}@{str(self.revision)[:8]} loaded in {self.load_s:.0f}s (gpu_memory_utilization={util})")

    def tokenizer(self):
        return self.llm.get_tokenizer()

    def generate(self, prompts: Sequence[str], decoding: dict, adapter: Optional[AdapterRef] = None,
                 seeds: Optional[Sequence[int]] = None) -> List[dict]:
        from vllm import SamplingParams
        lora = None
        if adapter is not None:
            from vllm.lora.request import LoRARequest
            lora = LoRARequest(adapter.name, adapter.int_id, adapter.path)
        out: List[Optional[dict]] = [None] * len(prompts)
        todo, keys = [], []
        if self.guard is not None:                # the live engine establishes / must match the run's lock FIRST,
            self.guard.check(self.exec, source="engine")   # so cache entries of another profile are never adopted
        for i, p in enumerate(prompts):
            dec = dict(decoding)
            if seeds is not None:
                dec["seed"] = seeds[i]
            k = gen_key(p, self.model_id, self.revision, adapter.sha256 if adapter else None, dec)
            keys.append((k, dec))
            hit = self.cache.get(k)
            if hit is not None:
                if self.guard is not None:        # cache reuse must come from the run's locked execution settings
                    self.guard.check(hit.get("exec"), source="generation-cache hit")
                out[i] = {**hit, "cached": True}
            else:
                todo.append(i)
        if todo:
            sps = []
            for i in todo:
                d = keys[i][1]
                sps.append(SamplingParams(temperature=d.get("temperature", 0.0), top_p=d.get("top_p") or 1.0,
                                          max_tokens=d["max_tokens"], stop=d.get("stop"), seed=d.get("seed", 0),
                                          repetition_penalty=d.get("repetition_penalty") or 1.0))
            t0 = time.time()
            res = self.llm.generate([prompts[i] for i in todo], sps, lora_request=lora, use_tqdm=False)
            dt = time.time() - t0
            for i, r in zip(todo, res):
                o = r.outputs[0]
                rec = {"text": o.text, "n_prompt_tokens": len(r.prompt_token_ids), "n_output_tokens": len(o.token_ids),
                       "finish_reason": o.finish_reason, "model": self.model_id, "revision": self.revision,
                       "adapter_sha256": adapter.sha256 if adapter else None,
                       "adapter_name": adapter.name if adapter else None, "utc": utcnow(),
                       "batch_seconds": round(dt, 3), "decoding": decode_params(keys[i][1]),
                       "exec": self.exec, "exec_sha256": self.exec_sha}
                self.cache.put(keys[i][0], rec)
                out[i] = {**rec, "cached": False}
        return out  # type: ignore


class SyntheticGenerator:
    """Synthetic tests only: concept/policy/Query2doc/reader outputs derived deterministically from the prompt."""
    model_id, revision, synthetic = "synthetic/stub", "0", True

    def __init__(self, cache_root: Optional[str] = None):
        self.cache = GenCache(cache_root, self.model_id) if cache_root else None

    def generate(self, prompts, decoding, adapter: Optional[AdapterRef] = None, seeds=None):
        import json
        import re
        out = []
        for p in prompts:
            if "List the clinical concepts" in p:
                q = p.rsplit("Question:", 1)[-1]
                words = [w for w in re.findall(r"[a-z]{5,}", q.lower()) if w not in ("which", "there", "patient", "after", "before")]
                txt = json.dumps([{"entity": w, "type": "other"} for w in words[:2]])
            elif "evidence-retrieval planning" in p:
                ent = p.rsplit("Entity:", 1)[-1].split("<|im_end|>")[0].strip()
                tag = (adapter.name if adapter else "base")
                txt = json.dumps({"keywords": [ent, "medication"], "search_trajectories": [f"{ent} {tag}"]})
            elif "Write a passage" in p:
                q = p.rsplit("Query:", 1)[-1].split("<|im_end|>")[0].replace("Passage:", "").strip()
                txt = f"The passage discusses {q} with dates and doses recorded in the notes."
            elif "[RESULT]" in p or "Score Rubrics" in p:
                resp = p.split("###Response to evaluate:")[-1][:400]
                txt = "Feedback: synthetic judgment. [RESULT] " + ("5" if "aspirin" in resp.lower() else "2")
            elif "multiple-choice" in p:
                txt = "B"
            else:
                txt = "Some reasoning.\nFINAL ANSWER: aspirin"
            out.append({"text": txt, "n_prompt_tokens": len(p.split()), "n_output_tokens": len(txt.split()),
                        "model": self.model_id, "revision": self.revision, "cached": False,
                        "adapter_sha256": adapter.sha256 if adapter else None})
        return out


class CacheOnlyGenerator:
    """For stages run elsewhere (32B reader, judge, teacher): answers come only from the generation cache (filled by
    `leap offload import`). Misses are collected so they can be exported with `export_misses`."""
    synthetic = False

    def __init__(self, settings, model_key: str, cache_root: Optional[str] = None):
        m = settings.model(model_key)
        self.model = m
        self.model_id, self.revision = m["id"], m.get("revision")
        self.cache = GenCache(cache_root or settings.path("runs"), self.model_id)
        self.misses: List[dict] = []
        self.guard = None                      # ExecGuard: imported records must share the run's locked settings

    def generate(self, prompts, decoding, adapter: Optional[AdapterRef] = None, seeds=None):
        if adapter is not None:
            raise TraceCapError("adapters are not supported by the export path")
        out = []
        for i, p in enumerate(prompts):
            dec = dict(decoding)
            if seeds is not None:
                dec["seed"] = seeds[i]
            k = gen_key(p, self.model_id, self.revision, None, dec)
            hit = self.cache.get(k)
            if hit is None:
                self.misses.append({"job_id": k[:24], "prompt": p, "seed": dec.get("seed")})
                out.append(None)
            else:
                if self.guard is not None:
                    self.guard.check(hit.get("exec"), source="imported offload result")
                out.append({**hit, "cached": True})
        return out

    def export_misses(self, out_dir: str, stage: str, decoding: dict) -> Optional[dict]:
        from .exchange import export_jobs
        if not self.misses:
            return None
        uniq = {j["job_id"]: j for j in self.misses}
        return export_jobs(out_dir, stage, list(uniq.values()), self.model, decoding)
