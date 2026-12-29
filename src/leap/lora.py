"""Qwen2.5-3B LoRA training for retrieval policies (environment `train`).

Recipe = the frozen TRACE-CAP stage-2 recipe as ported to Qwen in preflight (r16 / alpha 32 / dropout .05; q,k,v,o,gate,up,
down; lr 2e-4; batch 4 x accum 2; warmup 3 %; linear; adamw_torch; seed 42; bf16; max_length 2048; completion-only
loss; 15 % held-out entities seeded "42-<pid>"). Values are read from the research manifest (lora.recipe).
Budget (lora.budget.rule):
  epochs          num_train_epochs (default 3) with NO step cap -> every patient completes its epochs
  tokens          stop after `token_cap` completion tokens seen (same exposure across patients)
  legacy_step_cap pilot rule min(step_cap, steps_per_epoch * epochs) (interrupts large patients; audit only)
Every adapter logs examples, prompt/completion tokens, optimizer updates, completed epochs, loss history, val loss
before/after, wall time and peak GPU memory, and stores ONLY adapter_model.safetensors + adapter_config.json +
tracecap_adapter.json (no tokenizer, no base weights). Checkpoints (save every lora.checkpoint_every_steps) make an
interrupted job resumable; they are deleted after the adapter is verified.
Teacher-question overlap (input side: examples whose entity expression overlaps benchmark text are excluded; target side:
overlapping keywords/trajectories are stripped from the policy target). Original note: examples whose entity variant / policy text overlaps a benchmark question or answer of the
patient above the manifest threshold are excluded (or flagged) BEFORE training; counts are stored in the metadata.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from typing import Dict, List, Optional, Sequence

from .adapters import WEIGHTS, adapter_dir, shared_adapter_dir, verify_adapter, write_meta
from .common import TraceCapError, log, read_json, read_jsonl, sha256_file, sha256_obj, utcnow, write_json
from .overlap import OverlapIndex, audit_examples
from .prompts import EOT, PAD_TOKEN, build_policy_prompt_cap, policy_target_text_cap

TEACHER_FILES = ("summary.json", "entities.jsonl", "policies.jsonl", "expressions.jsonl")


def teacher_sha(tdir: str) -> str:
    miss = [f for f in TEACHER_FILES if not os.path.exists(os.path.join(tdir, f))]
    if miss:
        raise TraceCapError(f"teacher outputs incomplete in {tdir}: missing {miss}")
    return sha256_obj({f: sha256_file(os.path.join(tdir, f)) for f in TEACHER_FILES})


def recipe_sha(S) -> str:
    return sha256_obj({"recipe": S.m("lora.recipe"), "budget": S.m("lora.budget"), "base": S.model("policy_base"),
                       "save_dtype": S.m("lora.adapter_save_dtype"), "overlap": S.m("teacher_overlap")})


def build_corpus(S, pid: str, tdir: str, bench_questions: Sequence[str] = (), bench_answers: Sequence[str] = ()) -> dict:
    """stage2_lora_cap.build_corpus logic (verbatim in the preflight Qwen port) + teacher-question overlap filter."""
    R = S.m("lora.recipe")
    summ = read_json(os.path.join(tdir, "summary.json"))
    ents = {e["canonical_entity_id"]: e for e in read_jsonl(os.path.join(tdir, "entities.jsonl"))}
    pols = read_jsonl(os.path.join(tdir, "policies.jsonl"))
    qx = {x["canonical_entity_id"]: x["question_expressions"] for x in read_jsonl(os.path.join(tdir, "expressions.jsonl"))}
    ids = [p["canonical_entity_id"] for p in pols]
    rng = random.Random(f"{R['seed']}-{pid}")
    n_hold = max(2, round(R["holdout_entity_frac"] * len(ids))) if len(ids) >= 4 else 0
    held = set(rng.sample(ids, n_hold)) if n_hold else set()
    out = {"pid": pid, "train": [], "val": [], "heldout_entities": sorted(held), "n_entities": len(ids)}
    # ---- teacher-question overlap (benchmark questions/answers of THIS patient, all splits)
    thr, action = float(S.m("teacher_overlap.threshold")), S.m("teacher_overlap.action")
    idx = OverlapIndex(bench_questions, bench_answers if S.m("teacher_overlap.check_answers") else ())
    cfields = set(S.m("teacher_overlap.containment_fields") or ["question_expression", "search_trajectories"])
    audit = {p_: {"n": 0, "n_flagged": 0, "n_exact": 0, "max_containment": 0.0, "by_variant_kind": {}} for p_ in ("train", "val")}
    tgt = {"n_target_items": 0, "n_target_items_flagged": 0, "n_entities_target_emptied": 0}
    for p in pols:
        eid = p["canonical_entity_id"]
        e = ents[eid]
        part = "val" if eid in held else "train"
        # target side: strip any keyword / trajectory that overlaps benchmark text (rest of the policy kept)
        p2 = dict(p)
        for fld in ("keywords", "search_trajectories"):
            keep = []
            for item in p.get(fld) or []:
                tgt["n_target_items"] += 1
                r = idx.check(item, thr, containment=fld in cfields)
                if r["flag"]:
                    tgt["n_target_items_flagged"] += 1
                    if action == "exclude":
                        continue
                keep.append(item)
            p2[fld] = keep
        if action == "exclude" and not (p2.get("keywords") or p2.get("search_trajectories")):
            tgt["n_entities_target_emptied"] += 1
            continue
        target = policy_target_text_cap(p2)
        variants = [("name", e["canonical_name"])] + [("alias", a) for a in e.get("aliases", [])] + \
                   [("question_expression", q) for q in qx.get(eid, [])]
        seen = set()
        for kind, nm in variants:
            if nm in seen:
                continue
            seen.add(nm)
            r = idx.check(nm, thr, containment=kind in cfields)   # input side: expression shown in the prompt
            a_ = audit[part]
            a_["n"] += 1
            a_["max_containment"] = max(a_["max_containment"], r["containment"])
            if r["flag"]:
                a_["n_flagged"] += 1
                a_["n_exact"] += int(r["containment"] >= 1.0)
                a_["by_variant_kind"][kind] = a_["by_variant_kind"].get(kind, 0) + 1
                if action == "exclude":
                    continue
            out[part].append({"entity_id": eid, "entity": e["canonical_name"], "variant": nm, "variant_kind": kind,
                              "prompt": build_policy_prompt_cap(summ["summary_text"], nm), "completion": target,
                              "_overlap_flag": bool(r["flag"])})
    audit["target"] = tgt
    out["overlap_audit"] = {"threshold": thr, "action": action, **audit}
    return out


def _budget(S, n_train: int, completion_tokens: int) -> dict:
    R, B = S.m("lora.recipe"), S.m("lora.budget")
    per_update = R["batch_size"] * R["grad_accum"]
    spe = -(-n_train // per_update)
    if B["rule"] == "epochs":
        steps = spe * int(B["epochs"])
    elif B["rule"] == "legacy_step_cap":
        steps = min(int(B["step_cap"]), spe * int(B["epochs"]))
    else:   # tokens: completion tokens per epoch ~ completion_tokens
        per_step = completion_tokens / max(spe, 1)
        steps = max(1, int(round(int(B["token_cap"]) / max(per_step, 1e-9))))
    return {"rule": B["rule"], "steps_per_epoch": spe, "max_steps": int(steps), "planned_epochs": steps / max(spe, 1)}


class _StopAfter:
    """TrainerCallback factory: stop (and checkpoint) after N optimizer steps in THIS session (interruption test)."""

    @staticmethod
    def make(n: Optional[int]):
        from transformers import TrainerCallback

        class CB(TrainerCallback):
            def __init__(self):
                self.start = None
                self.fired = False

            def on_step_end(self, args, state, control, **kw):
                if self.start is None:
                    self.start = state.global_step - 1
                if n is not None and state.global_step - self.start >= n:
                    control.should_save = True
                    control.should_training_stop = True
                    self.fired = True
                return control
        return CB()


def _ckpts(ckpt_dir: str) -> List[str]:
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted((d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))


def resume_point(ckpt_dir: str, n_train: int, batch_size: int, grad_accum: int) -> (Optional[str], dict):
    """Checkpoint to resume from such that the continuation is EXACT (v0.4.0 C3).
    Measured on transformers 4.56.2: resuming mid-epoch skips the seen micro-batches correctly, but when the epoch's
    micro-batch count is not divisible by grad_accum the resumed epoch loses its final partial-accumulation update
    (491 examples, 4 x 2: 185 instead of 186 optimizer updates, later epochs shifted by one step). Epoch-boundary
    checkpoints resume exactly, so in that case the newest epoch-boundary checkpoint is used (or a fresh start)."""
    cks = _ckpts(ckpt_dir)
    n_micro = -(-n_train // batch_size)
    spe = -(-n_micro // grad_accum)                       # optimizer updates per epoch incl. the partial one
    exact_any = n_micro % grad_accum == 0
    info = {"n_micro_batches_per_epoch": n_micro, "updates_per_epoch": spe, "mid_epoch_resume_exact": exact_any,
            "available": cks}
    if not cks:
        return None, {**info, "chosen": None}
    if exact_any:
        return cks[-1], {**info, "chosen": cks[-1]}
    bound = [c for c in cks if int(c.split("-")[1]) % spe == 0]
    ch = bound[-1] if bound else None
    info.update(chosen=ch, skipped_inexact_mid_epoch=[c for c in cks if c != ch and (not bound or int(c.split("-")[1]) > int(ch.split("-")[1]))])
    return ch, info


class _EpochCheckpoints:
    """TrainerCallback factory: save at every epoch end and keep only the newest checkpoint plus the newest
    epoch-boundary checkpoint (exact resume points); replaces save_total_limit=1."""
    @staticmethod
    def make(ckpt_dir: str, updates_per_epoch: int):
        from transformers import TrainerCallback

        class CB(TrainerCallback):
            def on_epoch_end(self, args, state, control, **kw):
                control.should_save = True
                return control

            def on_save(self, args, state, control, **kw):
                cks = _ckpts(ckpt_dir)
                bound = [c for c in cks if int(c.split("-")[1]) % updates_per_epoch == 0]
                keep = set(cks[-1:]) | set(bound[-1:])
                if state.best_model_checkpoint:          # early stopping (shared LoRA) reloads the best checkpoint
                    keep.add(os.path.basename(state.best_model_checkpoint))
                for c in cks:
                    if c not in keep:
                        shutil.rmtree(os.path.join(ckpt_dir, c), ignore_errors=True)
                return control
        return CB()


class LoraTrainer:
    """Loads the base model once; trains patients sequentially (PEFT unload between patients)."""

    def __init__(self, S):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.S, self.torch = S, torch
        m = S.model("policy_base")
        self.base_id, self.rev = m["id"], m.get("revision")
        from .memory import preflight
        self.preflight = preflight(S, "train:lora")       # exit 3 before loading if the profile cannot hold the recipe
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(self.base_id, revision=self.rev)
        self.base = AutoModelForCausalLM.from_pretrained(self.base_id, revision=self.rev, dtype=torch.bfloat16,
                                                         device_map="cuda")
        self.base.config.use_cache = False
        self.load_s = time.time() - t0
        self.pad_id = self.tok.convert_tokens_to_ids(PAD_TOKEN)
        self.eot_id = self.tok.convert_tokens_to_ids(EOT)

    # -------------------------------------------------------------- data
    def encode(self, ex):
        p = self.tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        if p != self.tok(ex["prompt"], add_special_tokens=True)["input_ids"]:
            raise TraceCapError("tokenizer prepended a special token (Qwen2.5 must not add BOS)")
        c = self.tok(ex["completion"] + EOT, add_special_tokens=False)["input_ids"]
        if c[-1] != self.eot_id:
            raise TraceCapError("completion does not end with <|im_end|>")
        return {"input_ids": p + c, "labels": [-100] * len(p) + c, "n_prompt": len(p), "n_completion": len(c)}

    def collate(self, feats):
        torch = self.torch
        L = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), L), self.pad_id, dtype=torch.long)
        lab = torch.full((len(feats), L), -100, dtype=torch.long)
        att = torch.zeros((len(feats), L), dtype=torch.long)
        for i, f in enumerate(feats):
            n = len(f["input_ids"])
            ids[i, :n] = torch.tensor(f["input_ids"]); lab[i, :n] = torch.tensor(f["labels"]); att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    def eval_loss(self, model, feats, bs=4):
        torch = self.torch
        if not feats:
            return None
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(feats), bs):
                b = {k: v.to(model.device) for k, v in self.collate(feats[i:i + bs]).items()}
                lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.float()
                sl, lb = lg[:, :-1], b["labels"][:, 1:]
                tot += float(torch.nn.functional.cross_entropy(sl.reshape(-1, sl.size(-1)), lb.reshape(-1),
                                                               ignore_index=-100, reduction="sum"))
                n += int((lb != -100).sum())
        model.train()
        return tot / max(n, 1)

    # -------------------------------------------------------------- one adapter
    def train(self, out_dir: str, train_ex: List[dict], val_ex: List[dict], meta: dict, *,
              stop_after_steps: Optional[int] = None, early_stopping: Optional[dict] = None) -> dict:
        torch, S = self.torch, self.S
        from peft import LoraConfig, get_peft_model
        from transformers import Trainer, TrainingArguments
        R = S.m("lora.recipe")
        t1 = time.time()
        tr = [self.encode(x) for x in train_ex]
        va = [self.encode(x) for x in val_ex]
        if not tr:
            raise TraceCapError("no training examples after overlap filtering")
        too_long = sum(len(e["input_ids"]) > R["max_length"] for e in tr + va)
        if too_long:
            raise TraceCapError(f"{too_long} examples exceed max_length {R['max_length']}")
        comp_tokens = sum(e["n_completion"] for e in tr)
        bud = _budget(S, len(tr), comp_tokens)
        ckpt = os.path.join(out_dir, "_checkpoints")
        rp, rinfo = resume_point(ckpt, len(tr), R["batch_size"], R["grad_accum"])
        resume = os.path.join(ckpt, rp) if rp else None
        if rinfo.get("available") and resume is None:     # only inexact mid-epoch checkpoints: restart (logged)
            log(f"[lora] {rinfo['available']} are mid-epoch checkpoints that cannot resume exactly; restarting")
        # resume integrity (v0.4.0 C3): a checkpoint continues ONLY the identical recipe / data / budget / base model.
        from .execfp import fingerprint
        ident = {"recipe_sha256": recipe_sha(S), "data_sha256": sha256_obj([[e["input_ids"], e["labels"]] for e in tr]),
                 "val_sha256": sha256_obj([[e["input_ids"], e["labels"]] for e in va]), "budget": bud,
                 "base_revision": self.rev, "batch_size": R["batch_size"], "grad_accum": R["grad_accum"],
                 "seed": R["seed"], "pid": meta.get("pid"), "scope": meta.get("scope")}
        rmeta_p = os.path.join(ckpt, "RESUME_META.json")
        session = fingerprint(S, "training", batch_size=R["batch_size"], grad_accum=R["grad_accum"], dtype="bfloat16")
        if resume is not None:
            old = read_json(rmeta_p) if os.path.exists(rmeta_p) else None
            if old is None or old["identity"] != ident:
                diff = sorted(k for k in ident if (old or {}).get("identity", {}).get(k) != ident[k])
                raise TraceCapError(f"checkpoint {resume} does not belong to this training identity (differs in {diff}); "
                                    f"it is never resumed with another recipe/data. Remove {ckpt} explicitly to restart.")
            rmeta = {**old, "sessions": old.get("sessions", []) + [{**session, "resumed_from": os.path.basename(resume),
                                                                     "resume_point": rinfo}]}
        else:
            old = read_json(rmeta_p) if os.path.exists(rmeta_p) else None
            hist = (old or {}).get("sessions", []) if old and old.get("identity") == ident else []
            rmeta = {"identity": ident, "sessions": hist + [{**session, "resume_point": rinfo}]}
        os.makedirs(ckpt, exist_ok=True)
        write_json(rmeta_p, rmeta)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(R["seed"])
        lc = LoraConfig(r=R["r"], lora_alpha=R["alpha"], lora_dropout=R["dropout"], target_modules=list(R["target_modules"]),
                        bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(self.base, lc)
        model.enable_input_require_grads()
        feats = [{"input_ids": e["input_ids"], "labels": e["labels"]} for e in tr]
        vfeats = [{"input_ids": e["input_ids"], "labels": e["labels"]} for e in va]
        val0 = self.eval_loss(model, vfeats) if resume is None else None
        es = early_stopping or {}
        args = TrainingArguments(
            output_dir=ckpt, learning_rate=R["learning_rate"], num_train_epochs=float(S.m("lora.budget.epochs") or 3),
            max_steps=bud["max_steps"], optim=R["optimizer"], lr_scheduler_type=R["scheduler"],
            warmup_ratio=R["warmup_ratio"], per_device_train_batch_size=R["batch_size"],
            gradient_accumulation_steps=R["grad_accum"], bf16=True, seed=R["seed"], data_seed=R["seed"],
            save_strategy="steps",
            save_steps=int(es["eval_every_steps"]) if (es and vfeats) else int(S.m("lora.checkpoint_every_steps")),
            save_total_limit=None,                  # rotation by _EpochCheckpoints (keeps an exact resume point)
            report_to=[], logging_steps=1, remove_unused_columns=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="steps" if es and vfeats else "no", eval_steps=es.get("eval_every_steps"),
            per_device_eval_batch_size=4, load_best_model_at_end=bool(es and vfeats),
            metric_for_best_model="eval_loss" if es and vfeats else None, greater_is_better=False)
        cbs = [_EpochCheckpoints.make(ckpt, rinfo["updates_per_epoch"])]
        cbs += [_StopAfter.make(stop_after_steps)] if stop_after_steps else []
        if es and vfeats:
            from transformers import EarlyStoppingCallback
            cbs.append(EarlyStoppingCallback(early_stopping_patience=int(es["patience"])))
        trainer = Trainer(model=model, args=args, train_dataset=feats, eval_dataset=vfeats or None,
                          data_collator=self.collate, callbacks=cbs)
        t_tr = time.time()
        try:
            res = trainer.train(resume_from_checkpoint=resume)
        except torch.cuda.OutOfMemoryError as e:
            from .memory import ResourceError, budget_gib, profile_name
            nxt, _ = resume_point(ckpt, len(tr), R["batch_size"], R["grad_accum"])
            done = [nxt] if nxt else []
            peak = torch.cuda.max_memory_allocated() / 2**30
            base = model.unload(); base.disable_input_require_grads(); base.config.use_cache = False
            del trainer, model
            torch.cuda.empty_cache()
            self.base = base
            write_json(os.path.join(out_dir, "training_progress.json"),
                       {**meta, "status": "out_of_memory", "profile": profile_name(S), "budget_gib": budget_gib(S),
                        "peak_allocated_gib": round(peak, 2), "last_checkpoint": done[-1] if done else None,
                        "utc": utcnow()})
            raise ResourceError(
                f"LoRA training of {meta.get('scope')}/{meta.get('pid')} ran out of GPU memory under profile "
                f"'{profile_name(S)}' (budget {budget_gib(S)} GiB, peak allocated {peak:.2f} GiB). The recipe is NEVER "
                f"changed (micro-batch {R['batch_size']} x grad-accum {R['grad_accum']}). Re-run the SAME command with "
                f"LEAP_PROFILE=configs/machine_uit_48gb.yaml: it resumes the same recipe from "
                f"{done[-1] if done else 'the start (no checkpoint yet)'} "
                f"(checkpoints every {int(S.m('lora.checkpoint_every_steps'))} optimizer steps).") from e
        train_s = time.time() - t_tr
        gs = int(trainer.state.global_step)
        hist = [{"step": h["step"], "loss": h["loss"], "learning_rate": h.get("learning_rate"), "grad_norm": h.get("grad_norm")}
                for h in trainer.state.log_history if "loss" in h]
        evals = [{"step": h["step"], "eval_loss": h["eval_loss"]} for h in trainer.state.log_history if "eval_loss" in h]
        # finished = training loop ended on its own (budget / epochs / early stopping), i.e. NOT stopped by the
        # interruption callback. (HF may count the last partial accumulation step differently from ceil(n/updates).)
        stopped_by_us = any(getattr(c, "fired", False) for c in cbs)
        finished = not stopped_by_us
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        stats = {"n_train_examples": len(tr), "n_val_examples": len(va), "prompt_tokens_per_epoch": sum(e["n_prompt"] for e in tr),
                 "completion_tokens_per_epoch": comp_tokens, "budget": bud, "optimizer_updates": gs,
                 "completed_epochs": round(float(trainer.state.epoch or 0.0), 4),
                 "completed_epochs_from_steps": round(gs / max(bud["steps_per_epoch"], 1), 4),
                 "completion_tokens_seen_approx": int(round(comp_tokens * gs / max(bud["steps_per_epoch"], 1))),
                 "resumed_from": os.path.basename(resume) if resume else None, "train_seconds_this_session": round(train_s, 1),
                 "loss_history": hist, "eval_history": evals, "val_loss_before": val0,
                 "peak_gpu_mem_allocated_gib": round(peak_alloc, 2), "peak_gpu_mem_reserved_gib": round(peak_res, 2),
                 "gpu_name": torch.cuda.get_device_name(0), "seconds_total": round(time.time() - t1, 1),
                 "sessions": rmeta["sessions"], "resume_identity_sha256": sha256_obj(ident)}
        if not finished:
            stats["status"] = "interrupted_checkpoint_saved"
            base = model.unload(); base.disable_input_require_grads(); base.config.use_cache = False
            del trainer, model
            torch.cuda.empty_cache()
            self.base = base
            write_json(os.path.join(out_dir, "training_progress.json"), {**meta, "training": stats, "utc": utcnow()})
            return stats
        stats["val_loss_after"] = self.eval_loss(model, vfeats)
        save_dtype = S.m("lora.adapter_save_dtype")
        if save_dtype == "bfloat16":
            for n_, p_ in model.named_parameters():
                if "lora_" in n_:
                    p_.data = p_.data.to(torch.bfloat16)
        model.save_pretrained(out_dir, safe_serialization=True)
        for f in os.listdir(out_dir):                    # keep adapter files only
            if f not in (WEIGHTS, "adapter_config.json", "training_progress.json", "_checkpoints"):
                p = os.path.join(out_dir, f)
                (shutil.rmtree if os.path.isdir(p) else os.remove)(p)
        stats["status"] = "complete"
        stats["adapter_save_dtype"] = save_dtype
        m = write_meta(out_dir, {**meta, "base_model": self.base_id, "base_revision": self.rev,
                                 "recipe_sha256": recipe_sha(S), "training": stats, "utc": utcnow()})
        shutil.rmtree(ckpt, ignore_errors=True)
        if os.path.exists(os.path.join(out_dir, "training_progress.json")):
            os.remove(os.path.join(out_dir, "training_progress.json"))
        base = model.unload(); base.disable_input_require_grads(); base.config.use_cache = False
        del trainer, model
        torch.cuda.empty_cache()
        self.base = base
        return {**stats, "adapter_sha256": m["adapter_sha256"], "adapter_bytes": m["adapter_bytes"]}


def train_patients(S, dataset: str, split: str, pids: Sequence[str], questions_by_pid: Dict[str, List[dict]],
                   datasets_root: str, stop_after_steps: Optional[int] = None, force: bool = False) -> List[dict]:
    """Patient-specific adapters; skips adapters that already verify against the current inputs."""
    from .data import PatientBundle
    out = []
    trainer = None
    for pid in pids:
        tdir = os.path.join(S.path("teacher"), dataset, str(pid))
        b = PatientBundle(datasets_root, dataset, pid)
        tsha = teacher_sha(tdir)
        d = adapter_dir(S.path("adapters"), dataset, split, pid)
        if not force:
            try:
                verify_adapter(d, scope="patient", dataset=dataset, pid=pid, split=split, snapshot_sha256=b.snapshot_sha,
                               teacher_sha256=tsha, recipe_sha256=recipe_sha(S),
                               base_revision=S.model("policy_base").get("revision"))
                log(f"[skip] adapter {dataset}/{split}/{pid} already verified")
                out.append({"pid": pid, "status": "skipped_verified"})
                continue
            except Exception:
                pass
        qs = questions_by_pid.get(str(pid), [])
        C = build_corpus(S, pid, tdir, [q["question"] for q in qs], [q.get("reference_answer") or "" for q in qs])
        if trainer is None:
            trainer = LoraTrainer(S)
        os.makedirs(d, exist_ok=True)
        meta = {"scope": "patient", "pid": str(pid), "dataset": dataset, "split": split, "snapshot_sha256": b.snapshot_sha,
                "teacher_sha256": tsha, "overlap_audit": C["overlap_audit"], "n_entities": C["n_entities"],
                "n_heldout_entities": len(C["heldout_entities"])}
        st = trainer.train(d, C["train"], C["val"], meta, stop_after_steps=stop_after_steps)
        out.append({"pid": pid, **{k: v for k, v in st.items() if k not in ("loss_history", "eval_history")},
                    "base_load_s": round(trainer.load_s, 1)})
    return out


def shared_folds(pids: Sequence[str], folds: int = 2, val_frac: float = 0.15, seed: int = 42) -> List[dict]:
    """Patient-disjoint cross-fitting: fold k adapter trains on the other folds' patients (minus validation
    patients used for early stopping) and is applied ONLY to fold k patients."""
    ps = sorted(map(str, pids))
    rng = random.Random(seed)
    rng.shuffle(ps)
    parts = [ps[i::folds] for i in range(folds)]
    out = []
    for k in range(folds):
        pool = sorted(p for j, part in enumerate(parts) if j != k for p in part)
        r2 = random.Random(f"{seed}-val-{k}")
        nv = max(1, round(val_frac * len(pool)))
        val = sorted(r2.sample(pool, nv))
        out.append({"fold": k, "apply_to": sorted(parts[k]), "train_pids": sorted(set(pool) - set(val)), "val_pids": val})
    return out


def train_shared(S, dataset: str, name: str, fold: dict, questions_by_pid: Dict[str, List[dict]],
                 stop_after_steps: Optional[int] = None) -> dict:
    """Shared adapter on the fold's training patients; early stopping on held-out VALIDATION PATIENTS."""
    tr, va, audit = [], [], {}
    for split_name, pids, sink in (("train", fold["train_pids"], tr), ("val", fold["val_pids"], va)):
        for pid in pids:
            tdir = os.path.join(S.path("teacher"), dataset, str(pid))
            qs = questions_by_pid.get(str(pid), [])
            C = build_corpus(S, pid, tdir, [q["question"] for q in qs], [q.get("reference_answer") or "" for q in qs])
            sink.extend(C["train"] + C["val"])          # all entities of a patient on one side
            audit[pid] = C["overlap_audit"]
    d = shared_adapter_dir(S.path("adapters"), dataset, name)
    os.makedirs(d, exist_ok=True)
    meta = {"scope": "shared", "dataset": dataset, "name": name, "fold": fold["fold"], "apply_to": fold["apply_to"],
            "train_pids": fold["train_pids"], "val_pids": fold["val_pids"],
            "n_overlap_flagged": sum(a["train"]["n_flagged"] + a["val"]["n_flagged"] for a in audit.values())}
    es = {"patience": S.m("lora.shared.early_stopping_patience_evals"), "eval_every_steps": S.m("lora.shared.eval_every_steps")}
    return LoraTrainer(S).train(d, tr, va, meta, stop_after_steps=stop_after_steps, early_stopping=es)
