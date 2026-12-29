# TEST_REPORT — LEAP Portable UIT Package v0.1.0
> Historical report of v0.1.0. Teacher generation has been ported in v0.4.0 (`leap teacher generate`); see VERIFICATION_REPORT.md.

This report was written before delivery. It covers the package and only that. **No** full training, development study, held-out evaluation or cohort inference was run. Real-data checks used 1–2 authorized development examples per path (Forge dev patients), plus aggregate CPU passes over the files. Nothing here is a UIT result: **UIT compatibility is not claimed.**

## Contents
- [Archive](#archive)
- [A. Locally verified on real dev samples](#a-locally-verified-on-real-dev-samples-modal-a10g--cpu-package-installed-from-the-lockfile-python-312)
- [B. Synthetic-only](#b-synthetic-only-cpu-no-patient-data)
- [C. Untested](#c-untested-do-not-treat-as-passed)
- [D. UIT-specific](#d-uit-specific-must-be-checked-by-the-user)
- [Settings](#settings)
- [Remaining blockers](#remaining-blockers)
- [Evidence files](#evidence-files)

## Archive
- Archive, size and SHA256: see the final section of `report.md` / the `.sha256` file next to the archive. `MANIFEST.sha256` inside the archive lists every file.
- Runbook: `README_UIT.md` (Vietnamese). Protocol map: `PROTOCOL_MAP.md`.
- **First command on UIT:** `scripts/setup_uit.sh core && scripts/validate.sh`. Then, inside `srun --gres=shard:1 --cpus-per-task=4 --mem=8G --time=02:00:00 --pty bash`, run `leap doctor --synthetic-test > doctor.json` and send `doctor.json` back. It contains no patient data.

Tolerances were fixed in advance:
- exact for IDs, hashes and integer counts;
- ≤ 1e-6 absolute for scores;
- replay vs direct scoring: identical order and ≤ 1e-12.

---

## A. Locally verified on real dev samples (Modal A10G / CPU, package installed from the lockfile, Python 3.12)
Evidence lives in the agent workdir `evidence/` (aggregates only).

### Check prompt rendering against the tokenizer chat templates
The package renderer was compared with `tokenizer.apply_chat_template` for Qwen2.5-3B (aa8e7253) and Qwen2.5-7B (a09a3545), with transformers 5.20.2 from the `infer` lock. It is **byte-identical** for the concept, policy, open-reader, MCQ-reader and Query2doc-V1 prompts.

Confirmed: without a system turn, the Qwen template injects "You are Qwen, created by Alibaba Cloud…". The V3 prompt contains no default system message.

### Compare Query2doc prompt formats
Two prompt-selection questions were used: `<PROMPT_SEL_QID_1>` (patient <FORGE_DEV_PID_E>) and `<PROMPT_SEL_QID_2>` (patient <FORGE_DEV_PID_B>). Settings were identical for all variants: greedy decoding, max_new_tokens 128, stop at `"\nQuery:"` and `<|im_end|>`.

| Question | V3 (default system removed) | V1 (instruction as system + demo turns) | V0 (original) |
|---|---|---|---|
| <PROMPT_SEL_QID_1> | refusal ("The given passage does not contain…"), 99 tokens, stopped | refusal ("…without access to the specific patient's medical records, I cannot provide…"), hit 128 | refusal, hit 128 |
| <PROMPT_SEL_QID_2> | refusal ("The passage provided does not contain the necessary data…"), 88 tokens | non-answer ("…Without access to the actual data, it's impossible to provide…"), hit 128 | refusal, hit 128 |

Redacted outputs (dates/numbers/names masked) are in `evidence/modal_infer_checks.json`, in the workdir only.

Findings:
- Removing the default system message (V3) does **not** stop the refusals. V3 is **not comparable** to V1 on these questions, so the manifest default became `v1_chat_fewshot`.
- **Both formats failed on both questions.**
- The original refusal classifier labelled V1's "without access … impossible to provide" output as passage-like, so the refusal patterns were widened. All six outputs are now classified as refusals and would fall back to the original question; the fallback rate is logged.
- Preflight "passage-like" rates (17/22, 17/20) were measured with the narrower patterns and may be overstated.
- Relevance to the question and clinical plausibility were inspected on these outputs: none contained clinical content usable as an expansion.

`query2doc.variant` remains **open**. Before freezing it, a larger comparison restricted to the 42 prompt-selection questions is needed (not run: the instruction limited this check to 2 questions).

### Check query truncation
Inputs were saved query texts with the actual MedCPT tokenizer and special tokens:
- 300 Forge pilot Query2doc queries (question [SEP] pseudo-document);
- 300 Chat queries with earlier content questions as history.

| Cap | Forge: question kept | Forge: expansion median retained / total | Forge: queries clipped | Chat: history median retained / total | Chat: queries clipped |
|---|---|---|---|---|---|
| 64 | 300/300 | 31 / 125 | 289/300 | 45 / 61 | 185/300 |
| 128 | 300/300 | 91 / 125 | 222/300 | 61 / 61 | 37/300 |
| 192 | 300/300 | 125 / 125 | 0/300 | 61 / 61 | 1/300 |
| 256 | 300/300 | 125 / 125 | 0/300 | 61 / 61 | 0/300 |
| 512 | 300/300 | 125 / 125 | 0/300 | 61 / 61 | 0/300 |

Other results:
- BM25 always sees the full text.
- Short queries (< 60 tokens, n = 20): embeddings are **byte-identical** at every cap, and OFF rankings are **identical** at every cap (2 questions).
- MedCPT supports at most 512 positions. Note that the MedCPT query encoder was trained on 64-token queries.

**Recommendation (not applied): compare cap 64 against cap 192 on development data.** 192 is the smallest tested cap that keeps essentially every expansion and history. Alternatively, keep 64 with `query_field_budget` (question first, then history, then expansion). The cap stays an open setting applied to all systems.

### Date parsing on real data and passing the dataset date format to the mask
These were CPU passes over all questions, using each patient's link table; no text was exported.

| Mask activation | legacy rules | explicit_v1 | preflight reference |
|---|---|---|---|
| Forge dev (1,420) | 1,112 | 1,124 | 1,114 |
| Chat (8,036, current question only) | 2,377 | 2,435 | 2,388 |
| DS (478) | 54 | 54 | 54 |

Re-check of known Forge operator failures. There are 646 dev questions that contain an operator and a date. The operator is ignored (all date terms bare) in **439 with the legacy rules and 256 with explicit_v1**. Inspection of a redacted sample shows the remainder is mostly legitimate bare-date phrasing ("During the D visit …, … after X", "On D, …"), plus a few cross-clause comparisons. This count is not directly comparable to the preflight's 352 "same-day" count, which used a different detector. Small differences from the preflight activation counts come from the vendored preflight-patched resolver and the new operator-aware extraction.

### Verify adapter switching (vLLM 0.33.0, LoRA enabled)
Three preflight adapters were used (<FORGE_DEV_PID_B>, <FORGE_DEV_PID_A>, <FORGE_DEV_PID_C>), with fresh package metadata attached.
- Each patient resolved to its own adapter, and each generation recorded that adapter's hash.
- Adapter output differed from base output for all three. The same prompt produced 3 distinct outputs across the 3 adapters.
- **Wrong-patient adapter** (patient B's files in patient A's slot) was **rejected**: pid and snapshot mismatch.

### Check Table 3 arm matching
Patient <FORGE_DEV_PID_C> (509 chunks), 2 dev questions, Hybrid, OFF.
- Concept-only, Base policy and Patient LoRA have **identical** ordered concepts, slots (2 and 3 entity channels), weights, depth and fusion: 0 mismatches.
- Searches counted separately per arm:

| Arm | Intended concept searches | Policy searches | Policy-fallback concept searches |
|---|---|---|---|
| Concept-only | 3 | 0 | 0 |
| Base policy | 0 | 3 | 0 |
| Patient LoRA | 0 | 3 | 0 |

- Replay equals direct scoring in 8/8 cases.

### Reference-vs-package comparison
| Reference | Questions | Result |
|---|---|---|
| Temporal-boost pilot `B0_off`, `B0_on_replay` (Original Hybrid) and `Q1_off`, `Q1_on_replay` (Query2doc Hybrid, stored pseudo-documents) | `<FORGE_DEV_QID_1>` (7 chunks), `<FORGE_DEV_QID_2>` (387 chunks) | Chunk IDs identical over the stored prefix (≤ 28 chunks); **full visit ranking identical** (7 and 310 visits); mask sizes identical (4, 28); max score difference **4.8e-9**, which is rounding in the stored files (8 decimals); within tolerance. Identical under both boundary-rule sets for these questions |
| Preflight classic full rankings (BM25, MedCPT, Hybrid) | `<FORGE_DEV_QID_1>`, `<FORGE_DEV_QID_3>` | Full chunk ranking identical; max score difference 5e-11 |

### Reader (Qwen2.5-7B, bf16, max_model_len 8192) and evidence packing
Two Forge dev questions were run under four conditions: none, retrieved OFF, retrieved ON, gold.
- Largest packed prompt: 1,453 tokens. The same prompts also fit the 32B tokenizer (1,419 and 838 tokens).
- The ON/OFF pair that packed to an identical prompt was **reused** from the generation cache (1 of 2).

### Check answer extraction
Run on saved preflight reader outputs:

| Reader | Open answers: final-answer line | Open answers: full text | MCQ: invalid |
|---|---|---|---|
| 7B | 3 | 3 | 0/3 |
| 32B | 6 | 0 | 0/3 |

New outputs from the package's 7B reader both used the final-answer line.

### Review teacher–question overlap
Aggregates only, over all 124 Forge dev patients, threshold 0.8.
- **74 of 135,744** training examples were flagged: 72 question-style expressions and 2 aliases, **all with complete overlap**, in 38 patients. They are excluded.
- **318 of 131,113** target keywords/trajectories (71 patients) are stripped from the policy targets.
- No entity lost all of its targets.
- Results are insensitive to the threshold: 0.6 gives 77 examples, 1.0 gives 74.

A first, looser rule flagged 648 examples because multi-word clinical concept names legitimately appear in questions and answers. It was refined: trigram containment now applies only to free-text fields (question expressions, trajectories); names, aliases and keywords are flagged only on exact equality. This is a manifest setting (`teacher_overlap.containment_fields`).

Note: the existing pilot and preflight adapters were trained **before** this filter.

### Data import on real files (counts only)
| Dataset | Result |
|---|---|
| Forge | 10,742 questions; dev 1,420 / test 9,322; 20 with more than 5 gold visits; question hashes match the inventory (0 mismatches) |
| DS | 478 QA questions; 332 retrieval-eligible across 47 patients |
| Chat | 8,036 content questions; gold mapping 5,678 single / 2,136 multi / 214 partially mapped / 8 unresolved (**exactly** the preflight counts); section-bounded index 69,709 sections / 78,224 chunks (exact) |

Prompt-selection cohort: 42 questions from 30 Forge dev patients, flagged.

### Verify LoRA epoch completion (`train` lock: torch 2.8.0, transformers 4.56.2, peft 0.21.2; A10G 24 GB)
Recipe from the frozen configuration: r 16, alpha 32, dropout 0.05, 7 projections, lr 2e-4, batch 4 × accumulation 2, bf16, max_length 2048. Budget rule `epochs` (3 epochs, no step cap).

| Patient | Train / val examples | Prompt + completion tokens per epoch | Optimizer updates | Completed epochs | Train time | Peak GPU allocated / reserved |
|---|---|---|---|---|---|---|
| <FORGE_DEV_PID_A> (short) | 11 / 10 | 6,503 + 320 | 6 | 3.0 | 14 s | 10.8 / 16.2 GiB |
| <FORGE_DEV_PID_D> (longer), interrupted after 60 updates | 491 / 76 | 375,724 + 22,715 | 60 (checkpoint saved) | 0.98 | 270 s | 17.5 / 21.3 GiB |
| <FORGE_DEV_PID_D>, resumed from checkpoint-60 | same | same | 185 total | **3.0** | 562 s | 12.7 / 21.7 GiB |

Results:
- Re-running skipped both verified adapters.
- Saved files are adapter-only: `adapter_model.safetensors` (119.8 MB fp32), `adapter_config.json` and `tracecap_adapter.json`.
- The adapter loads with peft. Loading another patient's adapter is **rejected** (pid and snapshot mismatch).
- Validation loss decreased: 1.39 → 0.91 (short patient) and 2.22 → 1.70 (longer patient).

**Bug found and fixed by this check.** The first run stopped at 185 of 186 planned updates: HF counts the last partial accumulation step differently from ceil(n/8). The trainer treated that as "interrupted" and never saved the adapter (evidence: `modal_lora_checks_run1_bug.json`). Completion is now defined as "the training loop ended without the interruption callback", and completed epochs come from the trainer's own counter.

**Memory caveat.** The longer patient reserved up to 21.7 GiB (17.5 GiB allocated). That is above the 20 GB target and close to a 24 GB shard. Patients with longer examples may need `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or a smaller per-device batch with larger accumulation. The latter would change the recipe's memory profile, not the effective batch, and must be documented.

These two patients **cannot establish full training time** for large patients. Preflight measured roughly 2,700 s per 300 steps for a top-decile patient.

### GPU memory measured (A10G, 22.5 GiB visible; budget 20 GB → `gpu_memory_utilization` 0.844)
| Stage | Peak |
|---|---|
| Qwen2.5-3B vLLM with LoRA (Query2doc, concepts, policies) | 19.7 GiB device used; this is vLLM's preallocation at the budget, not the model's need |
| Qwen2.5-7B reader, vLLM, max_model_len 8192 | 18.6 GiB device used (preallocation at the budget) |

---

## B. Synthetic-only (CPU, no patient data)
Inside the extracted archive (clean temp directory, minimal environment `env -i`, no access to the checkout):
- Lockfile install (`scripts/setup_uit.sh core`).
- `scripts/validate.sh`: **ALL VALIDATION STEPS PASSED**. This covers `bash -n` of every script, config validation (local and UIT profiles), `--help` for every subcommand, the import check, **pytest 32/32**, the synthetic end-to-end test and the named checks.
- Synthetic CLI flow for every table, with **outbound network blocked** via a socket guard:
  - Table 1: 12 systems × OFF/ON on 3 datasets plus 2 native systems.
  - Table 2: 2 readers × 8 conditions plus judge and scoring.
  - Table 3: 5 rows, with Shared LoRA shown as MISSING.
  - Tables and statistics were produced.
- Replay equals direct scoring: **480/480** (CLI) plus the API smoke run.
- Inactive mask gives ON = OFF: all eligible cases.
- Checkpoint resume: the second `retrieve` reused 12/12 caches.
- Stale-cache detection: exit 2 with an error.
- Wrong-patient adapter rejection via CLI: exit 2.
- Slurm templates: `bash -n` OK, and the same command ran in local mode (`slurm/run_local.sh`). **`sbatch --test-only` was not possible: there is no Slurm here.**
- Absolute-path grep: none. No `import modal` in the runtime path.
- Metric example: Recall@5 = 2/3, Complete@5 = 0, RR = 0.5.
- Date suite: 22/22 (explicit_v1); legacy 13/22.
- Duplicate units are de-duplicated; DS single-note questions are excluded from ranking only; Chat partial gold is excluded from section scoring but kept in QA; invalid MCQ letters count as incorrect; questions with more than 5 gold units are kept in the denominator; export/import rejects a wrong prompt hash; MISSING runs are flagged, never zero.

## C. Untested (do not treat as passed)
- NV-Embed-v2, DR.EHR-large and Qwen3-Embedding-8B passage/query encoding on real data (`embed442` / `train` environments), and their memory.
- Hybrid RAG with the real PyLate ColBERT reranker. Only the synthetic stand-in was run.
- Qwen2.5-32B reader and Prometheus-2-8x7B judge: the export/import path was tested synthetically only; `offload run` never ran on a real model. Judge parsing was checked synthetically; judge reliability and the ~100-answer human review are **pending**.
- Teacher generation (DeepSeek-R1-Distill-Qwen-32B): not re-implemented; export/import of teacher outputs was tested synthetically only.
- Shared LoRA cross-fitting (`lora folds`, `lora train-shared`) and early stopping on validation patients: not run on GPU.
- `index chat-sections` with real MedCPT-Article embeddings: segmentation and chunk counts were verified on all data; embedding was not run.
- `leap models download` (needs network on UIT).
- Any held-out or cohort-wide run, and full-training time estimates. A short LoRA test cannot establish full training time.

## D. UIT-specific (must be checked by the user)
- `uv` availability and Python 3.12 download on UIT; the size of the `infer` / `train` / `embed442` environments against the quotas.
- GPU shard behaviour: actual free memory per `--gres=shard:1`, and whether vLLM's preallocation at 20 GB fits next to other tenants. Commands check the visible free memory against `resources.gpu_budget_gib` before loading (exit 3); `leap doctor --gpu-test` reports it.
- `sbatch`, `sacct`, `seff` and job arrays with `%N` on UIT; the partition/account/QoS fields in `configs/machine_uit.yaml`.
- Disk quota reporting (`quota -s`), data-root permissions, offline HF cache behaviour.
- Transfer of authorized data under the DUA (`optional/export_from_modal.sh`).

Diagnostics to send back (no patient text):
- `doctor.json`;
- the output of `scripts/validate.sh`;
- `sacct`/`seff` for the first GPU job;
- `datasets/*/IMPORT.json`;
- the output of `data validate`.

## Settings
**Recommended to freeze** (verified or unchanged from the frozen protocol):
- the temporal factor (1.5 / 1.0);
- the fusion rules;
- RRF k = 60;
- store-row ties;
- the full-depth cache and replay;
- the dataset date formats;
- the adapter identity check;
- separate counting of concept searches and policy-fallback searches;
- the packing cap of 3,500 tokens;
- the reader decoding;
- the judge protocol text;
- the statistics settings;
- the Forge split.

**Still open** (each is configurable; listed in `open_settings`):
- `query2doc.variant` (both formats refused on the two checked questions);
- `retrieval.query_encoder_max_tokens` (64 vs 192) and `query_field_budget`;
- `retrieval.single_component_normalization`;
- `temporal.boundary_rules`;
- `lora.budget.rule`;
- `lora.adapter_save_dtype`;
- `teacher_overlap.threshold`;
- `splits.chat` and `splits.ds`;
- `readers.answer_line_patterns`;
- `judge.seed_rule`.

## Remaining blockers
1. **Query2doc on Qwen2.5-3B** still produces refusals with both candidate formats on the checked questions. A decision on a larger set of prompt-selection questions is needed before Query2doc rows are meaningful.
2. **Adapter storage:** about 1,866 adapters × 119.8 MB (fp32, adapter-only) ≈ 223.5 GB, which exceeds the 100 GB quota; bf16 (~112 GB) still exceeds it. Batch-wise deletion after policy generation, or another storage location, is required.
3. Stages above one shard (32B reader, Prometheus judge, teacher) need an external large-GPU machine via export/import.
4. Chat/DS dev–test splits do not exist yet.

## Evidence files
Agent workdir `evidence/`:
- `modal_infer_checks.json`, `modal_trunc_checks.json`, `modal_reader_checks.json`, `modal_lora_checks.json` (+ `modal_lora_checks_run1_bug.json`), `modal_cpu_checks.json`;
- `teacher_overlap_review*.json`;
- `credits_*.json`;
- `logs/archive_test.log`.
