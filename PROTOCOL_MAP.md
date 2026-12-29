# PROTOCOL_MAP — LEAP Portable UIT Package (v0.4.0)

**v0.4.0 (CLI coverage + fixes).** Every condition below is runnable from the CLI and the manifest only: `leap plan --run <run> --full` lists all 78 Table 1, 48 Table 2 and 5 Table 3 (Forge) conditions with the exact commands, dependencies and present/MISSING status; `COMMAND_GUIDE.md` is the same list rendered for all three datasets. New in v0.4.0: `teacher generate`, `index build`, `data setup`; output isolation for `--shard` / `--pids` runs (per-shard part files merged by qid); one run name = one split + one science configuration (`RUN_META.json`); published baselines use the same information-cutoff eligibility as the LEAP systems. Parameters: `PARAMETER_MATRIX.md`.

This file maps every table row and condition in `upload/LEAP_Paired_Experimental_Plan_EN.md` to:
- the command that produces it
- the dataset split it uses
- the model revisions
- its inputs and outputs
- its metric

Paths are relative to `$LEAP_DATA_ROOT` (machine profile `paths.*`). `<run>` is the run name you choose, for example `dev1`. All model revisions are pinned in `configs/research_manifest.yaml` (`models:`).

## 0. Shared definitions

| Item | Definition in the package | Code |
|---|---|---|
| Datasets | `forge` = EHRForge (Internal-829); `chat` = EHRNote-ChatQA v1.0.0; `ds` = EHR-DS-QA | `data.py` |
| Retrieval unit | Forge: visit. Chat: note section (section-bounded chunks). DS: source note | `data.unit_key` |
| Splits | **Forge**: frozen dev (124 patients / 1,420 questions) and test (705 / 9,322), kept in the private manifest `$DATA_ROOT/manifests/forge_split.json` (not in the public package). **Chat and DS**: no split exists yet (`splits.chat` and `splits.ds` are open settings); every question carries `split: all` | `importers.py` |
| Prompt-selection patients | 30 Forge dev patients whose 42 questions were used to choose the Query2doc prompt format. They are flagged `prompt_selection_patient` and excluded from the development *decision* cohort | `$DATA_ROOT/manifests/prompt_selection_patients.json` (private) |
| Temporal states | OFF: factor 1.0. ON: factor 1.5, applied once to eligible matched chunks before per-channel sorting and fusion. ON is a CPU replay of the stored pre-boost cache | `scoring.py`, `pipeline.stage_retrieve` |
| Fusion | Hybrid = 0.5·minmax(BM25) + 0.5·minmax(MedCPT); a constant component contributes 0; weighted RRF k = 60; question weight 1; entity channels share a total weight of 1; ties by store row | `scoring.rank_channels` |
| Query encoder cap | `retrieval.query_encoder_max_tokens` (open setting, default 64): the MedCPT query encoder (retrievers `medcpt`, `hybrid`) of every system. NV-Embed-v2 and DR.EHR-large queries use `published_systems.nv_embed.max_length` / `published_systems.dr_ehr_large.max_length` (1024); Qwen3 uses 8192 | `encoders.py` |
| Time mask | Built from the **current question only**, with the dataset's date format (`forge` dmy, `chat`/`ds` mdy) and boundary rules `explicit_v1` (open setting). Generated text never reaches the parser | `temporal.py` |
| Statistics | Paired by question; patient-level bootstrap (10,000 reps, seed 42); two-sided patient-level sign-flip test (10,000 reps, seed 42); Holm correction within families | `stats.py`, `runs.stats` |

## 1. Table 1: retrieval (all three datasets)

There are 14 display rows. Each dataset has 26 ranking conditions: 12 paired systems × {OFF, ON} plus DR.EHR-large and Hybrid RAG (native). That gives **78 ranking conditions** across the three datasets.

Actual work per dataset is **14 scoring passes**: 12 cached scoring passes, where the ON state is a CPU replay of the same cache, plus 2 native passes. That is **42 scoring passes** in total, with 36 CPU replays. Each state still gets its own ranking file. `leap plan` prints this matrix with present/MISSING status.

| Display row | Conditions | Command (per dataset `D`) | Inputs | Output | Metric |
|---|---|---|---|---|---|
| DR.EHR-large | native (no multiplier) | `leap published --run <run> --dataset D --system dr_ehr_large --score` (env `embed442`; first `leap index embed --dataset D --encoder dr_ehr`) | bundles + `emb_dr_ehr.npy`; THUMedInfo/DR.EHR-large @daf56526; max_length 1024 = **adaptation** (card: 512) | `runs/<run>/D/rankings/dr_ehr_large__native__native.jsonl`, `scores/…` | Forge/Chat: R@5, C@5, MRR; DS: H@1, MRR |
| Hybrid RAG | native | `leap published … --system hybrid_rag --score` (env `train`, which contains PyLate; Qwen3 passage embeddings via `index embed --encoder qwen3`) | BM25 top-2000 + Qwen3-Embedding-8B @1d8ad4ca top-2000 → RRF 60 → Reason-ModernColBERT @e0bd6968 rerank (depth = all) | `hybrid_rag__native__native.jsonl` | same |
| BM25 / MedCPT / Hybrid / NV-Embed-v2 (Original) | OFF, ON | `leap retrieve --run <run> --dataset D --system original --retriever R --temporal both --score` | question (+ earlier Chat content questions) | `rankings/original__R__{off,on}.jsonl` | same |
| Query2doc + R | OFF, ON | `leap q2d …` (GPU, env `infer`) then `leap retrieve … --system query2doc --retriever R --temporal both` | Qwen2.5-3B @aa8e7253; variant `query2doc.variant`; BM25 query = question ×5 + pseudo-document; dense query = question [SEP] pseudo-document | `q2d/expansions.jsonl` (class + fallback), `rankings/query2doc__R__*.jsonl` | same |
| LEAP + R | OFF, ON | `leap concepts …`; `leap lora train …`; `leap policies --arm patient_lora …`; `leap retrieve … --system trace_cap --retriever R` | teacher outputs, patient adapter (verified metadata), concepts and policies | `policy/concepts.jsonl`, `policy/policies_patient_lora.jsonl`, `rankings/trace_cap__R__*.jsonl` | same |

Primary contrasts: Forge, Hybrid, OFF — LEAP vs Original and LEAP vs Query2doc on R@5, with equal priority and Holm correction over 2 (`evaluation.families.primary`). Run them with `leap stats --run <run>`.

## 2. Table 2: downstream QA (all three datasets, Hybrid)

There are 10 display rows. Each dataset has 16 logical conditions: 2 readers × (3 systems × {OFF, ON} + no retrieval + gold evidence). That gives **48 conditions** in total.

| Display row | Command | Inputs | Output | Metric |
|---|---|---|---|---|
| No retrieval (per reader) | `leap read --run <run> --dataset D --reader reader_7b --cond none` (32B: add `--export`, see §6) | question, permitted Chat history, Chat options | `qa/<reader>/none.answers.jsonl` → `leap judge …` (Forge/DS) → `none.scored.jsonl` | Forge/DS: Prometheus-2-8x7B score ≥ 4 = Correct %, Token-F1 secondary. Chat: MCQ accuracy (invalid = incorrect) |
| Original / Query2doc / LEAP, OFF and ON | `leap read … --cond retrieved --system S --state off|on` | Hybrid rankings from Table 1 | `qa/<reader>/S__hybrid__<state>.*` | same |
| Gold evidence | `leap read … --cond gold` | annotated units in chronological order, same 3,500-token cap; truncation logged | `qa/<reader>/gold.*` | same; Chat partial/unresolved gold sets get no gold condition |

Rules:
- **Packing.** Forge and Chat use the best chunk of each of the top-5 distinct units. DS uses up to 5 distinct chunks, which may share a note. The cap is 3,500 tokens and counts dates and headers. Passages are packed by rank, the last passage is trimmed, and the retained passages are then ordered chronologically with a stable ID.
- **Reuse.** A prediction is reused only for the same serialized prompt, reader revision and decoding: the generation cache key covers all three. A judgment is reused only for the same judge input, rubric, judge revision and settings.

## 3. Table 3: policy and adaptation (Forge, Hybrid, OFF, no reader)

| Row | Command | Notes |
|---|---|---|
| Original | reuse Table 1 `original__hybrid__off` | 1 search per question |
| Concept-only | `leap retrieve … --system concept_only --retriever hybrid --temporal off` | Same ordered concepts, slots, depth, weights and fusion as the policy arms. Concept searches are logged as *intended concept searches* |
| Base policy | `leap policies --arm base_policy …`, then `retrieve --system base_policy` | Qwen2.5-3B without an adapter |
| Shared LoRA (conditional) | `leap lora folds`, then `leap lora train-shared --fold k` (k = 0, 1), then `policies --arm shared_lora --folds folds.json`, then `retrieve --system shared_lora` | Patient-disjoint 2-fold cross-fitting with early stopping on held-out validation **patients**. Checkpoint/resume is supported. Measured cost ≈ $38–54 on A10G; exceeds a single 24 h job |
| Patient-specific LoRA | reuse Table 1 `trace_cap__hybrid__off` | |

Search counts per arm: intended concept searches, policy searches, policy-fallback concept searches and no-entity-search fallbacks. They are reported separately (`search_log`, `leap check table3-arm-matching`).

## 4. Appendices
- **A — DS groups.** Per-question `eligible_units` and `retrieval_eligible` are computed by `data import --dataset ds`. Random references come from `metrics.random_reference`; the earliest-note reference from `metrics.earliest_note_ranking`.
- **B — Gold sizes.** `n_gold` and `structurally_limited` (more than 5 gold units) are stored for each scored question.
- **C — Token-F1, invalid rates, judge parse failures.** All are in `qa/<reader>/<tag>.scored.jsonl`. The human review of about 100 answers is **pending** and is not implemented as an automated step.

## 5. Discrepancies and decisions (package vs frozen / preflight code)

| # | Topic | Frozen / preflight behaviour | Package | Status |
|---|---|---|---|---|
| 1 | Query2doc prompt on Qwen2.5-3B | Single user turn; Qwen silently injects its default system message, giving 22/22 refusals | `query2doc.variant`: `v1_chat_fewshot` (default) or `v3_no_default_system`. Dev check: V3 refused 2/2 and V1 refused 2/2 (not comparable). Unusable expansion → original question, logged, rate reported | OPEN: needs a larger comparison restricted to prompt-selection questions (see TEST_REPORT) |
| 2 | MedCPT query cap | 64 tokens clips expansions and Chat history | `retrieval.query_encoder_max_tokens` ∈ {64, 128, 192, 256, 512} applied to the MedCPT query encoder of all systems; optional `query_field_budget` (works with every dense encoder since v0.4.0) | OPEN (recommendation in TEST_REPORT) |
| 3 | Date parser | Hard-coded Forge flavour for all datasets; operators resolved as same-day | Dataset date format passed explicitly; `explicit_v1` boundary rules plus operator-aware extraction of month/year dates and "between X and Y"; `legacy_preflight` available | FIXED (format); OPEN (boundary rules) |
| 4 | Temporal cache | Top-5 only in some pilots | Full pre-boost per-channel component scores, normalization parameters, weights and store-row tie keys; ON replayed from the cache; replay == direct verified | FIXED |
| 5 | LoRA budget | Step cap 300 interrupts large patients (0.83 epoch) | `lora.budget.rule` = `epochs` (3, no cap, default) \| `tokens` \| `legacy_step_cap`; examples, tokens, steps and completed epochs logged per adapter; checkpoint/resume | OPEN |
| 6 | Adapter identity | Adapter selected by directory name only | `tracecap_adapter.json` with patient, dataset, split, snapshot hash, teacher hash, recipe hash, base revision and weights hash; any mismatch is rejected | FIXED |
| 7 | Teacher/benchmark overlap | Not checked | Input expressions overlapping benchmark questions or answers are excluded; overlapping target keywords/trajectories are stripped; threshold 0.8 (open) | FIXED (default rule); OPEN (threshold) |
| 8 | Concept-only labelling | Raw-phrase searches logged as "fallback" | Intended concept searches and policy-fallback concept searches are counted separately | FIXED |
| 9 | Reader answer extraction | Mixed rules | Prefer the explicit `FINAL ANSWER:` line, otherwise the full non-empty response; Chat invalid/missing letter = incorrect | FIXED (patterns OPEN) |
| 10 | Chat history | Preflight reader check showed the correct option text | Earlier CONTENT questions only (no answers, no source turns), current question first, used identically for retrieval and QA | CHANGED (documented) |
| 11 | Judge seed | 1000 + shuffled index | `judge.seed_rule`: `input_hash` (default, reusable per item) or `shuffled_index` (pilot) | OPEN |
| 12 | Concept de-duplication | Duplicates could occupy two slots | Concepts are de-duplicated after normalization before slot assignment | CHANGED (documented) |
| 13 | DR.EHR-large | Model card 512 tokens | max_length 1024, labelled as an adaptation (512 truncates 446/512 DS chunks) | DOCUMENTED |
| 14 | Teacher generation | Frozen 4-phase DeepSeek-R1-Distill-Qwen-32B code on 2 × 80 GB (Modal) | **Ported in v0.4.0** (`leap teacher generate`, `src/leap/teacher_gen.py`): same vendored prompts (byte-identical bodies, template hashes in `done.json`), model revision, decoding and engine settings; local vLLM (`--tensor-parallel`) or `--export` rounds through `offload run` / `offload import`; seeds per one-patient batch (byte identity with the frozen run is not expected at T = 0.6); output = the verified `teacher import` format. 124 Forge dev patients already exist | IMPLEMENTED |

Runs affected by the open settings: every Table 1/2 condition that uses Query2doc (#1), any MedCPT/Hybrid query longer than the cap (#2), every ON state (#3), every LEAP and Shared LoRA condition (#5, #7), all Forge/DS open-answer judgments (#9, #11).
