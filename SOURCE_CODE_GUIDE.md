# SOURCE_CODE_GUIDE — LEAP Portable UIT Package (v0.5.0; structure from v0.2.0–v0.4.0)

> **v0.5.0 rename (TRACE-CAP → LEAP), code map changes:**
> - `src/leap/` is the package (was `src/tracecap/`); `src/tracecap/__init__.py` is an import shim: a `sys.meta_path`
>   finder maps `tracecap.<x>` to the SAME module object `leap.<x>` (also for `python -m tracecap.cli`).
> - `src/leap/envcompat.py`: `LEAP_*` / `TRACECAP_*` resolution (`resolve`, `getenv`, `effective_environ` for profile
>   placeholders, `warn_conflicts`, `hf_home_override` for `LEAP_HF_HOME`); shell twin `slurm/env_compat.sh`.
> - `src/leap/cli.py`: entry points `leap` and `trace-cap`; `_system` / `_tag` map the alias `leap` to the legacy key
>   `trace_cap` (file names and hashes unchanged); `_prog` = invoked name.
> - `src/leap/__init__.py`: `LABEL`, `LEGACY_LABEL` (teacher-output label, hashed via `teacher_sha256`), `__version__`.
> - Legacy identifiers retained: see `CHANGELOG.md` v0.5.0.

This guide explains how the code is organised and how the pieces call each other. It is meant to be precise enough to debug from. Three companion files are generated from the code by `python scripts/gen_reference.py`, and `tests/test_docs.py` fails if they drift:
- `docs/CLI_REFERENCE.md`: every subcommand, flag, default and choice;
- `docs/CONFIG_REFERENCE.md`: every manifest and profile key, allowed values, fixed/open status, and the code that reads it;
- `docs/API_INDEX.md`: every public function and class.

The step-by-step Vietnamese runbook is `EXPERIMENT_RUNBOOK.md`.

## Contents
1. [Project overview](#1-project-overview)
2. [Directory tree](#2-directory-tree-caches-venvs-and-temporary-files-excluded)
3. [File-by-file reference](#3-file-by-file-reference)
4. [Key logic, in enough detail to debug](#4-key-logic-in-enough-detail-to-debug)
5. [Configuration reference](#5-configuration-reference)
6. [Data flow and artifacts](#6-data-flow-and-artifacts)

---

## 1. Project overview

**Purpose.** LEAP retrieves patient-specific evidence for longitudinal clinical question answering. A small LLM (Qwen2.5-3B-Instruct) is adapted per patient with LoRA. The adapted model turns each clinical concept in a question into a *retrieval policy*: grounded keywords plus search trajectories. Each policy becomes its own search channel; the channels are fused with the question channel. The package reproduces the three tables of the paired experimental plan on three datasets: EHRForge (`forge`), EHRNote-ChatQA (`chat`) and EHR-DS-QA (`ds`). Every stage can run locally or under Slurm on a 24 GB GPU shard. Stages that do not fit on one shard are exported, run elsewhere, and imported with hash verification.

**Architecture (in order of execution):**
1. **Canonical entities and teacher policies.** DeepSeek-R1-Distill-Qwen-32B produces, per patient: a summary, canonical entities, policies and question-style expressions. This runs outside the package (`teacher.py` handles export/import).
2. **Training corpus.** `lora.build_corpus` turns the teacher outputs into prompt/completion pairs. A held-out 15 % of entities form the validation set. The benchmark-overlap filter is applied here (`overlap.py`).
3. **Patient LoRA.** `lora.LoraTrainer` trains Qwen2.5-3B with r 16 / alpha 32 for 3 epochs, with checkpoints and resume. It writes `tracecap_adapter.json`.
4. **Policy generation.** `pipeline.stage_concepts` runs the base model once per question to extract concepts. `pipeline.stage_policies` then generates one policy per concept, using no adapter, the patient adapter or the shared adapter. Grounding and fallback accounting happen in `policy.py`.
5. **Per-channel retrieval.** `pipeline.stage_retrieve` builds one channel per question/concept (`policy.build_channels`). Each channel is scored with BM25 and/or a dense encoder (`data.PatientBundle`, `encoders.py`).
6. **Pre-boost score cache.** The complete component scores (before any boost) are serialised once per question: `scoring.ScoreCache`, stored as `.npz` plus a `.done.json` input hash.
7. **Temporal multiplier.** `temporal.question_mask` builds a time window from the current question only. In the ON state the matched eligible chunks are multiplied by 1.5 before each channel is sorted.
8. **Weighted RRF.** `scoring.rank_channels` uses k = 60, question weight 1 and a shared entity weight of 1; ties are broken by store row. Rankings are saved per state (OFF / ON).
9. **Evidence packing.** `packing.py` (called by `qa.build_reader_prompts`) takes the top-5 distinct units, packs them under a 3,500-token cap in rank order, then reorders them chronologically.
10. **Readers.** Qwen2.5-7B runs locally with vLLM; Qwen2.5-32B runs through export/import (`qa.stage_read`, `generation.py`, `exchange.py`).
11. **Judge.** Prometheus-2-8x7B, using the frozen protocol; a score ≥ 4 counts as Correct (`qa.stage_judge`, export/import).
12. **Metrics and statistics.** `metrics.score_question`, `qa.stage_qa_score`, and `stats.py` (patient bootstrap, sign-flip test, Holm).
13. **Tables.** `runs.write_tables` writes Markdown and CSV; MISSING outputs are flagged, never shown as zero.

**Who calls whom.** Every command enters through `cli.py` (`leap <subcommand>`). The CLI builds `config.Settings` (manifest + machine profile), selects questions and patients (`data.load_questions`, `cli._select_pids`), and then calls exactly one stage function:
- `pipeline.*` for Query2doc, concepts, policies, retrieval and retrieval scoring;
- `published.stage_published`, `indexing.*`, `importers.*`, `lora.*`, `teacher.*`;
- `qa.*` for reading, judging and QA scoring;
- `exchange.*` for offload;
- `runs.*` for tables, statistics and plans;
- `checks.*` and `doctor.report`.

The stage functions depend on the core libraries: `data`, `scoring`, `temporal`, `queries`, `prompts`, `policy`, `q2d`, `packing`, `readers`, `metrics`, `stats`, `adapters`, `overlap`, `encoders` and `generation`. Those import only `common` and `config`, plus the `vendored/` frozen modules.

```mermaid
flowchart TD
  subgraph prep[Data preparation]
    L[legacy files + processed bundles] -->|data import| Q[questions.jsonl / splits.json]
    CB[chat/bundle timeline] -->|index chat-sections| CS[chat/bundle_sections]
    B[bundles] -->|index embed| E[emb_nv_embed / emb_dr_ehr / emb_qwen3]
  end
  T[teacher outputs<br/>DeepSeek-R1-32B, external] -->|teacher import| TO[teacher/&lt;ds&gt;/&lt;pid&gt;]
  TO -->|lora train| AD[patient adapters]
  TO -->|lora folds + train-shared| SA[shared adapters]
  Q -->|q2d| QD[q2d/expansions.jsonl]
  Q -->|concepts| CO[policy/concepts.jsonl]
  CO -->|policies --arm base_policy / patient_lora / shared_lora| PO[policy/policies_&lt;arm&gt;.jsonl]
  AD --> PO
  SA --> PO
  QD --> R
  CO --> R
  PO --> R
  CS --> R
  E --> R
  R[retrieve: per-channel scores<br/>-> cache .npz] -->|replay x1.0 / x1.5| RK[rankings off / on]
  B -->|published| RKP[rankings native]
  RK -->|score| SC[scores/*.jsonl]
  RKP -->|score| SC
  RK -->|read: pack top-5, 3,500 tokens| RD[qa/&lt;reader&gt;/*.answers.jsonl]
  Q -->|read --cond none / gold| RD
  RD -->|judge, Forge/DS| JG[*.judge.jsonl]
  RD --> QS[*.scored.jsonl]
  JG --> QS
  SC --> TB[tables / stats]
  QS --> TB
```

---

## 2. Directory tree (caches, venvs and temporary files excluded)

```
LEAP/
├── README.md                  short entry point (EN) with links
├── README_UIT.md              Vietnamese quick start (points to EXPERIMENT_RUNBOOK.md for details)
├── EXPERIMENT_RUNBOOK.md      Vietnamese step-by-step runbook (all stages, all tables)
├── SOURCE_CODE_GUIDE.md       this file
├── PROTOCOL_MAP.md            table row -> command / split / model / inputs / outputs / metric
├── TRANSFER_LIST.md           prepared data and reusable artifacts to move separately (not in the archive)
├── VERIFICATION_REPORT.md     what was tested for v0.2.0 and how
├── TEST_REPORT.md             v0.1.0 test report (GPU checks on development samples)
├── CHANGELOG.md               code and documentation changes per version
├── MANIFEST.sha256            checksum of every file in the archive
├── pyproject.toml             package metadata, pinned dependencies, extras infer|train|embed442|test, uv conflicts
├── uv.lock                    locked resolution for Python 3.12 (all extras)
├── configs/
│   ├── research_manifest.yaml every scientific setting (models + revisions, retrieval, temporal, LoRA, readers, judge, stats)
│   ├── machine_uit.yaml       UIT paths/resources (only ${LEAP_PROJECT_ROOT} / ${LEAP_DATA_ROOT})
│   └── machine_local.yaml     same keys for a local workstation / CI
├── src/leap/              the Python package (see §3)
│   ├── resources/             judge protocol, Query2doc demonstrations, data manifest (IDs, counts, hashes only)
│   └── vendored/              frozen preflight modules, byte-identical (temporal resolver, link table, section vocabulary)
├── scripts/
│   ├── setup_uit.sh           create a private uv environment per extra from uv.lock
│   ├── validate.sh            offline validation of an unpacked package (syntax, config, CLI, pytest, synthetic run)
│   └── gen_reference.py       regenerate docs/CLI_REFERENCE.md, CONFIG_REFERENCE.md, API_INDEX.md (--check for drift)
├── slurm/
│   ├── common.sh              sourced by the templates: env vars, venv activation, `tc` wrapper
│   ├── gpu_stage.sbatch       one GPU stage on one shard
│   ├── gpu_array.sbatch       patient-sharded GPU job array (`--shard auto`)
│   ├── cpu_stage.sbatch       CPU-only stage
│   ├── submit.sh              creates the log directory, then sbatch (DRY=1 -> sbatch --test-only)
│   └── run_local.sh           the same command without Slurm (inside srun --pty)
├── tests/                     pytest suite (synthetic data only) incl. the documentation linter
├── fixtures/                  synthetic example of every input/output format (inputs/, outputs/)
├── docs/                      FORMATS, TEMPORAL_RULES, CHECKS + generated CLI/CONFIG/API references
└── (no optional/ directory: data export helpers for the private storage are kept outside the public tree)
```

---

## 3. File-by-file reference

How to read the table:
- **Run?** means the file is executed directly (Y) or imported only (N).
- **Edit?** means it must be edited before a run (Y) or not (N).
- Every Python module is run through `leap`, never directly. See `docs/API_INDEX.md` for the complete list of functions in each module.

### 3.1 Python package `src/leap/`
| File | Responsibility | Main functions / classes | Inputs / args | Outputs | Internal deps | Stage | Run? | Edit? |
|---|---|---|---|---|---|---|---|---|
| `__init__.py` | label, version | `LABEL`, `__version__` | – | – | – | all | N | N |
| `cli.py` | single entry point `leap`; patient/question selection; dispatch to stages | `build_parser`, `main`, `_select_pids`, `_questions`, `cmd_*` | CLI flags (docs/CLI_REFERENCE.md) | JSON summary on stdout; exit 0, or 2 on any `TraceCapError` | every module | all | Y (`leap`) | N |
| `config.py` | load manifest + profile, expand `${VAR}`, validate, environment, provenance | `Settings`, `load`, `validate`, `ALLOWED`, `export_resolved`, `software_versions`, `disk_free_gib`, `validate_profile` | YAML paths, `--set` overrides | `resolved_config.<stage>.json` | common | all | N | N |
| `common.py` | errors, hashing, atomic I/O, completion markers | `TraceCapError`, `StaleCacheError`, `AdapterMismatchError`, `MissingInputError`, `sha256_*`, `read/write_json(l)`, `append_jsonl`, `mark_done`, `is_done` | – | `<file>.done.json` markers | – | all | N | N |
| `data.py` | patient bundles (chunks, units, dates, links, BM25, embeddings), question loading | `PatientBundle`, `unit_key`, `load_questions`, `load_split`, `list_patients`, `BUNDLE_DIR` | `<datasets>/<ds>/<bundle>/<pid>/` | in-memory arrays | common, vendored | retrieval, QA | N | N |
| `importers.py` | legacy files → canonical `questions.jsonl`/`splits.json`; bundle validation against the private per-patient checksums; Chat gold mapping; private-manifest loader | `import_forge`, `import_chat`, `import_ds`, `validate`, `manifest`, `manifests_dir`, `private_manifest_path`, `prompt_selection` | `<legacy>/...` (see runbook §2) | `datasets/<ds>/{questions.jsonl,splits.json,IMPORT.json}` | indexing, config resources | data prep | N | N |
| `archives.py` | private data archives: deterministic build, verification, installation into DATA_ROOT (`--pids` filter, overwrite protection) | `archive_sets`, `export_archives`, `verify_archive`, `install_archive` | source tree laid out like DATA_ROOT; `<name>.tar.gz` + `.MANIFEST.json` | archives, `manifests/INSTALLED_<name>.json` | common | data prep | N | N |
| `indexing.py` | section-bounded Chat index, BM25 build, passage embeddings, Chat gold rule | `segment`, `chunk_span`, `build_chat_sections`, `map_chat_gold`, `embed_passages`, `build_bm25` | Chat timeline, tokenizer, encoder | `chat/bundle_sections/<pid>/`, `emb_<enc>.npy/.json` | vendored.links, data | data prep | N | N |
| `encoders.py` | query/passage encoders | `MedCPTQueryEncoder`, `MedCPTArticleEncoder`, `RemoteCodeEncoder` (NV-Embed-v2, DR.EHR), `Qwen3Embedder`, `SyntheticHashEncoder`, `query_encoder` | model ids/revisions from the manifest | float32 vectors | – | retrieval | N | N |
| `temporal.py` | question-only time mask; dataset date format; boundary rules; operator-aware extraction | `question_mask`, `question_terms`, `explicit_date_terms`, `parse_dates`, `operator_of`, `resolve_terms` | question text, chunk ids, link table, `dmy`/`mdy`, rules | boolean mask + info | vendored.temporal | retrieval (ON) | N | N |
| `scoring.py` | normalisation, channels, pre-boost cache, ranking kernel, replay and direct scoring | `Channel`, `ScoreCache`, `rank_channels`, `rank_from_cache`, `score_direct`, `ranking_record`, `top_k_entrants`, `minmax`, `shift_min` | component score matrices, weights, mask | `.npz` cache; ranking dicts | common | retrieval | N | N |
| `queries.py` | query composition and truncation report | `compose`, `truncation_report`, `base_query` | question, history, expansion, tokenizer | BM25 text, dense text, field spans | – | retrieval | N | N |
| `prompts.py` | verbatim Qwen ChatML renderer; concept/policy prompts; Query2doc variants; reader prompts | `render_qwen25`, `render_qwen25_no_system`, `build_concept_messages_cap`, `build_policy_prompt_cap`, `parse_policy_cap`, `q2d_prompt`, `reader_messages` | text | serialized prompt strings | – | policies, Query2doc, QA | N | N |
| `q2d.py` | Query2doc output cleaning, refusal classifier, fallback | `classify`, `expansion_or_fallback`, `clean_generation`, `relevance`, `repeated_4gram_frac` | raw generation | class, expansion or fallback | prompts | Query2doc | N | N |
| `policy.py` | concept parsing, keyword grounding, channel construction and search accounting | `concepts_from_output`, `RecordIndex`, `policy_from_output`, `build_channels`, `norm_expr` | model outputs, patient record texts | `Channel` list + search log | scoring | policies, retrieval | N | N |
| `pipeline.py` | stage orchestration (identical for local and Slurm) | `stage_q2d`, `stage_concepts`, `stage_policies`, `resolve_policy_adapter`, `stage_retrieve`, `stage_score`, `question_channels`, `run_dir` | Settings, questions, generator/encoder | `runs/<run>/<ds>/{q2d,policy,cache,rankings,scores}` | most core modules | retrieval | N | N |
| `published.py` | DR.EHR-large and Hybrid RAG native systems | `stage_published`, `rank_dr_ehr`, `rank_hybrid_rag`, `PyLateColBERT`, `SyntheticColBERT` | bundles + `emb_dr_ehr.npy` / `emb_qwen3.npy` | `rankings/<sys>__native__native.jsonl` | data, queries | retrieval (Table 1) | N | N |
| `generation.py` | vLLM generator with generation cache; cache-only generator for export; synthetic stub | `VLLMGenerator`, `CacheOnlyGenerator`, `SyntheticGenerator`, `AdapterRef`, `gpu_mem_utilization` | prompts, decoding, adapter | generations (cached in `runs/gencache/`) | exchange | policies, Query2doc, QA | N | N |
| `exchange.py` | generation cache key; export/import of jobs with hash checks | `gen_key`, `GenCache`, `export_jobs`, `verify_and_load_results`, `import_results` | jobs, results.jsonl | `exchange/<batch>/{jobs.jsonl,EXPORT.json,IMPORTED.json}` | common | offload | N | N |
| `lora.py` | training corpus + overlap filter, budget rule, trainer with checkpoints/resume, shared folds | `build_corpus`, `_budget`, `LoraTrainer`, `train_patients`, `shared_folds`, `train_shared`, `teacher_sha`, `recipe_sha` | teacher outputs, benchmark questions/answers | `adapters/<ds>/<split>/<pid>/`, `adapters/<ds>/shared/<name>/` | adapters, overlap, prompts | training | N | N |
| `adapters.py` | adapter metadata, identity check, storage estimate | `write_meta`, `verify_adapter`, `adapter_dir`, `shared_adapter_dir`, `storage_estimate`, `lora_param_count` | adapter directory | `tracecap_adapter.json` | common | training, policies | N | N |
| `overlap.py` | teacher-benchmark overlap index | `OverlapIndex.check`, `audit_examples`, `trigrams`, `norm_words` | expressions, benchmark questions/answers | flags and containment | – | training | N | N |
| `teacher.py` | teacher outputs: status, export inputs, verified import | `status`, `export_inputs`, `verify_outputs`, `import_outputs` | teacher directories | `teacher/<ds>/<pid>/TEACHER_META.json` | data, lora | teacher | N | N |
| `packing.py` | evidence selection and packing under the token cap | `select`, `pack`, header format | ranked chunks, tokenizer | evidence text + meta (retained, truncated) | – | QA | N | N |
| `qa.py` | reader prompts, read/judge/score stages, judge protocol | `build_reader_prompts`, `evidence_for`, `stage_read`, `stage_judge`, `stage_qa_score`, `judge_prompt`, `parse_judgment`, `judge_seed`, `qa_conditions`, `cond_tag` | rankings, questions, generator | `qa/<reader>/<tag>.{prompts_meta,answers,judge,scored}.jsonl` | packing, prompts, readers | QA (Table 2) | N | N |
| `readers.py` | answer extraction and normalisation | `extract_answer`, `parse_mcq_letter`, `score_mcq`, `normalize_answer`, `token_f1` | reader text | answer, branch, F1 | – | QA | N | N |
| `metrics.py` | retrieval metrics per question | `dedup_units`, `unit_metrics`, `note_metrics`, `ds_eligibility`, `random_reference`, `earliest_note_ranking`, `score_question` | chunk ranking, unit map, gold | metric dict | – | scoring | N | N |
| `stats.py` | paired statistics | `paired_diff`, `bootstrap_ci`, `signflip_test`, `holm` | per-question differences + patient IDs | estimates, CI, p | – | tables | N | N |
| `runs.py` | condition matrix, plan, Tables 1–3, statistics families | `table1_conditions`, `table2_conditions`, `table3_conditions`, `counts`, `plan`, `table1/2/3`, `write_tables`, `stats`, `contrast_paths` | `scores/`, `qa/` files | `runs/<run>/tables/{tables.md,table1-3.csv,stats.json}` | stats, qa | tables | N | N |
| `checks.py` | named checks and the synthetic end-to-end test | `synthetic_smoke`, `date_parsing`, `metrics_example`, `adapter_switching_synthetic`, `query_truncation`, `table3_arm_matching`, `teacher_overlap`, `answer_extraction`, `vendored` | Settings | JSON results | many | QA of the package | N | N |
| `doctor.py` | sanitized diagnostics | `report`, `gpu_info`, `slurm_info`, `paths_info` | Settings | JSON (no patient data) | config | setup | N | N |
| `synthetic.py` | synthetic fixtures and stub adapters | `build`, `adapters` | root dir | synthetic datasets/teacher/adapters marked `SYNTHETIC` | adapters, lora | tests | N | N |
| `vendored/temporal.py`, `links.py`, `sections.py` | frozen preflight modules (byte-identical, hashes in `checks.VENDORED_SHA`) | `extract_question_temporal`, `resolve_term`, `constraint_mask`, `build_links`, section vocabulary | – | – | – | temporal, indexing | N | **never edit** |
| `resources/*.json` | judge protocol, Query2doc demonstrations, `expected_counts.json` (counts + source-file hashes only; no IDs) | – | – | – | – | all | N | N |

### 3.2 Configs, scripts, Slurm, tests, other files
| File | Responsibility | Inputs / args | Outputs | Run? | Edit before runs? |
|---|---|---|---|---|---|
| `configs/research_manifest.yaml` | scientific settings | – | – | N | **Only to decide OPEN settings** (record each change) |
| `configs/machine_uit.yaml` | UIT paths and resources | env `LEAP_PROJECT_ROOT`, `LEAP_DATA_ROOT` | – | N | Y if your site needs `slurm.partition/account/qos` (documentation only; pass them to sbatch) |
| `configs/machine_local.yaml` | local profile | same | – | N | N |
| `scripts/setup_uit.sh` | private uv env per extra from `uv.lock` | `core\|infer\|train\|embed442\|all` | `$LEAP_DATA_ROOT/envs/<env>` | Y | N |
| `scripts/validate.sh` | offline validation | env roots | console; exit ≠ 0 on failure | Y | N |
| `scripts/gen_reference.py` | generated docs | `[--check]` | `docs/{CLI_REFERENCE,CONFIG_REFERENCE,API_INDEX}.md` | Y | N |
| `slurm/common.sh` | env + venv activation; `tc` wrapper | `LEAP_ENV` | – | N (sourced) | N |
| `slurm/gpu_stage.sbatch` | one GPU job: `--gres=shard:1 --cpus-per-task=8 --mem=16G --time=72:00:00` | leap args | `%x-%j.out/.err` in the submit dir | Y (sbatch) | N (override with sbatch options) |
| `slurm/gpu_array.sbatch` | patient-sharded array (`LEAP_NUM_SHARDS`, `--shard auto`) | leap args | `%x-%A_%a.out/.err` | Y | N |
| `slurm/cpu_stage.sbatch` | CPU job: 4 CPU, 8 GB, 24 h | leap args | logs | Y | N |
| `slurm/submit.sh` | `mkdir` log dir, `cd` there, `sbatch` (`DRY=1` → `--test-only`) | `gpu\|cpu\|array [sbatch opts] -- args` | job id | Y | N |
| `slurm/run_local.sh` | same command without Slurm | leap args | stdout | Y | N |
| `scripts/export_private_data.sh` | rebuild the private data archives from an authorized source tree (wraps `data export-archives` + `verify-archive`) | `<source_root> <out_dir> [names]` | `*.tar.gz` + `.MANIFEST.json` + `.sha256` | Y (authorized environment only) | N |
| `tests/test_*.py`, `tests/conftest.py` | pytest (synthetic) incl. `test_docs.py` (doc linter) | – | – | Y (`pytest`) | N |
| `fixtures/` | synthetic examples of every format | – | – | N | N |
| `pyproject.toml`, `uv.lock` | dependencies and lock | – | – | N | N (re-lock only for a new release) |

---

## 4. Key logic, in enough detail to debug

### 4.1 Scoring, pre-boost cache, temporal multiplier and replay (`scoring.py`, `pipeline.stage_retrieve`)

**Building the channels.** For each question, `question_channels` builds the channel list. Channel 0 is always the question. The BM25 text is the question repeated ×5 plus the Query2doc pseudo-document (`query2doc.sparse_repeat`). The dense text is the question, then the earlier Chat content questions, then `" [SEP] "` and the pseudo-document. Entity channels come from `policy.build_channels`.

**Component scores.** Every channel gets raw component scores over **all** chunks of the patient:
- BM25 comes from `PatientBundle.bm25_scores`, using the bm25s index with the same calls as the frozen store.
- Dense scores are the dot product of `emb[_<enc>].npy` with the query vector.

**Channel score** (`ScoreCache.channel_score`):
- Hybrid = 0.5·minmax(BM25) + 0.5·minmax(dense).
- A single-component retriever uses minmax, or `shift_min` (subtract the minimum only if it is negative), per `retrieval.single_component_normalization`.
- `minmax` divides by `(max-min) or 1`, so a constant component becomes all 0.

**Cache identity.** `ScoreCache` stores chunk ids, store rows, the public channel description, component weights, raw matrices, normalisation, RRF k, the mask, eligibility and metadata, in `cache/<system>__<retriever>/<qid>.npz`.
- The **identity hash** written to `<qid>.npz.done.json` is `sha256` over: the channels (texts and weights), the mask, the eligibility vector, and the metadata (snapshot hash of `chunks.jsonl`, science hash of the `retrieval`/`temporal`/encoder/`chat_history`/`sparse_repeat` settings, dataset, system, encoder name).
- On rerun, `is_done` returns *skip* only if the recorded input hash matches **and** the `.npz` still has its recorded file hash.
- Otherwise it raises `StaleCacheError`. The CLI prints the message and exits with code **2**. Fix it with `--force` or a new `--run` name.

**Ranking kernel** (`rank_channels`):
1. `mult = 1` everywhere, or `factor` (1.5 in ON) on masked chunks.
2. For each channel, `adj = score × mult`, then sort eligible chunks by `(-adj, store_row)` to get ranks.
3. `fused = Σ_c w_c / (60 + rank_c)`.
4. Final order: `(-fused, question-channel rank, store_row)`.

Chunks outside the information cutoff (`PatientBundle.eligible(cutoff)`) are excluded in both states. No dataset has per-question cutoffs, so every question uses its patient's full snapshot.

**Replay vs direct.**
- `rank_from_cache` replays from the **reloaded** `.npz`: after writing, the cache is loaded again before ranking.
- `score_direct` is an independent path that recomputes the scores live.
- `--verify-direct` asserts identical order and fused scores within `atol=1e-12`. Verified 480/480 on synthetic data and 8/8 on real Forge development questions.

**Inactive mask.** No mask, or a mask that is not active, gives `mult ≡ 1`, so ON = OFF exactly. `top5_vs_off` in ON records lists which units entered or left the top 5 and whether they were masked.

### 4.2 Temporal mask (`temporal.py`)

**Entry point.** `question_mask(question, chunk_ids, links, date_format, boundary_rules)`; it receives only a string.

**Term extraction.**
- Under `explicit_v1`, dates come from `explicit_date_terms`, which keeps the operator for month and year dates.
- "between/from D1 … and/to D2" becomes one term when the dates are joined within one clause. The opener may be up to 10 words before D1, and the joining text must be ≤ 10 words with no `?.;`.
- A strong operator counts up to 14 words before the date within the clause. Weak operators (`by`, `through`, `up to`, `post`, `as of`) count only when they directly precede the date.
- A bare year counts only after a temporal preposition and never before a dose unit.
- Non-date terms come from the vendored extractor.

**Resolution.** `resolve_terms` uses `_resolve_explicit` for date terms. The inequalities are listed in `docs/TEMPORAL_RULES.md`. Bare day dates use the frozen dataset rule through the vendored resolver; everything else uses the vendored resolver. Document dates are compared at day level.

**Mask.** `V.constraint_mask` combines the constraints. If no chunk matches, the mask is inactive (`None`).

**Dataset format.** `forge` → `dmy`; `chat`/`ds` → `mdy`. Slash dates that are invalid in the dataset order but valid swapped are swapped and flagged `slash_swapped`.

**Debugging.** `leap check date-parsing` prints every synthetic case with expected vs obtained visits. A ranking record's `mask_info` holds the resolutions (`how`), with the terms removed.

### 4.3 Policy grounding and fallback accounting (`policy.py`, `pipeline.stage_policies`)

**Concepts** (`concepts_from_output`): parse the JSON list, keep items that pass `is_concept_cap`, de-duplicate by `norm_expr` (a change vs the frozen code, documented), and keep at most `retrieval.max_entities` (5).

**Policies** (`policy_from_output`): parse with `parse_policy_cap`. Keywords are **grounded**: a keyword is kept only if its normalised form occurs in the patient's normalised record (`RecordIndex`). A policy is `valid` if it parses and at least one keyword survives.

**Channels** (`build_channels`):
- Concept-only: each concept becomes a search labelled `intended_concept`.
- Policy arms: a valid policy becomes one search of kept keywords plus trajectories, labelled `policy`. An invalid policy becomes a search for the raw concept, labelled `policy_fallback_concept`.
- Empty searches are dropped and counted. If nothing remains, `no_entity_search=True` and the question channel is used alone.
- Each entity channel gets weight `1/len(planned)`.

The counts per question are stored in `search_log`, and per arm by `leap check table3-arm-matching`.

**Adapter selection** (`resolve_policy_adapter`): `patient_lora` loads `adapters/<ds>/<split>/<pid>/` only after `verify_adapter` succeeds (see §4.5). `shared_lora` loads `adapters/<ds>/shared/<name>/` and refuses if the patient is in that adapter's `train_pids` or `val_pids`.

**Policy cache.** One record per question in `policy/policies_<arm>.jsonl`, keyed by `inputs_sha256 = sha(concept names, adapter sha, summary sha)`.
- If the adapter is missing, records with `status: adapter_missing` are written for questions not done yet. Downstream retrieval then reports them as `MISSING_INPUT`.

### 4.4 LoRA trainer and resume (`lora.py`)

**Corpus** (`build_corpus`): every entity contributes one example per variant (canonical name, aliases, question expressions). The target is the policy JSON `policy_target_text_cap`. 15 % of entities (seed `42-<pid>`) form the validation set.

**Overlap filter:**
- **Input side:** a variant that overlaps benchmark text is excluded. Exact equality with a benchmark question always counts; so does exact equality with a ≥3-word answer. Trigram containment ≥ `teacher_overlap.threshold` counts for the fields in `containment_fields`, as does a ≥6-word substring of a question.
- **Target side:** flagged keywords and trajectories are stripped from the target; an entity with no target left is dropped.
- The audit counts are written to the adapter metadata.

**Budget** (`_budget`):
- `epochs`: `max_steps = ceil(n_train / (batch 4 × accumulation 2)) × 3`.
- `tokens`: steps derived from `token_cap`.
- `legacy_step_cap`: `min(step_cap, epochs × steps per epoch)`.

**Training.** HF `Trainer` with bf16, gradient checkpointing and completion-only labels. Checkpoints go to `<adapter>/_checkpoints/` every `lora.checkpoint_every_steps` (50) and when interrupted; `save_total_limit=1`.

**Resume.** On restart, the newest `checkpoint-*` is used automatically.
- **Completion rule** (fixed in v0.1.0 testing): a run is complete when the training loop ends *without* the package's interruption callback firing. HF may count the last partial accumulation step differently; a run that ended at 185 of 186 planned steps used to be treated as interrupted and never saved.
- `completed_epochs` is read from `trainer.state.epoch`.

**Saving.** Only `adapter_model.safetensors` (fp32 by default, 119.8 MB) and `adapter_config.json` are kept. Then `tracecap_adapter.json` is written and `_checkpoints/` is deleted.
- An interrupted run writes `training_progress.json` and keeps its checkpoints.

**Skip.** `train_patients` skips any patient whose adapter verifies against the current snapshot, teacher hash, recipe hash and base revision.

**Shared LoRA:**
- `shared_folds` makes a patient-disjoint 2-fold split with seed 42. Each fold's adapter trains on the other fold minus 15 % validation patients, and is applied only to its own fold.
- `train_shared` uses early stopping on validation-patient loss: `eval_every_steps` 100, patience 3.

### 4.5 Adapter metadata check (`adapters.verify_adapter`)

**Checks, in order:**
1. `tracecap_adapter.json` and the weights exist; otherwise `MissingInputError`.
2. Each expected field equals the recorded one: `scope`, `dataset`, `pid`, `split`, `snapshot_sha256` (hash of the patient's `chunks.jsonl`), `teacher_sha256` (hash over the four teacher files), `recipe_sha256` (hash of the recipe, budget, save dtype and overlap settings), `base_revision`.
3. The weights hash equals the recorded `adapter_sha256`.

Any mismatch raises `AdapterMismatchError`, which the CLI reports as exit code 2. The message lists each field as `adapter=… expected=…`.

### 4.6 Evidence packer (`packing.py`, `qa.evidence_for`)

**Selection.**
- Forge/Chat: the first chunk of each of the first 5 distinct units in ranking order.
- DS: the first 5 distinct chunks.
- Gold: all chunks of the annotated units, ordered by (date, visit order, row).

**Packing in rank order.** Each passage costs `header + text (+ "\n\n")` tokens of the **reader** tokenizer. The header is `[S<i> | date: YYYY-MM-DD | <unit label>]`; its length is budgeted with the widest index.
- The first passage that does not fit is trimmed to the remaining room, or dropped if fewer than 16 tokens remain. Later passages are not added.

**Reordering.** Retained passages are ordered chronologically and relabelled S1..Sn.

**Safety net.** The final string is re-measured. If token merges push it over 3,500 tokens, the chronologically last passage is trimmed until it fits. `meta` records `fits`, `truncated`, the IDs in rank and chronological order, and the evidence hash.

**Reader prompt.** `prompts.reader_messages` is rendered with `render_qwen25`, which is byte-identical to the Qwen chat template (verified). `fits` requires `n_prompt_tokens + 256 ≤ 8192`.

### 4.7 Answer extraction (`readers.py`) and judge parser (`qa.py`)

**Open answers** (`extract_answer`):
- The last line matching `^\s*\**\s*final answer\s*\**\s*:\s*(.+)$` (case-insensitive) gives branch `final_line`.
- Otherwise the full non-empty text gives `full_text`; empty text gives `empty`.
- The patterns come from `readers.answer_line_patterns`.

**Token-F1.** SQuAD normalisation: lower-case, remove punctuation and articles, collapse whitespace.

**MCQ** (`parse_mcq_letter`): strict leading letter first, else a unique lenient "answer/option X". No letter or several distinct letters means invalid, which is **incorrect**.

**Judge.**
- Prompt: the protocol's system text + `"\n\n"` + absolute-grading body (instruction with the question, the extracted answer, the reference, the rubric) as one user turn of the Mixtral template.
- Seed: `1000 + sha256(prompt) mod 1e6` (`judge.seed_rule=input_hash`), or `1000 + index` with `shuffled_index`.
- Decoding: temperature 1.0, top_p 0.9, repetition penalty 1.03, max 1,024 tokens.
- `parse_judgment` takes the **last** `[RESULT] n` (n in 1–5). If none is found, one retry with seed + 500000; still none counts as a parse failure.
- `correct = score ≥ 4`; a parse failure counts as not correct.

### 4.8 Retrieval metrics (`metrics.py`)

**Unit ranking.** `dedup_units` keeps the first occurrence of each unit in chunk order. For Chat, a section's rank is the rank of its best chunk.

**Forge and Chat** (`unit_metrics`):
- `recall@5 = |G ∩ top5| / |G|`
- `complete@5 = 1[G ⊆ top5]`
- `mrr = 1 / rank of the first gold unit` over the full ranking
- `hit@1`

Questions with |G| > 5 stay in the denominator and are flagged `structurally_limited`.

**DS** (`note_metrics`):
- Requires ≥ 2 eligible notes and a verified source among them; otherwise the question is excluded from ranking only.
- The ranking is restricted to eligible notes; `hit@1` and `mrr`.
- Random reference: Hit@1 = 1/N, RR = H_N / N. Earliest-note reference: oldest first, ties by note id.

**Worked example.** 3 gold units with hits at ranks 2 and 4 give R@5 = 2/3, C@5 = 0, RR = 0.5 (`leap check metrics-example`).

### 4.9 Statistics (`stats.py`, `runs.stats`)

**Pairing** (`runs._paired`): question-level values of A and B on their **common** `ok` questions. The number of unpaired questions is reported as `n_not_paired`.

**Bootstrap** (`bootstrap_ci`):
- Resamples **patients** with replacement, 10,000 replicates, `numpy.default_rng(42)`.
- Statistic = Σ patient sums / Σ patient question counts, i.e. the mean over questions; 95 % percentile interval.

**Sign-flip test** (`signflip_test`):
- Flips the sign of each patient's summed difference.
- `p = (1 + #{|T*| ≥ |T|}) / (1 + reps)`, two-sided.
- Uses `evaluation.randomization.reps/seed`; until v0.2.0 it used the bootstrap's values, which were identical.

**Holm** (`holm`): step-down adjusted p within each family in `evaluation.families`.
- `primary`: two Forge Hybrid OFF R@5 contrasts.
- `temporal_secondary`: LEAP ON vs OFF for R@5 and both readers' Correct %.
- If an input is MISSING, that contrast is reported as `MISSING (family incomplete)`.

### 4.10 Table planner and exporter (`runs.py`)

**Condition matrix.**
- `table1_conditions`: 2 native + 4 retrievers × 3 systems × 2 states per dataset (78 in total, 42 scoring passes, 36 CPU replays).
- `table2_conditions`: 2 readers × 8 tags (48).
- `table3_conditions`: 5 rows; the Shared LoRA row is dropped when `tables.table3_include_shared_lora: no`.

**Plan.** `plan` checks for each expected `scores/*.jsonl` and `qa/<reader>/<tag>.scored.jsonl` file and prints the command that produces it.

**Table cells.** `_agg` averages `status == ok` rows.
- A missing file or no ok rows gives `MISSING`.
- If some rows are MISSING, the value is marked `*` (`INCOMPLETE`).
- Markdown cells are "ON (OFF)"; the CSV is long-format with n, n_patients and n_missing.

---

## 5. Configuration reference

The complete, generated table is in **`docs/CONFIG_REFERENCE.md`**: every key, its default, allowed values, FIXED/OPEN/set status, scientific vs hardware, the modules that read it, the experiments it affects, and its meaning. The summary below highlights what matters most.

**Research settings that must stay fixed for the paper** (the validator refuses other values, or they are frozen protocol):
- temporal factor 1.5 / 1.0;
- RRF k = 60;
- Hybrid weights 0.5 / 0.5;
- tie rule `store_row`;
- mask source `question_only`;
- dtype bf16 and quantization `none`;
- the LoRA recipe (`lora.recipe.*`);
- reader decoding (greedy, 256 new tokens, max_model_len 8,192) and evidence cap 3,500 / 5 units;
- the judge protocol file and threshold 4;
- the evaluation settings (10,000 reps, seed 42, Holm α 0.05);
- the model revisions (`models.*`);
- the Forge split.

**Hardware settings that may change for UIT** (machine profile, GiB units, see `memory.py`): every `paths.*`, `resources.gpu_budget_gib`, `resources.gpu_slice_gib`, `resources.vllm_gpu_memory_utilization`, `resources.vllm_max_num_seqs`, `resources.tensor_parallel`, `resources.teacher_*`, `resources.embed_batch_size`, `resources.expandable_segments`, `resources.enforce_memory_fraction`, `resources.cpu_threads`, and the `quota.*` and `offline` keys. Output-affecting ones (TP, max_num_seqs, GPU, library versions) are locked per run + stage (`execfp.py`).
- `resources.cpus_per_task / time_limit / gpu_request / array_concurrency` and `slurm.*` are **documentation only**; `resources.ram_budget_gib` is only compared with the measured RSS. The templates in `slurm/` hard-code `--gres=shard:1 --cpus-per-task=8 --mem=16G --time=72:00:00` (GPU) and `4 / 8G / 24:00:00` (CPU).
- To change resources, pass sbatch options, for example `slurm/submit.sh gpu --mem=12G --time=24:00:00 -- …`. sbatch command-line options override `#SBATCH` lines. None of this changes the science.

**Still-open research settings** (listed in `open_settings`; decide them on development data before `status: frozen`):

| Setting | Options | Affects |
|---|---|---|
| `query2doc.variant` | `v1_chat_fewshot` (default) vs `v3_no_default_system`. Both refused on the two checked prompt-selection questions | every Query2doc row in Tables 1–2 |
| `retrieval.query_encoder_max_tokens` | 64 (default) vs 192 (recommended comparison). 64 clips 289/300 Forge Query2doc queries and 185/300 Chat history queries | every MedCPT/Hybrid ranking of all systems |
| `retrieval.query_field_budget` | — | same as the query cap |
| `tables.table3_include_shared_lora` | `conditional` (default: the row stays MISSING until trained and valid) / `yes` / `no` | Table 3 |
| `temporal.boundary_rules` | `explicit_v1` vs `legacy_preflight` | every ON state |
| `lora.budget.rule` | `epochs` (3, no step cap) / `tokens` / `legacy_step_cap` | every adapter |
| `lora.adapter_save_dtype` | `float32` / `bfloat16` | adapter storage |
| `teacher_overlap.threshold` | 0.8 (0.6 → 77 flagged examples, 1.0 → 74) | every adapter |
| `retrieval.single_component_normalization` | `minmax` / `shift_min` | BM25-only and dense-only rows |
| `readers.answer_line_patterns` | — | Forge/DS Token-F1 and judge input |
| `judge.seed_rule` | `input_hash` / `shuffled_index` | Forge/DS Correct % |
| `splits.chat`, `splits.ds` | no split defined yet | Chat/DS development decisions |

Overrides on the command line (`--set key=value`) pass the same validator and are recorded in `resolved_config.<stage>.json`.

---

## 6. Data flow and artifacts

| Artifact | Created by | Path (under `$LEAP_DATA_ROOT`) | Format | Consumed by | Regenerate when |
|---|---|---|---|---|---|
| Processed bundles | exported (TRANSFER_LIST) / existing | `datasets/<ds>/bundle/<pid>/{chunks.jsonl,timeline.jsonl,emb.npy,bm25_index/,links.parquet}` | JSONL, npy (float16), bm25s, parquet | every stage | never (checksums in the private `$DATA_ROOT/manifests/patients_<ds>.csv`; `data validate`) |
| Section-bounded Chat index | `index chat-sections` | `datasets/chat/bundle_sections/<pid>/{chunks.jsonl,units.json,emb.npy,bm25_index/,links.parquet,store_meta.json}` | same | Chat retrieval, Chat import (units) | when `timeline.jsonl` changes (`store_meta.timeline_sha256`) |
| Extra passage embeddings | `index embed --encoder nv_embed\|dr_ehr\|qwen3` | `<bundle>/<pid>/emb_<enc>.npy` + `emb_<enc>.json` | float16 + JSON (revision, chunks hash) | nv_embed retriever, published systems | when the chunks hash or model revision changes (skipped otherwise) |
| Canonical questions + splits | `data import` | `datasets/<ds>/{questions.jsonl,splits.json,IMPORT.json}` | JSONL/JSON | every stage | when the legacy inputs change (input hashes in `IMPORT.json`) |
| Patient / question manifests (IDs, splits, prompt-selection patients) — PRIVATE | archives `forge_core`/`chat_core`/`ds_core` (`data install-archive`) | `$DATA_ROOT/manifests/` (or `$LEAP_MANIFESTS`) | JSON/CSV | `data import`, `data validate`, `--exclude-prompt-selection` | never |
| Teacher outputs (canonical entities, policies, expressions, summary) | external teacher + `teacher import` | `teacher/<ds>/<pid>/{summary.json,entities.jsonl,policies.jsonl,expressions.jsonl,TEACHER_META.json}` | JSON/JSONL | `concepts` (summary), `lora train`, `policies` | when the bundle snapshot changes |
| Training examples + overlap audit | in memory in `lora train` (counts saved) | `tracecap_adapter.json → overlap_audit`, `training` | JSON | – | with the adapter |
| Patient adapters | `lora train` | `adapters/<ds>/<split>/<pid>/{adapter_model.safetensors,adapter_config.json,tracecap_adapter.json}` | safetensors + JSON | `policies --arm patient_lora` | when snapshot, teacher, recipe or base revision changes (verified skip otherwise) |
| Shared adapters | `lora folds` → `lora train-shared` | `adapters/<ds>/shared/<prefix><fold>/` + folds JSON | same | `policies --arm shared_lora --folds` | as above |
| Concepts | `concepts` | `runs/<run>/<ds>/policy/concepts.jsonl` | JSONL (`prompt_sha256`, `kept[]`) | `policies`, retrieval of policy/concept arms | when the prompt changes (prompt hash) |
| Policies | `policies --arm …` | `runs/<run>/<ds>/policy/policies_<arm>.jsonl` | JSONL (`inputs_sha256`, per-concept grounding) | retrieval | when concepts, adapter or summary change |
| Query2doc pseudo-documents | `q2d` | `runs/<run>/<ds>/q2d/expansions.jsonl` | JSONL (class, fallback, expansion, `prompt_sha256`) | retrieval `--system query2doc` | when the prompt/variant changes (a different prompt for an existing qid → `StaleCacheError`; use a new run name) |
| Pre-boost per-channel scores | `retrieve` | `runs/<run>/<ds>/cache/<system>__<retriever>/<qid>.npz` + `.done.json` | npz + JSON | ON/OFF replay | when any hashed input changes (§4.1; `StaleCacheError`, exit 2) |
| ON/OFF rankings | `retrieve --temporal off\|on\|both`, `published` | `runs/<run>/<ds>/rankings/<system>__<retriever>__<state>.jsonl`, `<sys>__native__native.jsonl` | JSONL (full ranking, channels, search log, mask info) | `score`, `read --cond retrieved`, `check table3-arm-matching` | with the cache |
| Retrieval scores | `score` / `retrieve --score` | `runs/<run>/<ds>/scores/<same name>.jsonl` | JSONL (`status` ok / excluded / MISSING) | `tables`, `stats` | whenever rankings or questions change (cheap, CPU) |
| Packed evidence + reader prompts | `read` | `runs/<run>/<ds>/qa/<reader>/<tag>.prompts_meta.jsonl` | JSONL (prompt hash, tokens, fits, evidence meta) | – | with the rankings |
| Reader predictions | `read` (local) or `offload import` + `read --export` | generation cache `runs/gencache/<model>.jsonl`; `qa/<reader>/<tag>.answers.jsonl` | JSONL | `judge`, `qa-score` | never if the key matches (below) |
| Judge scores | `judge` (normally `--export` → `offload run` → `offload import` → `judge --export`) | `qa/<reader>/<tag>.judge.jsonl` | JSONL (score, retried, parse_failed, correct) | `qa-score` | never if the key matches |
| QA scores | `qa-score` (also automatic after `read` on Chat and after `judge`) | `qa/<reader>/<tag>.scored.jsonl` | JSONL | `tables`, `stats` | cheap |
| Tables and statistics | `tables`, `stats` | `runs/<run>/tables/{tables.md,table1.csv,table2.csv,table3.csv,stats.json}` | Markdown, CSV, JSON | paper | any time |
| Export batches | `read/judge --export`, `teacher export` | `exchange/<batch>/{jobs.jsonl,EXPORT.json,results.jsonl,IMPORTED.json}` | JSONL/JSON | `offload run/import`, `teacher import` | – |
| Resolved configuration | every stage command | `runs/<run>/<ds>/resolved_config.<stage>.json` | JSON (manifest + profile + software versions + inputs + overrides) | provenance | – |

**Generation cache and reuse rules** (`exchange.gen_key`):
- `key = sha256{prompt_sha256, model id, model revision, adapter sha256 or null, decoding (temperature, top_p, max_tokens, stop, seed, repetition_penalty)}`.
- A reader prediction is reused **only** when the serialized prompt, model revision and decoding are identical. Two rankings that pack to the same prompt share one call (observed for an ON/OFF pair).
- A judge result is reused only if the full judge prompt (question, extracted answer, reference, rubric and protocol text), judge revision and decoding including the seed are identical. With `seed_rule=input_hash` the seed is a function of the prompt, so identical inputs give identical keys.
- Imports (`offload import`) refuse:
  - a changed `jobs.jsonl`;
  - a prompt hash mismatch;
  - a wrong model or revision;
  - duplicate or missing results.

```mermaid
flowchart LR
  BND[bundles + checksums] --> SNAP[snapshot_sha256]
  SNAP --> ADMETA[adapter metadata]
  TEA[teacher files] --> TSHA[teacher_sha256] --> ADMETA
  REC[lora recipe + budget + overlap] --> RSHA[recipe_sha256] --> ADMETA
  ADMETA -->|verify_adapter| POL[policies inputs_sha256]
  CON[concepts prompt_sha256] --> POL
  POL --> CH[channel texts]
  Q2D[q2d prompt_sha256] --> CH
  CH --> CID[cache identity hash]
  SNAP --> CID
  SCI[science hash: retrieval/temporal/encoder/chat_history] --> CID
  MASK[question mask] --> CID
  CID -->|is_done or StaleCacheError exit 2| RANK[rankings off/on]
  RANK --> PROMPT[packed prompt]
  PROMPT --> GK[gen_key: prompt+model rev+adapter+decoding]
  GK --> ANS[answers] --> JK[gen_key of judge prompt] --> JUD[judgments]
```

## v0.4.0 additions (CLI coverage + fixes)
| File | Purpose |
|---|---|
| `src/leap/teacher_gen.py` | `leap teacher generate`: Modal-free port of the frozen 4-phase CAP teacher (`TeacherEngine`: two-phase capped generation through the exact-match generation cache; local vLLM or export rounds; `run_batch`: P1–P4; `generate`: driver, resume, optional verified import) |
| `src/leap/vendored/teacher_prompts.py`, `src/leap/vendored/cap_teacher_prompts.py` | frozen teacher prompt modules, bodies byte-identical (`leap check vendored`) |
| `src/leap/common.py` | `shard_part`, `part_path`, `read_merged`, `merge_write_jsonl`, `append_part`: per-shard part files and the deterministic merge by qid used by every reader |
| `src/leap/pipeline.py` | `retriever_spec` / `state_factor` (Hybrid weights and temporal factors from the manifest), `check_run_meta` (one run = one split + one science hash), `default_split` |
| `src/leap/indexing.py` | `rebuild_index` (`leap index build`), `embed_passages` records max_length + truncation and refuses a different setting without `--force` |
| `src/leap/runs.py` | `plan`: every Table 1/2/3 condition with commands, dependencies and status |
| `scripts/gen_matrix_guide.py` | generates `PARAMETER_MATRIX.md` and `COMMAND_GUIDE.md` (checked by `scripts/gen_reference.py --check`) |

Cache identity (v0.4.0): the score cache key now also contains the hash of the passage-embedding file and of the BM25 index, and for `nv_embed` the `published_systems.nv_embed` settings; published rankings key on the embedding file and the question cutoff. A changed index, embedding, split or science configuration is therefore refused or recomputed, never silently reused.
