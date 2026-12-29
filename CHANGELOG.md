# CHANGELOG — LEAP (formerly TRACE-CAP)

## v0.5.0 — rename TRACE-CAP → LEAP + UIT setup guide (label: LEAP Portable Package v0.5.0 (rename + UIT setup guide))
The project is renamed **LEAP = Learning Entity-Aware Policies** (paper: "LEAP: Learning Entity-Aware Policies for
Patient-Specific Retrieval from Clinical Records", target ACL 2027). Source of truth: the final v0.4.0 release
`trace_cap_public_v0.4.0.tar.gz` (SHA256 `29a99f8b3729510a3c662bdfc59dc19db58e570607b99961f094a1f976eff2ea`, Parts A+B+C).

**This is a rename-only release. No scientific value, GPU fix, memory profile or validated implementation changed.**

| Hash | v0.4.0 (before) | v0.5.0 (after) |
|---|---|---|
| science hash (`leap config validate` → `science_sha256`) | `bbc732a035fdd62229f38c4aefc55ed5d8a2950abd6542a516722136a102a0a4` | identical |
| LoRA recipe hash (`recipe_sha256` in adapter metadata) | `9b13dc002f594cbc1c60780b87be132cc50b1511c9df1d75ecf72237a04cc1c1` | identical |
| retrieval score-cache science keys (bm25/medcpt/hybrid/nv_embed), published-system config hashes | recorded | identical |
| rendered prompts: concept, policy, policy target, Query2doc v0–v3, reader (3 datasets × none/evidence), judge, judge protocol file, Query2doc demonstrations file | recorded | identical |
| teacher prompt templates (`PROMPT_TEMPLATE_SHA256`: MAP, REDUCE, MENTION, MERGE, POLICY) and vendored bodies; `cap_teacher_prompts.py` body byte-identical to the frozen original | recorded | identical |
| manifest file SHA256 (comments + free-text `label` only) | `3a92fcb1…` | `c3b8248e…` (label/comments; excluded from the science hash) |

### Renamed
- Project, docs, reports: TRACE-CAP → LEAP. Historical references to frozen predecessor artifacts ("TRACE-CAP Pilot",
  "frozen TRACE-CAP stage-1/stage-2", vendored provenance) keep their names.
- CLI: `leap` (new entry point); **`trace-cap` stays installed as an alias** of the same `leap.cli:main`
  (`--version` and error prefixes follow the invoked name).
- Python package: `src/tracecap` → `src/leap`. **`src/tracecap` is an import shim**: `import tracecap`,
  `tracecap.<module>` and `python -m tracecap.cli` resolve to the SAME module objects as `leap.<module>` (identical
  classes, no duplicate modules).
- Distribution: `tracecap-uit` 0.4.0 → `leap-uit` 0.5.0. `uv.lock` re-locked: all 263 dependency packages identical
  (name, version, source, artifact hashes, dependency lists); the root entry, resolution markers and conflicts are
  equal after normalising the package name in uv's extra markers.
- Environment variables: `LEAP_PROJECT_ROOT`, `LEAP_DATA_ROOT`, `LEAP_PROFILE`, `LEAP_MANIFEST`, `LEAP_MANIFESTS`,
  `LEAP_ENV`, `LEAP_NUM_SHARDS`, `LEAP_VENV`. The `TRACECAP_*` names remain accepted as fallbacks; **`LEAP_*` wins**,
  and a warning is printed when both are set and differ (`src/leap/envcompat.py`, `slurm/env_compat.sh`). The process
  environment is never rewritten (a child started with an updated variable is never overridden by a stale mirror).
- System name: `--system leap` (retrieve, read) and `--tag leap__…` (judge, qa-score, score `--only`) are accepted as
  aliases of the legacy key `trace_cap`; files keep the `trace_cap__*` names, so existing rankings/caches resolve with
  no `StaleCacheError` and no recomputation. Table labels: "LEAP + <retriever>", Table 2 row "LEAP".
- Slurm job names `leap-gpu` / `leap-cpu` / `leap-array`; machine profiles: comments only (values byte-equal after
  parsing; the `${TRACECAP_DATA_ROOT}` placeholders are kept and filled from `LEAP_DATA_ROOT`).

### Legacy identifiers retained for artifact compatibility
| Identifier | Where it is stored / hashed |
|---|---|
| `manifest_version: tracecap-research-1` | research manifest; part of the science hash; validated by `config.validate` |
| `tracecap_adapter.json` | adapter metadata file name (every patient/shared adapter; `lora verify`) |
| `tracecap-score-cache-1` | header `format` of every retrieval score cache (`cache/<system>__<retriever>/<qid>.npz`) |
| system key `trace_cap` | ranking/score/QA/cache file names (`trace_cap__hybrid__off.jsonl`, `cache/trace_cap__hybrid/`), the score-cache identity hash (`meta.system`), the manifest `evaluation.families` (science hash), `policy.arms` mapping |
| teacher-output label `TRACE-CAP Portable UIT Package` (`leap.LEGACY_LABEL`) | written by `teacher generate` into summary.json / entities.jsonl / policies.jsonl, whose file hashes form `teacher_sha256` (adapter verification) |
| `resolved_config.*.json` keys `tracecap_version`, software key `tracecap` | kept next to the new `leap_version` / `leap` keys |
| `TRACECAP_*` environment variables, `trace-cap` command, `tracecap` import name | accepted as fallbacks / aliases |
| archive names `forge_core` … `ds_core`, their storage location and SHA256 | private archives (not regenerated) |

Free-text fields that are NOT hashed changed to LEAP: manifest `label` (excluded from the science hash), `LABEL` in done
markers, EXPORT.json, doctor reports and resolved configs (informational; no verifier reads them — checked in
`common.is_done`, `exchange.verify_and_load_results`, `adapters.verify_adapter`, `teacher.import_outputs`).

### Compatibility evidence (synthetic data; real v0.4.0-made artifacts)
- A synthetic data root built with the **pristine v0.4.0 CLI** (adapters with `tracecap_adapter.json`, teacher outputs,
  concepts, policies, Query2doc, score caches for original/query2doc/trace_cap/base_policy, rankings, scores, reader
  answers, an offload export bundle) verifies under v0.5.0: `lora verify` ok (wrong-patient adapter still rejected),
  every `retrieve` reuses 12/12 caches with 0 recomputed (also via `trace-cap` + `TRACECAP_*` only), teacher import ok,
  offload verify ok.
- A/B re-run on identical copies (v0.4.0 CLI vs v0.5.0 CLI): the same 15 files are rewritten by a re-run in both
  versions (fresh write stamps), and all 296 files are identical after removing volatile fields (stamps, timestamps,
  label/version provenance).

### Operational fix found by the v0.5.0 GPU walkthrough (no effect on outputs)
- vLLM 0.33 places its ZMQ IPC sockets in `VLLM_RPC_BASE_PATH` (default `TMPDIR` = the profile's `<data_root>/tmp`).
  On a network file system (Modal volume; very likely UIT `/data`) this fails at engine start with
  `ZMQError: Operation not supported`. `config.apply_environment` and `slurm/common.sh` now default
  `VLLM_RPC_BASE_PATH=/tmp` (node-local) unless the user sets it.
- `LEAP_HF_HOME` (path-only, not in any hash): overrides the profile's `paths.hf_home`, e.g. to keep model weights on a
  second storage area (DATA2) with one environment variable instead of a code or profile edit.
- `slurm/submit.sh` prints the job id (`sbatch --parsable`) so `--dependency=afterok:$JID` chains are copy-paste.
- Test isolation (found by the v0.5.0 fresh-clone run): with `LEAP_DATA_ROOT` set in the calling shell (the normal UIT
  setup), `LEAP_*` correctly won over the tests' temporary `TRACECAP_*` roots and test output went to the real data root.
  `tests/conftest.py` now drops inherited `LEAP_*` / `TRACECAP_*` variables for the test session.

### Added
- `LEAP_SETUP_AND_EXPERIMENT_GUIDE.md` (Vietnamese): UIT setup and every experiment phase by phase, with a first
  complete single-patient example; every command is parsed by the doc linter.
- Doc linter: parses `leap …` and `trace-cap …` commands (also through `slurm/submit.sh`, `run_local.sh` and the
  sbatch templates), and checks the guide: every command block labelled [Windows local] / [UIT login node] /
  [UIT Slurm job] / [External GPU machine], UIT Slurm limits (≤ 8 CPUs, ≤ 16G, ≤ 72 h, `shard:1-4`), no internal codes,
  TESTED / DRY-RUN / EXTERNAL-HARDWARE marks.
- `tests/test_v050_leap_rename.py` (18 tests): alias entry points, shim identity, `python -m tracecap.cli`, env
  fallback/precedence/warning (Python and shell), `LEAP_HF_HOME`, system/tag aliases, alias reuses `trace_cap` files
  without recomputation, legacy adapter / teacher / score-cache / offload artifacts verify, legacy identifiers and
  hashes pinned.

## v0.4.0 — CLI coverage + fixes (label: TRACE-CAP Portable Package v0.4.0 (CLI coverage + fixes))
Every planned paper experiment (Table 1: 78 conditions, Table 2: 48, Table 3: 5 Forge rows) is executable with the CLI
and the manifest only (`trace-cap plan --full`, `COMMAND_GUIDE.md`).

**Scientific settings unchanged.** `configs/research_manifest.yaml`: only comments edited (query encoder cap scope); the
science hash is identical to v0.3.0 (`bbc732a0…`, `tests/test_v040_cli_isolation.py::test_manifest_science_hash_unchanged_from_v030`).
No key was added or removed: `published_systems.hybrid_rag.qwen3_max_length` is documented as an OPTIONAL key (absent;
default 8192 = model maximum; the validator allows only 8192), so the science hash did not need to change. All changes
below are non-scientific (they keep every protocol value; they change isolation, validation, documentation or add
orchestration). Ranking results on the current data are unchanged (no dataset sets a per-question cutoff; all
normalisations are already non-negative).

### Part C — GPU compatibility + resource profiles (same v0.4.0 release)
The v0.4.0 archive built before Part C (SHA256 `223eb9c37e86d7f8c30159928b1ef768717dd36097df1eb39cc7947cc9b8ceac`) is
superseded by this archive and moved to `shared/trace_cap_public/superseded/trace_cap_public_v0.4.0_preC.tar.gz`. There
is exactly one v0.4.0 release. The science hash is unchanged (`bbc732a0…`); every change below is hardware, environment
or orchestration only.

1. **Blackwell (sm_120) environments.** `embed442` moves from torch 2.2.0/cu121 to 2.8.0+cu128 (transformers 4.42.4
   kept). `train` installs torch 2.8.0+cu128 from the PyTorch cu128 index (`[tool.uv.index]` / `[tool.uv.sources]`).
   `infer` keeps vLLM 0.33.0 with torch 2.14.0+cu130, because no cu128 build of torch 2.14.0 exists and cu126 lacks
   sm_120 (CUDA 13 needs driver >= 580). All three lockfile environments contain sm_120 kernels. The embed change was
   equivalence-checked: per-question retrieval metrics are identical in 27/27 ranking files (`GPU_COMPATIBILITY.md` §3;
   record `src/tracecap/resources/equivalence_embed442_v040.json`).
2. **`trace-cap doctor --gpu-test --env embed|train|infer`.** Reports arch match, CUDA/driver/torch/vLLM versions,
   matmul + SDPA kernels and a tiny forward/backward pass. It also checks real-model fingerprints on shipped synthetic
   text against `src/tracecap/resources/gpu_reference_v040.json` (projected cosine >= 0.999, identical top-1) and free
   memory against the profile.
3. **Resource profiles in GiB** (`memory.py`): `configs/machine_uit_24gb.yaml` (22.0 of 23.90 GiB),
   `machine_uit_48gb.yaml` (45.0 of 47.80), `machine_large_gpu.yaml` (74.0 of 79.25; teacher max_model_len 43008 =
   measured KV capacity), `machine_2x80gb.yaml` (frozen teacher engine) and `machine_141gb.yaml` (H200 judge).
   `machine_uit.yaml` equals the 24 GB profile and `machine_local.yaml` uses the same keys. Supporting changes:
   - all `*_gb` profile keys were renamed to `*_gib`; the validator rejects `*_gb` keys, unknown keys, non-hardware
     sections and budgets without CUDA-context headroom;
   - pre-load check before every model load (exit code 3, names the profile to use); torch memory fraction and vLLM
     `gpu_memory_utilization` are derived from the same budget;
   - new hardware keys `vllm_max_num_seqs`, `tensor_parallel`, `vllm_flashinfer_autotune` and `teacher_*`;
   - `GpuMonitor` records torch peaks, NVML device memory and process-tree RSS.
4. **Bug found by measurement:** `expandable_segments`, inherited by vLLM engines, made vLLM 0.33.0 start-up use 2x the
   budget (46.9 vs 22.1 GiB). It now applies to torch workloads only (`memory.vllm_spawn_environment`).
5. **Execution fingerprints and locks (`execfp.py`).**
   - Every generative and embedding output records `exec` (GPU, compute capability, TP, max_num_seqs, max_model_len,
     dtype, batch size, library versions, profile).
   - Generative stages lock the output-affecting fields per run + stage (`EXEC_LOCK.json`); resume, generation-cache
     reuse or imported offload results under other settings are refused. `--accept-exec-change` records an exception.
   - Dense retrieval refuses document embeddings from another environment unless `--accept-cross-env FILE` supplies an
     equivalence record.
   - `offload run` writes the fingerprint and `offload import` keeps it.
6. **LoRA consistency.**
   - The recipe is fixed (4 x 2, no fallback); out of memory exits 3 with a same-recipe resume hint for the 48 GB profile.
   - Resume checks recipe, data, budget and base revision (`RESUME_META.json`) and logs every session's fingerprint.
   - **Bug found by measurement:** HF Trainer's mid-epoch resume dropped the final partial-accumulation update of the
     resumed epoch (491 examples: 185 instead of 186 updates). Checkpoints are now also saved at every epoch end; when a
     mid-epoch resume would be inexact, training resumes from the newest epoch-boundary checkpoint
     (`lora.resume_point`). Re-test: 186 updates, LR identical at every step, losses within run-to-run bf16 noise.
7. **Teacher on one 80 GB GPU.**
   - `trace-cap teacher context` (CPU) reports per-phase context requirements for every patient.
   - The engine's TP, max_model_len, max_num_seqs and utilisation come from the profile. A per-request pre-flight
     (prompt + think cap + separator + answer cap) routes oversize requests to `teacher_route_to` with exit 3; requests
     are never truncated.
   - Model, revision, bf16, prompts, decoding and phase logic are unchanged.
8. Docs: `GPU_COMPATIBILITY.md`, `GPU_FEASIBILITY.md` (measured matrix), `TRANSFER_LIST.md` §5 (artifact transfer),
   COMMAND_GUIDE §6 (profile per workload). The quota and disk helpers now report GiB (`disk_free_gib`).

### Fixes
1. **Published baselines use the information cutoff** (`published.rank_dr_ehr`, `rank_hybrid_rag`): `b.eligible(q.get("cutoff"))`
   instead of `b.eligible(None)`; the cutoff enters the input hash and is recorded.
2. **Output isolation.** `score`, `read`, `judge`, `qa-score` merged the selected subset over the whole file (a `--pids`
   or `--shard` run dropped other questions). Now every per-question file is merged by qid; with `--shard I/N|auto`
   each shard writes `<file>.shard<I>of<N>.jsonl` (rankings, Query2doc, concepts, policies, published rankings,
   scores, QA files) and every reader uses `common.read_merged` (newest write stamp wins; v0.3.0 files still read).
3. **Manifest-driven constants**: Hybrid weights (`retrieval.hybrid`) and temporal factors (`temporal.factor_on/off`) are
   read from the manifest (`pipeline.retriever_spec`, `state_factor`); Qwen3 query format, task and max_length come from
   the manifest (`encoders.qwen3_settings`); `retrieval.negative_scores: shift_by_min` is implemented
   (`scoring.nonneg_before_boost`, a no-op for minmax/shift_min, which are already non-negative). The validator guards
   the fixed values (incl. Hybrid RAG rrf_k / first_stage_k / query format) and 33 declarative keys that document
   hard-coded behaviour (`config.DECLARATIVE`).
4. `retrieval.query_encoder_max_tokens` documented as MedCPT-only (NV-Embed-v2 / DR.EHR use their published max_length);
   `RemoteCodeEncoder.tokenizer` / `Qwen3Embedder.tokenizer` added (query_field_budget no longer crashes with nv_embed).
5. **DR.EHR-large could not be loaded** (`AutoTokenizer` on a repository without tokenizer files; found by the v0.4.0
   GPU test): the encoder now uses the model's own tokenizer (`model.tokenizer`, from NV-Embed-v2).
6. CLI validation: `read --cond retrieved` requires `--system` and `--state` (and other conditions refuse them); the
   Shared-LoRA error names the real flags (`--folds`, `--shared-prefix`); `lora` / `teacher` default `--split` to `all`
   for Chat/DS (Forge: `dev` for lora); `teacher import` requires `--src`.
7. **One run = one split + one science configuration** (`RUN_META.json`, `pipeline.check_run_meta`): a different `--split`
   or `--set` in the same run is refused; `score` inherits the run's split. The score-cache key now includes the
   passage-embedding and BM25-index hashes (and `published_systems.nv_embed` for nv_embed); `index embed` records
   max_length and truncation and refuses another max_length without `--force`.
8. `data setup` for Chat defers the section-bundle check to `index chat-sections`.

### New commands
- `trace-cap teacher generate` (port of the frozen 4-phase teacher; vendored prompts byte-identical; local vLLM with
  `--tensor-parallel` or `--export` rounds; `offload run` honours `prompt_format: token_ids_no_special` and the engine
  settings of teacher batches; results carry `finish_reason`).
- `trace-cap index build --retriever bm25|medcpt [--force --label L]` (rebuild check from `chunks.jsonl`).
- `trace-cap data setup --dataset D --archive PATH [--strict]`.
- `trace-cap plan --full [--format commands] [--split S]`: 131 conditions with commands, dependencies and status.
- Machine-profile key `resources.embed_batch_size` (hardware only).

### Documents and tests
- New: `PARAMETER_MATRIX.md`, `COMMAND_GUIDE.md` (generated, drift-checked); updated `PROTOCOL_MAP.md`,
  `VERIFICATION_REPORT.md`, runbook §4.1 and §6b, `SOURCE_CODE_GUIDE.md`, README.
- Tests 45 → 77 (+ 4 teacher tests that need pydantic, run in the `infer` environment): shards, subset re-runs,
  run lock and cache axes, published cutoff, constants/validator, index build, data setup, plan, temporal contract
  (applied once on the pre-boost cache, OFF = original, both = separate, generated text and Chat history never parsed,
  non-negative before boost, reader never re-boosts), arms (base policy loads no adapter, patient LoRA loads the
  verified own adapter, wrong patient rejected), teacher generation (stub engine: local, resume, export rounds = local).
  The synthetic end-to-end now also runs the Shared LoRA arm: every cell of Tables 1–3 is filled.
- Version 0.4.0 (`uv.lock`: project version line only).

## v0.3.0 — public release preparation + private data migration
Scientific implementation unchanged:
- `configs/research_manifest.yaml` is byte-identical and the science hash is identical;
- every scientific module is AST-identical to v0.2.0;
- the vendored bodies are identical.

See `PUBLIC_RELEASE_AUDIT.md`.

### Moved out of the package (privacy)
- `src/tracecap/resources/data_manifest/` is removed. The patient lists (`patients_<ds>.csv`), `forge_split.json` and `prompt_selection_patients.json` contain internal EHRForge IDs and MIMIC subject_ids. They now live in the **private** `$DATA_ROOT/manifests/` (profile key `paths.manifests`, env `TRACECAP_MANIFESTS`) and ship in the private archives.
- `datasets.json` (counts + source-file hashes, no IDs) is kept as `src/tracecap/resources/expected_counts.json`.
- `optional/export_from_modal.sh` is removed from the public tree.
- Real patient/question IDs in the documents were replaced by shell variables / role placeholders.
- Internal paths were removed from docstrings, resource `source` fields and vendored headers. The vendored integrity check now hashes the module **body**.

### Code
1. **Private-manifest loader** (`importers.manifests_dir`, `private_manifest_path`): clear error (exit 2) naming the missing file. `trace-cap synthetic make` writes synthetic manifests with the same names and schemas.
2. **New `archives.py`** and `trace-cap data export-archives | verify-archive | install-archive`:
   - deterministic private archives laid out like DATA_ROOT;
   - a MANIFEST with per-file SHA256;
   - installation with verification, a `--pids` filter and overwrite protection.
3. **`trace-cap data check-ready`**: per-patient readiness (embedding/BM25/links alignment, questions, teacher) and dataset-level counts.
4. **`scripts/export_private_data.sh`**: rebuild the private archives in an authorized environment.
5. **Repository files:** `.gitignore`, `.gitattributes`; `pyproject.toml` readme → `README.md`, licence field marked "not yet chosen".
6. **New documents:** `DATASET_SETUP.md` (Vietnamese) and `PUBLIC_RELEASE_AUDIT.md`. `TRANSFER_LIST.md` rewritten around the private archives.
7. **Tests:** `tests/test_private_manifests.py`. The doc linter now covers `DATASET_SETUP.md` and `PUBLIC_RELEASE_AUDIT.md`.
8. Version 0.3.0 (`uv.lock` changed only in the project version line).

## v0.2.0 — documentation and runbook release
Archive `trace_cap_uit_v0.2.0.tar.gz`. v0.1.0 is kept unchanged.

### Documentation (new)
- **New documents:**
  - `README.md`: entry point (EN).
  - `EXPERIMENT_RUNBOOK.md`: Vietnamese step-by-step runbook.
  - `SOURCE_CODE_GUIDE.md`: architecture, file reference, key logic, configuration, artifacts.
  - `TRANSFER_LIST.md`: data and artifacts to move separately.
  - `VERIFICATION_REPORT.md`.
  - `CHANGELOG.md`.
- **Generated from the code** by `scripts/gen_reference.py` (`--check` mode for drift):
  - `docs/CLI_REFERENCE.md`: argparse parser.
  - `docs/CONFIG_REFERENCE.md`: manifest, profiles, validator `ALLOWED`/fixed rules, and a static scan of which module reads each key.
  - `docs/API_INDEX.md`: AST.
- `README_UIT.md` reduced to a quick start that points to the runbook, so there are no contradictory instructions.
- `tests/test_docs.py` (documentation linter):
  - every referenced package path exists;
  - every `trace-cap` command in the documents parses with the real parser;
  - every config key referenced in the documents exists;
  - the generated references are up to date.

### Code changes
1. **Patient selection** (`cli._select_pids`, shared by the question stages, `lora train`, `index`, `teacher`):
   - new flags `--pids-file FILE`, `--sample-patients N --seed S` and `--exclude-prompt-selection` (drops the 30 Forge prompt-selection patients);
   - **bug fix:** unknown patient IDs passed with `--pids` were silently ignored; they now raise an error (exit 2) naming the IDs.
2. **`trace-cap synthetic adapters`**: writes metadata-only stub adapters for SYNTHETIC bundles, so the `patient_lora` arm and tutorial A run on fixtures without a GPU. Refuses real bundles.
3. **`trace-cap decide`**: Forge dev study rule; thresholds in the manifest under `evaluation.decision`.
   - **GO:** both primary contrasts ≥ +2.0 pp OFF R@5 with Holm significance, Query2doc fallback ≤ 20 %, patient-LoRA policy fallback ≤ 10 %.
   - **STOP:** neither primary contrast positive.
   - **REVIEW:** otherwise.
   - **MISSING:** inputs absent.
   - The GO criteria are the agreed rule; the STOP/REVIEW split is a package definition.
4. **New open setting `tables.table3_include_shared_lora`** (`conditional` | `yes` | `no`); `no` drops the Shared LoRA row of Table 3. Added to `open_settings` and to the validator.
5. **Bug fix:** the sign-flip test used the bootstrap's `reps/seed` instead of `evaluation.randomization.reps/seed`. The values are identical (10,000 / 42), so earlier numbers are unaffected.
6. **`--export` takes precedence over `--synthetic`** in `read`/`judge`, so the export → `offload verify/import` path can be exercised on fixtures with the synthetic tokenizer. Found by the clean-archive test: `read --export` needs the reader tokenizer (transformers), so it must run in the `infer` environment; the runbook now says so.
7. **`scripts/tree_sha256.py`** (`--only FILENAME` for bundle chunk checksums): checksums of transferred files/trees, matching `TRANSFER_LIST.md`.
8. Version 0.2.0 in `pyproject.toml`, `tracecap.__version__` and `uv.lock` (only the project version line changed; all pins identical).

## v0.1.0
Initial portable package (`trace_cap_uit_v0.1.0.tar.gz`, SHA256 `52646755d42da57d78c6cc8b792b05a8d56b0569364abcc52e2a0677e2004fa9`). See `TEST_REPORT.md`.

Fixes made during v0.1.0 testing:
- LoRA resume completion rule (off-by-one at the last accumulation step);
- operator-aware date extraction;
- refusal classifier widened;
- teacher-overlap rule refined;
- `doctor` property bug.
