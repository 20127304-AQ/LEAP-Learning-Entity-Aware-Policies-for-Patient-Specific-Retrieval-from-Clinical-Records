# VERIFICATION_REPORT — LEAP v0.5.0 (rename + UIT setup guide)

## v0.5.0 (rename TRACE-CAP → LEAP + UIT setup guide)
Label: LEAP Portable Package v0.5.0 (rename + UIT setup guide). Source of truth: `trace_cap_public_v0.4.0.tar.gz`
(SHA256 `29a99f8b…`); its unpacked shared copy is byte-identical to the archive. Rename only — see `CHANGELOG.md`.

### A. Tests, doc linter, generated references
- pytest: **122 passed** (100 tests of v0.4.0 incl. the 5 that need pydantic + 18 in `tests/test_v050_leap_rename.py` + 4
  guide checks), also with `LEAP_DATA_ROOT` set in the calling shell (the test session drops inherited `LEAP_*`/`TRACECAP_*`
  so test output never lands in a real data root — bug found by the fresh-clone run and fixed).
- Doc linter (`tests/test_docs.py`): every `leap …` / `trace-cap …` command in the documents parses with the real parser,
  including 102 commands of `LEAP_SETUP_AND_EXPERIMENT_GUIDE.md` (block-local shell variables expanded); all 50 command
  blocks of the guide carry a location label; Slurm requests within UIT limits; no internal codes; status marks present.
- `scripts/gen_reference.py --check`: up to date. `COMMAND_GUIDE.md` has zero non-naming differences from v0.4.0.

### B. Hashes before / after (recorded by running the same script against the v0.4.0 and v0.5.0 trees)
| Item | v0.4.0 | v0.5.0 |
|---|---|---|
| science hash | `bbc732a035fdd62229f38c4aefc55ed5d8a2950abd6542a516722136a102a0a4` | identical |
| LoRA recipe hash | `9b13dc002f594cbc1c60780b87be132cc50b1511c9df1d75ecf72237a04cc1c1` | identical |
| retrieval cache science keys (4 retrievers), published config hashes (2) | recorded | identical |
| rendered prompts (concept, policy, policy target, Query2doc v0–v3, reader × 6, judge), judge protocol file, Query2doc demonstrations, prompt constants | recorded | identical |
| teacher templates MAP / REDUCE / MENTION / MERGE / POLICY (+ demo POLICY), vendored bodies; `cap_teacher_prompts.py` body == frozen original | recorded; True | identical; True |
| teacher-output label (`teacher generate`) | `TRACE-CAP Portable UIT Package` | identical (retained) |
| manifest file SHA256 | `3a92fcb1…` | `c3b8248e…` (comments + free-text label only) |

Teacher template hashes: MENTION `ede773b7…`, MERGE `d56eea12…`, POLICY `1d093247…`, MAP `50c769b7…`, REDUCE `5f4a6243…`.

### C. Artifacts made by v0.4.0 load and verify under v0.5.0 (synthetic data root built with the pristine v0.4.0 CLI)
- `lora verify` (adapters with `tracecap_adapter.json`): ok; another patient's adapter: rejected (exit 2).
- `retrieve` original / query2doc / leap / base_policy (Hybrid) and leap (BM25): 12/12 caches reused, 0 recomputed, no
  `StaleCacheError`; same with `trace-cap` + `TRACECAP_*` only.
- concepts / q2d / policies: nothing regenerated; `teacher import` of v0.4.0 teacher outputs: 3 imported; `offload verify`
  of the v0.4.0 exchange bundle: 1 result verified.
- A/B re-run on identical copies (v0.4.0 CLI vs v0.5.0 CLI): the same 15 files are rewritten in both (fresh write stamps);
  all 296 files equal after removing volatile fields → **EQUIVALENT**.
- `uv.lock`: 263 dependency packages identical (name, version, source, artifact hashes, dependencies).

### D. Real GPU walkthrough — one EHRForge dev patient, `leap` CLI, `machine_uit_24gb` (22.0 GiB enforced)
Modal, NVIDIA A100-SXM4-40GB, 620.70.10, 40960 MiB (the LoRA step ran in the first attempt on an A100-80GB substituted by Modal, budget enforced the same
way); environments from the v0.5.0 lockfile (`uv sync --frozen --extra infer|train`); private archives used in place;
weights via `LEAP_HF_HOME`. Patient: 12 chunks, 5 dev questions, 22 teacher policies (ID only in the private companion
file). Total 21.9 min, **33/33 commands rc 0**. Not run: teacher, reader-32B, judge.

| Command (`<PID>` = the patient) | env | rc | s | GPU device peak GiB | RSS tree peak GiB |
|---|---|---|---|---|---|
| `leap --version` | infer | 0 | 0.1 | 0.0 | 0.01 |
| `leap config validate` | infer | 0 | 0.2 | 0.0 | 0.01 |
| `leap data setup --dataset forge --archive /priv/v1/archives/forge_core.tar.gz --pids <PID>` | infer | 0 | 10.3 | 0.0 | 0.41 |
| `leap data setup --dataset forge --archive /priv/v1/archives/forge_teacher_dev124.tar.gz --pids <PID>` | infer | 0 | 1.9 | 0.0 | 0.43 |
| `leap data check-ready --dataset forge --pids <PID> --strict` | infer | 0 | 1.4 | 0.0 | 0.43 |
| `leap teacher status --dataset forge --pids <PID>` | infer | 0 | 0.5 | 0.0 | 0.08 |
| `leap models download --only policy_base,query_encoder,article_encoder,reader_7b` | infer | 0 | 0.7 | 0.0 | 0.04 |
| `leap lora train --dataset forge --split dev --pids <PID>` | train | 0 | 1.6 | 0.0 | 0.23 |
| `leap lora verify --dataset forge --split dev --pid <PID>` | train | 0 | 1.0 | 0.0 | 0.23 |
| `leap concepts --run example1 --dataset forge --split dev --pids <PID>` | infer | 0 | 147.4 | 22.54 | 20.71 |
| `leap policies --run example1 --dataset forge --split dev --pids <PID> --arm base_policy` | infer | 0 | 83.8 | 22.53 | 20.26 |
| `leap policies --run example1 --dataset forge --split dev --pids <PID> --arm patient_lora` | infer | 0 | 158.2 | 22.75 | 20.26 |
| `leap q2d --run example1 --dataset forge --split dev --pids <PID>` | infer | 0 | 89.6 | 22.52 | 20.27 |
| `leap retrieve --run example1 --dataset forge --split dev --pids <PID> --system original --retriever hybrid --t` | infer | 0 | 13.2 | 0.93 | 4.33 |
| `leap retrieve --run example1 --dataset forge --split dev --pids <PID> --system query2doc --retriever hybrid --` | infer | 0 | 11.7 | 0.93 | 4.34 |
| `leap retrieve --run example1 --dataset forge --split dev --pids <PID> --system leap --retriever hybrid --tempo` | infer | 0 | 12.5 | 0.93 | 4.34 |
| `leap retrieve --run example1 --dataset forge --split dev --pids <PID> --system base_policy --retriever hybrid ` | infer | 0 | 12.6 | 0.93 | 4.35 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond none` | infer | 0 | 113.4 | 22.01 | 20.25 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond gold` | infer | 0 | 76.5 | 22.57 | 20.25 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 80.3 | 22.86 | 20.25 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 75.8 | 22.32 | 20.24 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 83.3 | 22.34 | 20.25 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 78.1 | 22.09 | 20.25 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 74.2 | 22.37 | 20.25 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 75.7 | 22.09 | 20.25 |
| `leap qa-score --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --tag leap__hybrid__o` | infer | 0 | 1.0 | 0.0 | 0.2 |
| `leap score --run example1 --dataset forge` | infer | 0 | 0.9 | 0.0 | 0.23 |
| `leap tables --run example1` | infer | 0 | 0.4 | 0.0 | 0.07 |
| `leap plan --run example1 --datasets forge` | infer | 0 | 0.3 | 0.0 | 0.01 |
| `leap retrieve --run example1 --dataset forge --split dev --pids <PID> --system leap --retriever hybrid --tempo` | infer | 0 | 3.9 | 0.41 | 3.35 |
| `leap read --run example1 --dataset forge --split dev --pids <PID> --reader reader_7b --cond retrieved --system` | infer | 0 | 88.4 | 22.09 | 20.25 |
| `leap lora train --dataset forge --split dev --pids <PID>` | train | 0 | 1.4 | 0.0 | 0.23 |

- First attempt: LoRA (83.8 s, 13.22 GiB device, 8.57 GiB RSS) and `lora verify` passed; the first vLLM stage failed with
  `ZMQError: Operation not supported` (vLLM IPC sockets under TMPDIR on a network volume). Fixed in the package
  (`VLLM_RPC_BASE_PATH=/tmp` default); the second attempt above did not set it and passed (the adapter from attempt 1 was
  reused: `skipped_verified`).
- Adapter: 119,801,528 B; 85 examples, 33 updates, 3.0 epochs,
  torch peak 11.36 GiB allocated / 12.35 GiB reserved, val loss 2.241 → 1.580.
- Outputs: 5 rows in concepts / policies_base_policy / policies_patient_lora / q2d; 8 ranking files (4 systems × OFF/ON)
  with 5 `ok` each; 8 reader-7B answer files with 5 `ok` each; `qa-score` 5 × `MISSING_JUDGE` (expected without judge);
  `score` over the whole dev split: 5 `ok` + 1,415 `MISSING` per file; tables contain "LEAP + Hybrid".
- Resume: retrieve again → 5/5 reused, 0 scored; lora train again → `skipped_verified`; read `--system trace_cap` after
  `--system leap` → rc 0 (same files). EXEC_LOCK stages: concepts, policies_base_policy, policies_patient_lora, q2d,
  read_reader_7b.
- Host RAM: vLLM stages peak 20.2–20.7 GiB summed RSS for a few seconds (steady ≈ 10–11 GiB, v0.4.0 trace) — above the
  UIT 16 GB job limit if the cgroup counts it this way: check `sacct -o MaxRSS` on the first UIT vLLM job.

### E. Environment and model sizes (for the UIT disk budget)
- Environments from the lockfile: `infer` 10.32 GB, `train` 7.56 GB (measured, `du -sb`); `core` ≈ 0.39 GB; `embed442`
  not measured (≈ 6–7 GB estimated).
- Models (`models download` = whole repo at the pinned revision; Hugging Face API sizes): UIT-runnable ≈ 86.6 GB
  (DR.EHR-large 31.41 GB is the largest); external-only (reader-32B 65.54, judge 93.41, teacher 65.54) ≈ 224.5 GB.

### F. Public-ID scan and private archives
- Public-ID scan of the staged public tree + guide: **0 hits** in the text files against 1,865 patient IDs and 19,256
  question IDs collected from the 4 private archives.
- Private archives: SHA256 recomputed in place on the private cloud volume (4/4 equal to the `.sha256`
  files); forge_core and chat_core restored byte-exactly to the workspace private export folder (`sha256sum -c` 4 × OK).
  Not regenerated.

### G. Fresh clone (public tree, synthetic only, network blocked after install)
Modal CPU, `git clone` of the staged public tree, `scripts/setup_uit.sh core` (network allowed), then everything with the
network blocked (`LEAP_*` variables set as on UIT): **52 passed, 0 failed** = the 44 checks of v0.4.0 (MANIFEST.sha256,
validate.sh with 122 tests + synthetic end-to-end, gen_reference --check, models --dry-run, clear failure without private
manifests, the runbook synthetic tutorial, plan/tables/stats/decide, check-ready, export/verify/install archives,
`data setup`, `index build`, two concurrent shards, run lock, shell syntax) + `bash -n slurm/env_compat.sh` + 7 rename
checks (`trace-cap --version`, `python -m tracecap.cli`, shim identity, `TRACECAP_*`-only run reusing caches, science hash
`bbc732a0…`, `--system leap` reusing `trace_cap` caches with 0 rescored, `LEAP_*` wins with a warning). A first run found
the test-isolation bug (2 failures) that is fixed in this release.

### H. Untested / UIT-only
- Anything on sm_120 (RTX PRO 6000) — `leap doctor --gpu-test` in each environment is the first UIT step.
- UIT cgroup accounting of vLLM host RAM (summed RSS 20.7 GiB transient vs 16 GB limit); DATA2 quota/permission.
- Full-scale runs of every phase; teacher export → offload → import rounds on real data; reader-32B / judge at scale.

### I. Spend (v0.5.0)
Actual Modal billing (`modal billing report`, apps `leap-v050-*`): ≈ **$1.23** at report time — walkthrough incl. image
builds and the failed first attempt ≈ $1.19 (1 × A100-40GB, 22 min for the passing attempt), fresh clones $0.014, archive
verification $0.0002, probes < $0.03. Hard cap for the optional GPU validation: $5.


Status labels: **tested-real** (authorized development samples on Modal; 1 patient per dataset unless stated), **tested-synthetic** (synthetic fixtures only), **untested**, **external-hardware** (needs > 1 × 24 GB GPU: 32B reader, Prometheus judge, 32B teacher, shared-LoRA training budget). **Nothing was run on UIT.** Patient IDs are omitted (private).

## Contents
- [v0.4.0](#v040-cli-coverage--fixes)
- [v0.3.0 (public release + private data migration)](#v030-public-release--private-data-migration)
- [Previous release: v0.2.0 verification](#previous-release-v020-verification-ids-redacted)

## v0.4.0 (CLI coverage + fixes)

**Is every planned paper experiment reproducible by CLI + manifest only? Yes.** All 131 logical conditions (Table 1: 78, Table 2: 48, Table 3: 5 Forge rows) have an exact command list in `leap plan --full` / `COMMAND_GUIDE.md`; none needs a Python edit. Conditions marked external-hardware run through the same CLI with `--export` + `offload run` on a larger GPU machine.

### A. Tests (synthetic, CPU)
- `pytest`: **77 passed** in the core environment (+4 teacher-generation tests that need pydantic: passed in a core venv with pydantic; they run in the `infer` environment). New suites: `tests/test_v040_cli_isolation.py`, `tests/test_v040_temporal_arms.py`, `tests/test_v040_teacher.py`.
- Synthetic end-to-end (`leap synthetic smoke`): every cell of Tables 1–3 is filled (Shared LoRA included); replay = direct and inactive-mask ON = OFF hold for every cached question.
- Doc linter: every `leap` command in the documents (incl. all of `COMMAND_GUIDE.md`) parses; generated references (`docs/*_REFERENCE.md`, `docs/API_INDEX.md`, `PARAMETER_MATRIX.md`, `COMMAND_GUIDE.md`) are up to date.
- Science hash of `configs/research_manifest.yaml` identical to v0.3.0 (`bbc732a0…`).

### B. Real-data CPU smoke (Modal CPU, locked `train` environment, 1 patient per dataset: Forge dev, Chat, DS)
| Step | Result |
|---|---|
| `data setup` forge_core / forge_teacher_dev124 / ds_core | ok (verify → install → validate --strict → check-ready) |
| `data setup` chat_core | first run exposed that validate needs section bundles → fixed (deferred to `index chat-sections`) |
| `index chat-sections --no-embed` | 47 section units, 49 chunks, no chunk spans two sections |
| `retrieve --system original --retriever bm25 --temporal both --verify-direct --score` | Forge 5 q, Chat 8 q, DS 8 q scored in both states; replay = direct 10/10, 16/16, 16/16 |
| `index build --retriever bm25` vs archive (3 datasets) | identical (vocabulary, probe scores and index arrays) → archive kept |
| `index build --retriever medcpt` vs archive (3 datasets) | min cosine 0.9999998 ≥ 0.99999 → archive kept |
| `retrieve` medcpt / hybrid, both states | scored on all 3 datasets; replay = direct for every question |
| `score`, `tables`, `plan --full` | ok; plan lists 131 conditions (19 present for this smoke run) |

### C. Real models (Modal GPU, 1 patient per dataset; evidence in the agent workdir `evidence/`)
| Item | Result |
|---|---|
| B1 DR.EHR-large | config: NV-Embed architecture (`bidir_mistral` text model, max_position_embeddings 32768) → max_length 1024 is supported positionally (the card's 512 is the fine-tuning length). Truncated chunks at 512: Forge 8/67, Chat 1/49, DS 5/7; at 1024: 0. Cosine(512, 1024): ≥ 0.9999994 for untruncated chunks, min 0.93 / 0.95 / 0.97 (Chat / Forge / DS) on truncated ones. Top-1 unit equal in 21/21 questions; top-5 units identical in all questions. `published --system dr_ehr_large --score`: 5 + 8 + 8 questions scored. **Bug fixed:** the v0.3.0 encoder could not load DR.EHR-large (no tokenizer files in its repository) |
| B2 NV-Embed-v2 | `index embed` (max_length 1024, 0 truncated) + `retrieve --retriever nv_embed --temporal both --verify-direct --score` on 3 datasets: replay = direct 10/10, 16/16, 16/16 |
| B3 Hybrid RAG | Qwen3-Embedding-8B `index embed` (max_length 8192, 0 truncated) + `published --system hybrid_rag --score` on 3 datasets; `stage_scores` contain BM25, Qwen3, their first-stage ranks, RRF (k = 60) and ColBERT for every candidate (rerank depth all). PyLate `document_length` = 8192, `query_length` = 128: no 400-token chunk is truncated (max 520 ColBERT tokens) |
| B4 peak GPU memory (one command per process) | DR.EHR-large 15.9 GiB (batch 4), NV-Embed-v2 15.9 GiB (batch 4) / 15.3 GiB (batch 1), Qwen3-8B + ColBERT 15.5 GiB: all below a 24 GB shard. A process that loads a second model copy reaches 29.9 GiB, so run one model per command (as the CLI does) |
| B5 teacher generate | `leap teacher generate --tensor-parallel 2` on 1 Forge dev patient (2 × A100-80GB): finished in 288 s, 28 generation calls; re-run = 0 new calls (cache resume); `--export` produced the first-round batches for another patient. Compared with the archived frozen output: identical file set and record keys, 5 vs 7 entities, 7 vs 9 mentions, policy-keyword Jaccard 0.36, summary 225 vs 249 words (both non-strict); exact entity-name overlap is low (sampling at T = 0.6, different seeds/batching), so content is not byte-identical, as expected |
| Not run (by design) | 32B reader, Prometheus judge, Qwen2.5-3B Query2doc/concepts/policies, LoRA training |

### D. Condition status (all 131 conditions)
Counts over 131 conditions: external-hardware 24, tested-real 34, tested-synthetic 73

| Condition | Status | Evidence / reason |
|---|---|---|
| `T1/forge/dr_ehr_large/native/native` | tested-real | v0.4.0 B1 (DR.EHR-large) |
| `T1/forge/hybrid_rag/native/native` | tested-real | v0.4.0 B3 (Qwen3-8B + ColBERT) |
| `T1/forge/original/bm25/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/forge/original/bm25/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/forge/query2doc/bm25/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/query2doc/bm25/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/trace_cap/bm25/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/forge/trace_cap/bm25/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/forge/original/medcpt/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/forge/original/medcpt/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/forge/query2doc/medcpt/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/query2doc/medcpt/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/trace_cap/medcpt/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/forge/trace_cap/medcpt/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/forge/original/hybrid/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/forge/original/hybrid/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/forge/query2doc/hybrid/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/query2doc/hybrid/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/trace_cap/hybrid/off` | tested-real | v0.2.0 tutorial A (1 Forge dev patient, A10G); synthetic v0.4.0 |
| `T1/forge/trace_cap/hybrid/on` | tested-real | v0.2.0 tutorial A (1 Forge dev patient, A10G); synthetic v0.4.0 |
| `T1/forge/original/nv_embed/off` | tested-real | v0.4.0 B2 (NV-Embed-v2, A100) |
| `T1/forge/original/nv_embed/on` | tested-real | v0.4.0 B2 (NV-Embed-v2, A100) |
| `T1/forge/query2doc/nv_embed/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/query2doc/nv_embed/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/forge/trace_cap/nv_embed/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/forge/trace_cap/nv_embed/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T2/forge/reader_7b/none` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/original__hybrid__off` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/original__hybrid__on` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/query2doc__hybrid__off` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/query2doc__hybrid__on` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/trace_cap__hybrid__off` | tested-synthetic | 7B reader real in v0.2.0; Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/trace_cap__hybrid__on` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_7b/gold` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/forge/reader_32b/none` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/original__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/original__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/query2doc__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/query2doc__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/trace_cap__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/trace_cap__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/forge/reader_32b/gold` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T1/chat/dr_ehr_large/native/native` | tested-real | v0.4.0 B1 (DR.EHR-large) |
| `T1/chat/hybrid_rag/native/native` | tested-real | v0.4.0 B3 (Qwen3-8B + ColBERT) |
| `T1/chat/original/bm25/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/chat/original/bm25/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/chat/query2doc/bm25/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/query2doc/bm25/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/trace_cap/bm25/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/trace_cap/bm25/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/original/medcpt/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/chat/original/medcpt/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/chat/query2doc/medcpt/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/query2doc/medcpt/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/trace_cap/medcpt/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/trace_cap/medcpt/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/original/hybrid/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/chat/original/hybrid/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/chat/query2doc/hybrid/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/query2doc/hybrid/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/trace_cap/hybrid/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/trace_cap/hybrid/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/original/nv_embed/off` | tested-real | v0.4.0 B2 (NV-Embed-v2, A100) |
| `T1/chat/original/nv_embed/on` | tested-real | v0.4.0 B2 (NV-Embed-v2, A100) |
| `T1/chat/query2doc/nv_embed/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/query2doc/nv_embed/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/chat/trace_cap/nv_embed/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/chat/trace_cap/nv_embed/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T2/chat/reader_7b/none` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/original__hybrid__off` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/original__hybrid__on` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/query2doc__hybrid__off` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/query2doc__hybrid__on` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/trace_cap__hybrid__off` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/trace_cap__hybrid__on` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_7b/gold` | tested-synthetic | 7B reader fits a shard (v0.1.0: 18.6 GiB); MCQ scoring, no judge |
| `T2/chat/reader_32b/none` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/original__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/original__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/query2doc__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/query2doc__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/trace_cap__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/trace_cap__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T2/chat/reader_32b/gold` | external-hardware | 32B reader via export/offload (path tested-synthetic) |
| `T1/ds/dr_ehr_large/native/native` | tested-real | v0.4.0 B1 (DR.EHR-large) |
| `T1/ds/hybrid_rag/native/native` | tested-real | v0.4.0 B3 (Qwen3-8B + ColBERT) |
| `T1/ds/original/bm25/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/ds/original/bm25/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/ds/query2doc/bm25/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/query2doc/bm25/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/trace_cap/bm25/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/trace_cap/bm25/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/original/medcpt/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/ds/original/medcpt/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/ds/query2doc/medcpt/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/query2doc/medcpt/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/trace_cap/medcpt/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/trace_cap/medcpt/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/original/hybrid/off` | tested-real | v0.4.0 real CPU smoke |
| `T1/ds/original/hybrid/on` | tested-real | v0.4.0 real CPU smoke |
| `T1/ds/query2doc/hybrid/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/query2doc/hybrid/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/trace_cap/hybrid/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/trace_cap/hybrid/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/original/nv_embed/off` | tested-real | v0.4.0 B2 (NV-Embed-v2, A100) |
| `T1/ds/original/nv_embed/on` | tested-real | v0.4.0 B2 (NV-Embed-v2, A100) |
| `T1/ds/query2doc/nv_embed/off` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/query2doc/nv_embed/on` | tested-synthetic | needs Qwen2.5-3B generation (Query2doc); retrieval path = tested original path |
| `T1/ds/trace_cap/nv_embed/off` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T1/ds/trace_cap/nv_embed/on` | tested-synthetic | needs Qwen2.5-3B generation (concepts + patient-LoRA policies); retrieval path = tested original path |
| `T2/ds/reader_7b/none` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/original__hybrid__off` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/original__hybrid__on` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/query2doc__hybrid__off` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/query2doc__hybrid__on` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/trace_cap__hybrid__off` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/trace_cap__hybrid__on` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_7b/gold` | tested-synthetic | Correct % needs the Prometheus judge (external-hardware) |
| `T2/ds/reader_32b/none` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/original__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/original__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/query2doc__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/query2doc__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/trace_cap__hybrid__off` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/trace_cap__hybrid__on` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T2/ds/reader_32b/gold` | external-hardware | 32B reader via export/offload (path tested-synthetic); Prometheus judge external |
| `T3/forge/original` | tested-real | v0.4.0 real CPU smoke |
| `T3/forge/concept_only` | tested-synthetic | v0.1.0 arm matching on a real patient (0 mismatches); needs Qwen2.5-3B generation |
| `T3/forge/base_policy` | tested-synthetic | v0.1.0 arm matching on a real patient (0 mismatches); needs Qwen2.5-3B generation |
| `T3/forge/shared_lora` | tested-synthetic | 2-fold shared LoRA training is external-hardware (A10G, ~$38-54) |
| `T3/forge/trace_cap` | tested-real | v0.2.0 tutorial A (Forge Hybrid OFF) |


### E. Untested
- `offload run` with a real 32B reader / judge / teacher batch (the export → import contract is tested synthetically; the teacher export batch was produced on real data).
- Teacher generation on Chat/DS real patients (rendering checked: timelines carry ISO `visit_datetime`; month-day-year dates inside note text are passed through untouched).
- Anything on UIT / Slurm (`sbatch --test-only` unavailable).

### F. Spend (v0.4.0)
GPU (Orchestra cost gate, Modal A100 rates): B1 $0.045, B2 $0.047, B3 $0.051, B4 $0.068, B5 $0.435; untracked short runs (failed first B1 attempt, B4b, inspection) ≈ $0.15; CPU (prep, fresh-clone) ≈ $0.1. Total ≈ $0.9 (cap $15).

### G. Fresh-clone test
Modal CPU (Debian, Python 3.12, git, uv): copy the public tree, `git init` + commit, `git clone`, `scripts/setup_uit.sh core` (`uv sync --frozen`, the only networked step), then with outbound network blocked and `env -i`: `MANIFEST.sha256`, `scripts/validate.sh` (shell syntax, config, CLI help, imports, pytest incl. the doc linter; the 4 pydantic-dependent teacher tests are skipped in `core`), `gen_reference.py --check`, `models download --dry-run`, missing-private-manifest error (exit 2), tutorial A verbatim from the runbook, `plan` for every table, `tables`, `stats`, `decide`, `data check-ready`, synthetic `export-archives` → `verify-archive` → `install-archive`, `scripts/export_private_data.sh`, and the v0.4.0 additions (`plan --full` = 131 conditions, `--format commands`, `data setup` into a new DATA_ROOT, `index build` bm25/medcpt, two concurrent `--shard` processes, run lock refusing another split, `teacher generate --help`), `bash -n` on every script. **Result: `SUMMARY: 44 passed, 0 failed`** (release candidate; the final archive differs only in this paragraph and `MANIFEST.sha256`, and was re-tested with the same result).

---

### H. Part C — GPU compatibility + resource profiles (real Modal tests vs estimates vs UIT-only)
Evidence: agent workdir `evidence/` (c1_*, c2_*, c3_*, c4_*, c5_*, c6_*). The measured matrix is in
`GPU_FEASIBILITY.md`. Tests used 1 authorized patient per dataset unless stated otherwise. Profiles were enforced on
larger GPUs: torch memory fraction and vLLM `gpu_memory_utilization` = budget / device GiB.

**H1. Real Modal tests (measured)**

| Item | Hardware | Result |
|---|---|---|
| C1c arch lists (lockfile `uv sync --frozen`, CPU) | — | train 2.8.0+cu128, embed442 2.8.0+cu128 and infer 2.14.0+cu130 all contain sm_120; old embed442 2.2.0+cu121 does not |
| C1d OLD vs NEW embed env (NV-Embed-v2: original, query2doc, concept_only, base_policy; DR.EHR native; all chunks) | A10G sm_86 | min doc cos 0.999996; min query cos 0.9999998; max abs score diff 2.0e-4; top-1 equal 100 %; min Kendall tau 0.9966; retrieval metrics identical in 27/27 CLI ranking files (OFF/ON); new-env peak 17.01 GiB vs 15.94 |
| C1f doctor --gpu-test references (3 envs) + cross-env check (NEW reference, OLD env) | A10G | all pass; NV-Embed / DR.EHR projected cos >= 0.9999996, top-1 equal |
| C1e Blackwell-family smoke: doctor --gpu-test, 3 envs, machine_uit_24gb | B200 sm_100 | all pass; kernels OK; fingerprints >= 0.99980 (Qwen3), >= 0.9999991 (others) |
| C2 vLLM under 24 GB budget (22 GiB): concepts and base_policy policies (Qwen2.5-3B), reader-7B x 9 conditions | A100-80 | NVML device 22.1-23.1 GiB <= 23.9 GiB slice; all rc 0 |
| C2 bug: expandable_segments inherited by vLLM | A100-80 | transient 46.9 GiB vs 22.1 GiB without it; fixed (never passed to vLLM); plain vLLM variants 21.9-22.5 GiB |
| C2 host RSS (reader-7B timeline) | A100-40 | 10.3-11.1 GiB steady; 20.7 GiB for ~5 s at engine warm-up (summed RSS, incl. 2 short-lived worker processes) |
| C3 LoRA under 24 GB (recipe 4 x 2 unchanged) | A100-80 | 11-example patient 12.4 GiB; 491-example patient 14.5-14.8 GiB device; no OOM |
| C3 interrupt (step 75, 24 GB) -> resume (48 GB), first version | A100-80 | optimizer, LR schedule, RNG and in-epoch data order restored; 185 vs 186 updates (HF drops the resumed epoch's final partial accumulation) -> fixed |
| C3 re-test after fix | A100-80 | resumed from epoch-boundary checkpoint-62; 186 updates; LR identical at every step; max abs loss diff 0.017-0.018 vs two references, which themselves differ by 0.022 (bf16 nondeterminism); adapter cos 0.9991 vs 0.9990 between the references |
| C3 shared LoRA smoke, 48 GB | A100-80 | fold 0, 10 steps: 19.7 GiB device |
| C4 teacher context (CPU, exact tokenizer, every patient / phase) | — | Forge 829, Chat 967, DS 70 patients; exact max 20,716 tokens (mention); archived policy max 6,159, merge 12,893 |
| C4 KV capacity, DeepSeek-R1-Distill-Qwen-32B bf16 TP1 at 74 GiB | A100-80 | 43,856 tokens (weights 61.07 GiB, KV 10.71 GiB) -> machine_large_gpu teacher_max_model_len 43008 |
| C4 teacher generate, near-maximal-prompt dev patient (31 mention windows), TP1 | A100-80 | NOT completed: stopped after ~115 min to stay within the $20 cap; no outputs kept |
| C4b teacher generate, B5 dev patient (2 visits), TP1, machine_large_gpu | A100-80 | rc 0, 541 s, 74.06 GiB device; same files/keys as the archive and the B5 2 x A100 (TP2) output; 7 entities / 7 policies (archive 7 / 7; B5 5 / 5); policy keyword Jaccard vs archive 0.26 (B5 vs archive 0.36); all policies valid. Not byte-identical (T 0.6 sampling) |
| C5 reader-32B bf16 TP1 (longest evidence: DS retrieved, 2,574 prompt tokens; Forge gold) | A100-80 | rc 0; 74.2-74.5 GiB device |
| C5 judge Prometheus-2-8x7B bf16, 4 prompts | H200 | rc 0; 130.5 GiB device (machine_141gb); under machine_large_gpu: exit 3 before loading, names machine_2x80gb |
| C6 reader-7B greedy agreement, max_num_seqs 256 vs 8 | A100-80 | 47/47 identical (7 conditions, 3 datasets) |
| C6 refusal on GPU: another profile resuming a locked run; pre-v0.4.0 cache records | A100-80 | refused (exit 2), with the differing fields named |

**H2. Estimates (not measured)**
- Minimum requirements in `memory.WORKLOAD_GIB` (weights + KV for one max-length request).
- Teacher dependent-phase bounds (reduce, merge): template + configured upstream caps (`GPU_FEASIBILITY.md`).
- Shared LoRA under the 22 GiB budget: 19.7 GiB measured under the 48 GB profile; not run under 22 GiB.
- Teacher runtime at TP1 for large patients: more than 95 min for a 31-mention-window patient (the incomplete run above).

**H3. Must still run on UIT (sm_120 RTX PRO 6000; untested on Modal)**
- `leap doctor --gpu-test --env embed|train|infer` in each environment (arch match, kernels, fingerprints).
- vLLM 0.33.0 / CUDA 13.0 on the UIT driver (needs >= 580): every infer-environment command.
- Memory per shard under real shard sharing: device usage next to other tenants, and the host RAM peak under the 16 GB
  cgroup (`sacct -o MaxRSS`). Modal cannot measure PSS or RssAnon.
- Embedding equivalence on sm_120: documents and queries are computed in the same UIT environment, so no cross-env
  record is needed; any mixing is refused.
- 32B teacher / reader and judge: only on the unshared 96 GB card, or externally via export/offload
  (`TRANSFER_LIST.md` §5).

## v0.3.0 (public release + private data migration)

### A. Fresh-clone test of the public tree (synthetic only, network blocked after install)
The test runs on Modal (Debian, Python 3.12, git, uv). Steps:
1. copy the public tree, `git init`, commit;
2. `git ls-files -s`: executable bit set on every `slurm/*` and `scripts/*.sh`, plus `gen_reference.py` and `tree_sha256.py`. All 149 files are tracked; `.gitignore` excludes nothing that is part of the tree, and the synthetic fixtures are tracked;
3. `git clone` into another directory and run everything there under `env -i`;
4. `scripts/setup_uit.sh core` (`uv sync --frozen` from the lockfile; network allowed only for this step);
5. with network blocked:
   - `MANIFEST.sha256`;
   - `validate.sh`: shell syntax, config, CLI help, imports, **pytest 45/45** including the doc linter (135 documented commands parse), synthetic end-to-end, named checks;
   - `gen_reference.py --check`;
   - `models download --dry-run`;
   - a real command without private manifests → exit 2 with a clear message;
   - tutorial A executed verbatim from `EXPERIMENT_RUNBOOK.md`;
   - `plan --tables table1|table2|table3` (dry run of every table), `tables`, `stats`, `decide`;
   - `data check-ready`;
   - synthetic `data export-archives` → `verify-archive` → `install-archive --pids` into a new DATA_ROOT;
   - `scripts/export_private_data.sh`;
   - `bash -n` on every script.

**Result on the final tree: `SUMMARY: 36 passed, 0 failed`.**

### B. Private archives (real data; authorized Modal environment)
- `forge_core`, `forge_teacher_dev124`, `chat_core` and `ds_core` were built by the package's `export_archives` from the read-only sources. Each was verified (archive SHA256 + every member's SHA256). Sizes and checksums are in `TRANSFER_LIST.md`.
- During the build the importers reproduced every expected count exactly:
  - Forge 10,742 questions (dev 1,420 / test 9,322), 20 with more than 5 gold visits, 0 question-hash mismatches;
  - Chat 8,036 questions, gold 5,678 / 2,136 / 214 / 8;
  - DS 478 questions, 332 retrieval-eligible / 47 patients.
- `data validate` matched every per-patient `chunks.jsonl` checksum: 829/829, 967/967, 70/70.

### C. Migration validation (real data; clean git clone of the public tree; 2 Forge dev patients installed from `forge_core` into a temporary DATA_ROOT)
| Check | Result |
|---|---|
| real command without private manifests | exit 2 with a clear "private manifest … not found" message |
| synthetic end-to-end without private manifests | passed |
| `data verify-archive` | ok |
| `data install-archive --pids` (2 patients) | 29 files written and verified |
| `data validate --pids` | 0 checksum mismatches |
| `data import --dataset forge` | 10,742 questions, no hash mismatch |
| `retrieve` original × bm25 / medcpt / hybrid, `--temporal both`, both boundary-rule sets | replay = direct 14/14 per run (6 runs) |
| Hybrid **OFF** vs stored pilot rankings and metrics (7 questions) | **7/7 identical** chunk IDs, full visit ranking and R@5/C@5/MRR; max score difference 4.8e-9 (stored rounding) |
| BM25 / MedCPT / Hybrid OFF vs stored preflight full rankings (1 question, 39 chunks) | identical; max score difference 5e-11 |
| Hybrid **ON** vs stored pilot rankings | metrics 7/7 identical; rankings 6/7 (legacy rules) and 5/7 (explicit_v1). **Each differing question has a different time-mask size** (package vs pilot parser: 13 vs 2 chunks; 1 vs 12). This is the intended parser fix (dataset date format, operator-aware extraction), not a retrieval discrepancy |

### D. Scientific implementation unchanged
- research manifest file identical;
- science hash identical;
- `uv.lock` pins identical;
- 30/34 modules AST-identical (the 4 that changed are infrastructure only);
- vendored bodies identical.

See `PUBLIC_RELEASE_AUDIT.md` §1.

### E. Untested
- Embedding generation of any kind on real data (no NV-Embed-v2 / DR.EHR / Qwen3 / section-bounded MedCPT run in this task).
- Installing the full archives anywhere other than Modal.
- UIT transfer, quotas and Slurm.
- Everything listed as untested for v0.2.0 below.

### F. UIT-only
- Transfer (`rsync`/`scp`), DUA approval of UIT for MIMIC-derived data, installation into `$HOME/data/leap`, shard memory and Slurm behaviour.

---

## Previous release: v0.2.0 verification (IDs redacted)

This report covers the documentation and runbook release. It lists what was executed and what happened. Nothing listed as untested or UIT-specific has passed; those items simply have not been run. **Nothing was run on UIT.**

Status labels used below:
- **locally verified (real dev samples):** run on authorized development samples on Modal, A10G GPU or CPU;
- **synthetic-only:** run only on synthetic fixtures;
- **untested:** never run;
- **UIT-specific:** can only be checked by the user on UIT.

## Contents
- [1. Archive and clean-directory test](#1-archive-and-clean-directory-test)
- [2. Documentation linter](#2-documentation-linter-teststest_docspy-shipped)
- [3. Real development samples run for v0.2.0](#3-real-development-samples-run-for-v020-steps-not-already-verified-in-v010)
- [4. Carried over from v0.1.0](#4-carried-over-from-v010-real-development-samples-see-test_reportmd)
- [5. Component status](#5-component-status)
- [6. Open research settings](#6-open-research-settings-configurable-must-be-decided-on-development-data)
- [7. Remaining blockers](#7-remaining-blockers)
- [8. Spend](#8-spend)

## 1. Archive and clean-directory test
- Archive: `trace_cap_uit_v0.2.0.tar.gz`. Its SHA256 is in the `.sha256` file next to it and in the final report. v0.1.0 is kept unchanged.
- The test (`archive_test_v2.sh` in the agent workdir) extracted the archive into a fresh temporary directory and ran with `env -i` (only HOME, PATH, the two roots and the uv Python directory), with outbound network blocked by a socket guard.

| Step | Command | Outcome |
|---|---|---|
| checksums | `sha256sum -c MANIFEST.sha256` | PASS |
| lockfile install | `scripts/setup_uit.sh core` | PASS (Python 3.12.16, uv 0.14.0) |
| offline validation | `scripts/validate.sh` | PASS: shell syntax, config (local + UIT), `--help` for all 23 subcommands, imports, **pytest 41/41** (includes the doc linter and the v0.2.0 CLI tests), synthetic end-to-end, named checks |
| generated references current | `python scripts/gen_reference.py --check` | PASS |
| runbook §1/§3 | `leap --version`, `config validate`, `config show`, `--profile configs/machine_uit.yaml config validate`, `doctor`, `models download --dry-run`, `data manifest` | PASS |
| tutorial A (synthetic block executed **verbatim** from `EXPERIMENT_RUNBOOK.md` §14A) | `synthetic make` → `synthetic adapters` → `concepts` → `policies --arm patient_lora` → `retrieve --temporal both --verify-direct --score` → `read` → `judge` → `tables` | PASS (8/8); the LEAP + Hybrid Forge cells are filled, other datasets MISSING |
| patient selection | `--pids-file`, `--sample-patients --seed`, `--split dev --exclude-prompt-selection`; unknown ID | PASS; unknown ID → exit 2 |
| full CLI flow (v0.1.0 test re-run on the v0.2.0 archive) | every system × retriever × state on 3 datasets, published systems, 2 readers × 8 conditions, judge, tables, stats | PASS; replay = direct **480/480**; resume reused 12/12 caches; stale cache → exit 2; wrong-patient adapter → exit 2 |
| tables / statistics (runbook §10–11, §14B) | `plan --tables table1\|table2\|table3`, `plan --full`, `score`, `qa-score`, `tables --tables table1,table3 --out …`, `stats`, `decide` | PASS; `decide` → MISSING (expected: no Query2doc / patient-LoRA inputs in that run) |
| named checks / utilities | `check metrics-example\|date-parsing\|vendored\|adapter-switching\|table3-arm-matching\|teacher-overlap`, `lora storage`, `lora verify` (+ wrong patient → exit 2), `teacher status`, `teacher export`, `lora folds` | PASS |
| export/import (runbook §9.4) | `read --export --synthetic` → synthetic `results.jsonl` → `offload verify` → `offload import` → `read --export --synthetic` | PASS (`n_missing: 0` after import). Real models never used (`offload run` untested) |
| Slurm | `bash -n` on every `.sbatch`/`.sh`; `slurm/run_local.sh check metrics-example` | PASS. **`sbatch --test-only` NOT tested (no Slurm here)** |
| hygiene | grep for absolute paths / `import modal` in the runtime path | none |

### 1a. Final run summary
`SUMMARY: 58 passed, 0 failed` on the final archive. This covers sections 0–11 of `archive_test_v2.sh`, with the full v0.1.0 CLI flow nested inside. The export/import row passed: `read --export --synthetic` → `offload verify` → `offload import` → `read --export --synthetic` with `n_missing: 0`.

## 2. Documentation linter (`tests/test_docs.py`, shipped)
- **Commands:** every `leap …` command in a fenced code block of README, README_UIT, EXPERIMENT_RUNBOOK, SOURCE_CODE_GUIDE, TRANSFER_LIST, VERIFICATION_REPORT, PROTOCOL_MAP and `docs/*.md` is parsed by the real argparse parser. This includes commands inside `slurm/submit.sh … --`, `run_local.sh` and `--wrap "…"`. Placeholders are substituted first. Result: **105 commands parse.**
- **Paths:** every referenced package path exists.
- **Config keys:** every referenced config key exists in the manifest or profile.
- **Generated references:** `docs/CLI_REFERENCE.md`, `docs/CONFIG_REFERENCE.md` and `docs/API_INDEX.md` are regenerated by `scripts/gen_reference.py --check`, so they cannot drift from the code.

## 3. Real development samples run for v0.2.0 (steps not already verified in v0.1.0)
| Check | What ran | Outcome | Evidence (agent workdir) |
|---|---|---|---|
| Runbook tutorial A through the **documented CLI** (v0.1.0 verified the stages through the Python API only) | Forge dev patient <FORGE_DEV_PID_A> on Modal A10G, package installed from the lockfile | all commands exit 0 (table below) | `evidence/tutorial_a_real.json` |
| Recompute stored metrics from saved artifacts | package `metrics.unit_metrics` on the stored pilot rankings (`visit_ranking_full`) vs the stored per-question metrics | **6/6 states (Original, LEAP pilot, Query2doc; OFF and ON) × 1,420 Forge dev questions match, per-question difference ≤ 1e-9**; e.g. Original Hybrid OFF R@5 0.5436, C@5 0.3824, MRR 0.5523 | `evidence/recompute_pilot_metrics.json` |
| Transfer sizes and checksums | read-only CPU scan of the Modal volume + local checksums | filled into `TRANSFER_LIST.md` | `evidence/transfer_sizes.json`, `transfer_shared_hashes.json` |

Tutorial A on real data, command by command (all from `EXPERIMENT_RUNBOOK.md` §14A):

| Command | Result |
|---|---|
| `data import` | 10,742 questions |
| `teacher status` | existing teacher output present, not yet imported through the package: `n_present_unverified`; usable as documented |
| `lora train` | complete in 32 s |
| `lora verify` | ok |
| second `lora train` | `skipped_verified` |
| `concepts` | 119 s, including vLLM load |
| `policies --arm patient_lora` | 135 s; the patient's own adapter was used |
| `retrieve --system trace_cap --retriever hybrid --temporal both --verify-direct --score` | replay = direct 2/2 |
| `retrieve --system original …` | scored |
| `retrieve … --temporal on` | pure cache replay (1/1 reused, 0.8 s) |
| `read --reader reader_7b --cond retrieved --system trace_cap --state off` | 100 s |
| `judge … --export` | 1 job exported |
| `tables` | Forge Hybrid rows filled, the rest MISSING |
| `plan --tables table1` | 22 MISSING conditions listed |
| `decide` | MISSING, correct |

**Observation (not a result):** that patient's single question yielded 2 concept policies, and both fell back to the raw concept (0/2 valid after grounding). One question is far too small to estimate the patient-LoRA fallback rate. The ≤ 10 % rule must be checked on the development study.

## 4. Carried over from v0.1.0 (real development samples; see `TEST_REPORT.md`)
These checks were not re-run because the code paths are unchanged:
- prompt rendering byte-identical to the Qwen chat templates;
- reference rankings identical (pilot and preflight);
- adapter switching and wrong-patient rejection in vLLM;
- Table 3 arm matching (509-chunk patient);
- LoRA 3 epochs with resume (the off-by-one bug was fixed then);
- 7B reader memory and fit;
- answer extraction on saved outputs;
- Query2doc V1 vs V3 (both refused on 2 questions);
- query truncation 64–512;
- teacher overlap review (74/135,744 examples excluded, 318 target items stripped);
- Chat/DS/Forge import counts.

v0.2.0 code changes (see `CHANGELOG.md`) were tested synthetically and with the real tutorial A above.

## 5. Component status
| Component | Status |
|---|---|
| Install from lockfile, validate.sh, CLI, configs, doc linter | locally verified (clean archive; synthetic data) |
| Data import + validation (Forge, Chat, DS) | locally verified on real files (counts exact) |
| Section-bounded Chat segmentation and chunk counts | locally verified (all data); MedCPT embedding of sections **untested** |
| Patient selection flags | synthetic-only, plus `--pids` on real data |
| Teacher export/import | synthetic-only; existing Forge dev teacher outputs reused on real data |
| Patient LoRA training / resume / skip / metadata | locally verified (2 patients in v0.1.0; 1 patient through the CLI in v0.2.0) |
| Shared LoRA cross-fitting (`lora folds`, `train-shared`) | `lora folds` synthetic-only; `train-shared` **untested on GPU** |
| Concepts / policies (base, patient LoRA) | locally verified (1–2 patients) |
| Query2doc | locally verified on 2 questions: **refusals under both V1 and V3** |
| BM25 / MedCPT / Hybrid retrieval, ON/OFF replay | locally verified |
| NV-Embed-v2, DR.EHR-large, Qwen3-Embedding-8B, Reason-ModernColBERT | **untested on real data** (synthetic stand-ins only) |
| Reader 7B | locally verified (2 questions in v0.1.0; 1 via CLI in v0.2.0) |
| Reader 32B, Prometheus judge, teacher 32B | export/import synthetic-only; `offload run` with a real model **untested** |
| Metrics, statistics, tables, decide | synthetic-only for statistics, tables and decide; metric recomputation verified against stored real results |
| Slurm templates | syntax + local mode only; **UIT-specific** |
| GPU memory on a UIT shard, quotas, uv/Python download, partitions/accounts | **UIT-specific** |

## 6. Open research settings (configurable; must be decided on development data)
- `query2doc.variant`: V1 (default) vs V3. Both refused on the checked prompt-selection questions.
- `retrieval.query_encoder_max_tokens`: 64 vs 192. 64 clips 289/300 Forge Query2doc and 185/300 Chat history queries; 192 clips 0 and 1.
- `tables.table3_include_shared_lora`: conditional.
- `temporal.boundary_rules`, `lora.budget.rule`, `lora.adapter_save_dtype`, `teacher_overlap.threshold`, `retrieval.single_component_normalization`, `retrieval.query_field_budget`, `readers.answer_line_patterns`, `judge.seed_rule`, `splits.chat`, `splits.ds`.

## 7. Remaining blockers
1. Query2doc refusals under both V1 and V3 on the checked questions.
2. Query cap 64 vs 192 undecided.
3. Adapter storage: 119.8 MB fp32 per adapter, about 223.5 GB for about 1,866 adapters, over the 100 GB quota. bf16 (~112 GB) still exceeds it. Batch-wise retention is documented, but no automatic prune command exists.
4. LoRA reserved-memory peak of 21.7 GiB (491-example patient), close to a 24 GB shard. Larger patients may need `expandable_segments` or a different per-device batch, which must be documented.
5. The 32B teacher, the 32B reader and the Prometheus judge run only via export/import on a ≥ 2 × 80 GB machine.
6. Real NV-Embed-v2, DR.EHR-large, Qwen3-Embedding-8B and ColBERT runs are untested.
7. Shared LoRA on GPU is untested.
8. Chat and DS have no development/test split yet.
9. Nothing has been tested on UIT.

## 8. Spend
- Modal billing posted for this package's `tcuit` apps before this task: $1.64.
- This task ran tutorial A (about 12 A10G-minutes) plus two CPU scans. The posted total at report time and the estimate are given in the final report; both are far below the $5 cap.
