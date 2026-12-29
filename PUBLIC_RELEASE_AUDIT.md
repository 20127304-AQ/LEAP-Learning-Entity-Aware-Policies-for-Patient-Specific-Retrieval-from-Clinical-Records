# PUBLIC_RELEASE_AUDIT — LEAP v0.3.0

This audit covers the GitHub-ready public source tree prepared from v0.2.0. **Nothing has been pushed or published.** The release decision, the repository licence and the items in §5 are left to the user.

## Contents
1. [Scientific implementation preserved](#1-scientific-implementation-preserved)
2. [Removed or moved out of the public tree](#2-removed-or-moved-out-of-the-public-tree)
3. [Scan of the final public tree](#3-scan-of-the-final-public-tree-all-files-including-fixtures-and-generated-references)
4. [Execution path](#4-execution-path)
5. [Licensing audit](#5-licensing-audit-items-marked--need-user-confirmation)
6. [Data use](#6-data-use)

## 1. Scientific implementation preserved
| Item | v0.2.0 | v0.3.0 public | Result |
|---|---|---|---|
| `configs/research_manifest.yaml` (file SHA256) | `b905ba2ec93677b5…` | `b905ba2ec93677b5…` | identical (byte-for-byte) |
| science hash (`Settings.science_sha()`, all scientific settings) | `bbc732a035fdd622…` | `bbc732a035fdd622…` | identical |
| `uv.lock` | `5f6a6ac25b89ce49…` | `5f6a6ac25b89ce49…` | identical (only the project version line will differ after the version bump; see `CHANGELOG.md`) |
| Python AST of every module with docstrings stripped | – | – | **30 of 34 identical**, including scoring, temporal, policy, queries, q2d, packing, readers, metrics, stats, lora, pipeline, published, qa and prompts. The 4 that changed are infrastructure only: `checks.py`, `cli.py`, `importers.py`, `synthetic.py`. `archives.py` is new |
| vendored modules (body after the 2 header lines) | – | – | identical. The `links.py` and `sections.py` bodies hash to the original TRACE-Lite source SHAs recorded in their old headers |

Docstring/comment-only edits replaced internal provenance paths in `prompts.py`, `q2d.py` and `lora.py` (AST identical).

## 2. Removed or moved out of the public tree
| Item (v0.2.0) | Content | Action in v0.3.0 |
|---|---|---|
| v0.2.0 `resources/data_manifest/patients_forge.csv` (removed) | 829 internal EHRForge patient IDs + per-patient file hashes | **moved** to the private manifests: `$DATA_ROOT/manifests/patients_forge.csv`, shipped in the `forge_core` private archive |
| `…/patients_chat.csv` | 967 MIMIC subject_ids (PhysioNet-credentialed) + hashes | moved: `$DATA_ROOT/manifests/patients_chat.csv` (`chat_core`) |
| `…/patients_ds.csv` | 70 MIMIC subject_ids + hashes | moved: `$DATA_ROOT/manifests/patients_ds.csv` (`ds_core`) |
| `…/forge_split.json` | internal dev/test patient lists | moved: `$DATA_ROOT/manifests/forge_split.json` (`forge_core`) |
| `…/prompt_selection_patients.json` | 30 internal patient IDs + 42 question IDs | moved: `$DATA_ROOT/manifests/prompt_selection_patients.json` (`forge_core`) |
| `…/datasets.json` | expected counts + SHA256 of source files; **no IDs** | **kept** as `src/leap/resources/expected_counts.json`. It has no patient or question IDs, and the counts and file hashes are needed to validate an installation. Hashes of restricted files reveal nothing about their content |
| `optional/export_from_modal.sh` | Modal volume names and export commands | **removed** from the public tree; replaced by `scripts/export_private_data.sh` (generic, path-only) and `leap data export-archives`/`install-archive`. The Modal-specific builder stays in private storage |
| real patient/question IDs in `EXPERIMENT_RUNBOOK.md`, `TEST_REPORT.md`, `VERIFICATION_REPORT.md`, `CHANGELOG.md`, `TRANSFER_LIST.md` | e.g. the development patients used for checks, reference question IDs | replaced by shell variables (`$PID`, `$OTHER_PID`) in commands and role placeholders (`<FORGE_DEV_PID_A>`, `<FORGE_DEV_QID_1>`, …) in reports. The placeholder ↔ ID mapping is kept only in private storage |
| internal provenance paths (`shared/...`) in docstrings, `resources/*.json` `source` fields, vendored headers | workspace layout | replaced with neutral provenance text. **Kept:** two comments in `configs/research_manifest.yaml` ("shared/trace_cap stage2", "preflight"), to keep the research configuration byte-identical. They name an internal component, not a secret; flagged for the user |
| Modal volume names, workspace paths in `TRANSFER_LIST.md` | – | `TRANSFER_LIST.md` rewritten around the private archives (names, sizes, SHA256, destinations); storage locations kept in private notes |

**Loader.** `importers.manifests_dir()` reads private manifests from `$LEAP_MANIFESTS`, otherwise from the profile key `paths.manifests` (default `${LEAP_DATA_ROOT}/manifests`). A missing file raises an error naming the file and pointing to `DATASET_SETUP.md` (exit 2). `leap synthetic make` writes synthetic manifests with the same names and schemas, so tests and tutorials never need the private files. This is tested in `tests/test_private_manifests.py`.

## 3. Scan of the final public tree (all files, including fixtures and generated references)
| Pattern | Hits |
|---|---|
| any of the 1,866 real patient IDs (checked against the full private ID list) | 0 |
| real question IDs (`bench_row…`, `chatqa_…`, `ehr_ds_qa_…`) | 0 |
| Modal volume names, agent/workspace paths, internal URLs | 0 (after the `TRANSFER_LIST.md` rewrite) |
| Google Drive file IDs | 0 (the only regex matches were a Markdown anchor and a Hugging Face revision hash) |
| e-mail addresses, Hugging Face tokens, usernames | 0 |
| fixtures | synthetic only (patients `9000xx`/`9100xx`/`9200xx`, marked `SYNTHETIC`) |

## 4. Execution path
- No Modal import anywhere in `src/`, `scripts/` or `slurm/`.
- No network access at runtime except `leap models download`.
- `.gitignore` excludes environments, caches, HF cache, `DATA_ROOT` contents (anchored at the repository root), adapters, `*.safetensors`, `*.npy`, `*.faiss`, `*.parquet`, archives, `.env` and logs. It re-includes the synthetic `fixtures/`.
- `.gitattributes` forces LF for `*.sh`, `*.sbatch`, `slurm/*`, `scripts/*` and text files, and marks binary types.
- Executable bits were checked with `git ls-files -s` in a fresh clone (see `VERIFICATION_REPORT.md`).

## 5. Licensing audit (items marked ⚠ need user confirmation)

### 5.1 Code in this repository
| Component | Origin | Licence status |
|---|---|---|
| `src/leap/*` | written for this project | ⚠ **repository licence not chosen** (see §5.5) |
| `src/leap/vendored/{temporal,links,sections}.py` | frozen TRACE-Lite / LEAP preflight modules (same project) | ⚠ confirm the user owns or may relicense this code |
| `prompts.py`: concept/policy prompts (LEAP), reader prompts | same project | ⚠ as above |
| Query2doc prompt format | method of Wang et al. 2023 ("Query2doc"); instruction text re-typed | method citation needed; no code copied |
| `resources/judge_protocol_prometheus.json` | Prometheus-2 absolute-grading template and rubric (prometheus-eval library, **Apache-2.0**) | attribution / NOTICE recommended |
| `resources/demonstrations_msmarco_seed42.json` | **4 MS MARCO passages + queries** embedded verbatim | ⚠ **MS MARCO terms: "non-commercial research purposes only"**. Confirm that redistributing 4 examples in a public repository is acceptable, or replace them with self-written demonstrations (this would change the Query2doc prompt, so it must be decided before Query2doc is frozen) |

### 5.2 Models referenced (downloaded by the user, never redistributed)
| Model | Licence (model card) | Commercial use |
|---|---|---|
| Qwen/Qwen2.5-3B-Instruct (LEAP policy model) | ⚠ **Qwen Research License**, non-commercial only | **restricted**; affects the core method |
| Qwen/Qwen2.5-7B-Instruct, Qwen/Qwen2.5-32B-Instruct (readers) | Apache-2.0 | allowed |
| Qwen/Qwen3-Embedding-8B (Hybrid RAG) | Apache-2.0 | allowed |
| ncbi/MedCPT-Query-Encoder / -Article-Encoder | ⚠ "other" (custom NCBI terms) | unclear; check the terms |
| nvidia/NV-Embed-v2 | ⚠ CC-BY-NC-4.0 | restricted |
| THUMedInfo/DR.EHR-large | Apache-2.0 per card (fine-tune of the non-commercial NV-Embed-v2 base) | ⚠ check the upstream inheritance |
| lightonai/Reason-ModernColBERT | ⚠ CC-BY-NC-4.0 | restricted |
| prometheus-eval/prometheus-8x7b-v2.0 (judge) | Apache-2.0 (training data subject to OpenAI terms) | allowed |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-32B (teacher) | MIT | allowed |

### 5.3 Datasets (never in the repository)
| Dataset | Terms |
|---|---|
| EHR-DS-QA, EHRNote-ChatQA | built on MIMIC-IV notes. ⚠ **PhysioNet Credentialed Health Data Use Agreement**: only credentialed users in approved environments |
| EHRForge (Internal-829) | ⚠ internal data under the user's agreement |
| MS MARCO | non-commercial research only (see §5.1) |

### 5.4 Python dependencies (locked in `uv.lock`)
| Licence | Packages |
|---|---|
| Apache-2.0 | vLLM, PEFT, transformers, accelerate, safetensors, bm25s, pyarrow |
| MIT | PyLate, PyYAML |
| BSD | numpy, pandas, scipy, PyTorch (BSD-style) |

No copyleft dependency was identified in the direct dependencies. Transitive dependencies were not audited one by one ⚠.

### 5.5 Repository licence (recommendation only, not chosen)
- **Option A, Apache-2.0** for the code. Permissive with a patent grant. The README must state clearly that the models (Qwen2.5-3B, NV-Embed-v2, Reason-ModernColBERT) and data carry their own non-commercial terms.
- **Option B, MIT.** Simpler, no patent grant.
- **Option C, a non-commercial licence** (e.g. PolyForm Noncommercial or CC-BY-NC-4.0 for code and docs). Matches the non-commercial model and data stack, but is not OSI open source.

In every case, add a NOTICE file listing the Prometheus template (Apache-2.0) and, if kept, the MS MARCO demonstrations.

**Needs user confirmation:**
1. Repository licence.
2. Ownership and relicensing of the vendored TRACE-Lite / preflight code and the prompts.
3. Redistribution of the 4 MS MARCO demonstrations.
4. Acceptability of the non-commercial Qwen2.5-3B base for the intended use.
5. MedCPT and DR.EHR terms.
6. Whether the two internal-provenance comments may stay in `research_manifest.yaml`.
7. Whether UIT is an environment approved under the PhysioNet DUA (§6).

## 6. Data use
- The private archives (`DATASET_SETUP.md`, `TRANSFER_LIST.md`) contain MIMIC-derived ChatQA and DS data and internal EHRForge data.
- ⚠ **Moving ChatQA and DS data to UIT requires that UIT be an environment approved under the user's PhysioNet Credentialed Health Data Use Agreement. The user must confirm this.** The EHRForge data is subject to the user's internal agreement.
- The public repository contains no patient data, no IDs and no gold labels.
