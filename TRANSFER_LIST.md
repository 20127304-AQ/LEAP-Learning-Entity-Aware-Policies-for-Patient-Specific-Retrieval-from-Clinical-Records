# TRANSFER_LIST — what to obtain before starting, and private data archives (LEAP v0.5.0; archives unchanged since v0.3.0)

## 0. Definitive file inventory (v0.5.0)

### 0.1 Files the user must obtain BEFORE starting
| # | File | Bytes | SHA256 | Where it is now | Goes to (UIT) |
|---|---|---|---|---|---|
| 1 | public code: `git clone` of the public LEAP repository (or `leap_public_v0.5.0.tar.gz`) | ≈0.6 MB archive | in `leap_public_v0.5.0.tar.gz.sha256` next to the archive (an archive cannot contain its own hash) | public GitHub / `shared/leap_public/` | `~/LEAP` (HOME) |
| 2 | `forge_core.tar.gz` (+ `.MANIFEST.json` 1,440,963 B, `.sha256`) | 375,201,703 | `49a4237d477f58994bbce33da24afe3b16a4606c1760f3d98f09750e907c29e9` | private store (see 0.2) | `$LEAP_DATA_ROOT/incoming/` |
| 3 | `forge_teacher_dev124.tar.gz` (+ `.MANIFEST.json` 98,395 B, `.sha256`) | 5,587,740 | `bff1437c13cf39d65351711d20ff34b01ccf02277597cdcad02abc20a0d0843d` | private store | `$LEAP_DATA_ROOT/incoming/` |
| 4 | `chat_core.tar.gz` (+ `.MANIFEST.json` 1,676,106 B, `.sha256`) | 89,954,243 | `fbd35de04fbefa7b3d6b83d785ac1dc994b9ce842648bb54aea00028c35155f4` | private store | `$LEAP_DATA_ROOT/incoming/` (only if UIT is approved under the PhysioNet DUA) |
| 5 | `ds_core.tar.gz` (+ `.MANIFEST.json` 121,232 B, `.sha256`) | 8,372,852 | `00e0a76a7ade05cd1e36e6fe15a7888a0da96d5e888ded7be92f9ee8ecad475b` | private store | `$LEAP_DATA_ROOT/incoming/` (same DUA condition) |

Total private download ≈ 479 MB (+ 3.3 MB manifests); installed ≈ 0.96 GB.

### 0.2 Physical location of the private archives (verified 2026-12-29, SHA256 recomputed)
- Canonical: the data custodian's private cloud volume (exact location in the private companion note, not in this
  public tree) — all 4 archives + `.MANIFEST.json` + `.sha256` (SHA256 recomputed in place: all equal to the `.sha256`
  files and to the values above).
- Workspace copy: the project's private export folder `archives/` — all 4 archives present again (forge_core and
  chat_core were restored byte-exactly from the volume; `sha256sum -c *.sha256` → 4 × OK).
- Never in the public tree or in any GitHub-bound file. The archives are NOT regenerated.

### 0.3 Model weights (`leap models download --only <keys>`; whole Hugging Face repos at pinned revisions)
**Always pass `--only`**: without it the command downloads all 11 models (≈ 311 GB), which does not fit UIT.

| key | model | revision | download (GB) | runs on UIT 24 GB (1 shard) | 48 GB (2 shards) | needs |
|---|---|---|---|---|---|---|
| `policy_base` | Qwen/Qwen2.5-3B-Instruct | `aa8e7253…` | 6.18 | yes (concepts/policies/Query2doc 22.5 GiB device measured) | yes | env `infer`, `train` (LoRA) |
| `query_encoder` | ncbi/MedCPT-Query-Encoder | pinned at download | 0.88 | yes | yes | `infer` |
| `article_encoder` | ncbi/MedCPT-Article-Encoder | pinned at download | 0.88 | yes | yes | `infer` (`index chat-sections`) |
| `nv_embed` | nvidia/NV-Embed-v2 | `3fa59658…` | 15.70 | yes (≈16–17 GiB) | yes | `embed442` |
| `dr_ehr` | THUMedInfo/DR.EHR-large | `daf56526…` | 31.41 | yes (≈16 GiB) | yes | `embed442` |
| `qwen3_embedding` | Qwen/Qwen3-Embedding-8B | `1d8ad4ca…` | 15.15 | try 1 patient first (may exceed 24 GB) | yes | `train` |
| `colbert` | lightonai/Reason-ModernColBERT | `e0bd6968…` | 1.20 | yes (with Qwen3 for Hybrid RAG) | yes | `train` |
| `reader_7b` | Qwen/Qwen2.5-7B-Instruct | `a09a3545…` | 15.24 | yes (22.1–23.1 GiB device measured) | yes | `infer` |
| `reader_32b` | Qwen/Qwen2.5-32B-Instruct | `5ede1c97…` | 65.54 | **no** | **no** | external 1 × 80 GB (`machine_large_gpu`, 74 GiB) |
| `judge` | prometheus-eval/prometheus-8x7b-v2.0 | `2db013b6…` | 93.41 | **no** | **no** | external 2 × 80 GB or 141 GB (`machine_2x80gb` / `machine_141gb`) |
| `teacher` | deepseek-ai/DeepSeek-R1-Distill-Qwen-32B | `711ad2ea…` | 65.54 | **no** | **no** | external 1 × 80 GB (≤ 43,008-token requests) / 2 × 80 GB (frozen engine) |

UIT-runnable models total ≈ 86.6 GB (sizes from the Hugging Face API at the pinned revisions). External models
(≈ 224.5 GB) are downloaded only on the external machine.

### 0.4 Already included in the 4 archives (do not regenerate)
Forge 829 + Chat 967 + DS 70 patient bundles (`chunks.jsonl`, `timeline.jsonl`, `links.parquet`); MedCPT-Article
`emb.npy` + `bm25_index/` for Forge and DS (and for the original Chat note store, which is NOT used for scoring);
`questions.jsonl`, references, gold evidence (`gold_units`, Chat `gold_status`, DS `source_unit`/`eligible_units`),
`splits.json`, `IMPORT.json`; Forge dev teacher outputs for 124 patients; legacy source CSV/JSON (`legacy/`); private
manifests (Forge split, prompt-selection patients, per-patient checksums).

### 0.5 Generated on UIT (or on an external GPU) by `leap` commands
Chat section-bounded bundles + MedCPT (`index chat-sections`, 78,224 chunks); NV-Embed-v2 / DR.EHR-large /
Qwen3-Embedding-8B passage embeddings (`index embed`); patient and shared adapters (`lora train`, `lora train-shared`);
concepts, policies (base_policy / patient_lora / shared_lora), Query2doc expansions; score caches, rankings, scores
(`retrieve`, `published`, `score`); reader answers (`read`; reader_32b via export/offload); judge outputs (`judge` via
export/offload); `qa-score`; `stats`, `tables`.

### 0.6 Still missing (cannot be produced on UIT)
- Teacher outputs for **705 Forge test + 967 Chat + 70 DS patients**: `teacher generate --export` on UIT →
  `offload run` on an external 1 × 80 GB GPU (requests ≤ 43,008 tokens) / 2 × 80 GB (frozen engine, 131,072) →
  `teacher import`. Without them, LEAP / Table 3 rows exist only for the 124 Forge dev patients.
- Chat and DS dev/test splits are OPEN (`splits.chat`, `splits.ds`); held-out claims on Chat/DS need a frozen split.
- reader_32b answers and Prometheus judge scores (external GPUs).

### 0.7 Are the 4 archives sufficient for the complete pipeline?
**No.** They are sufficient for every data-preparation, indexing, retrieval (Table 1 all rows incl. published
DR.EHR-large and Hybrid RAG), reader-7B and statistics step, and for the complete LEAP pipeline (teacher → LoRA →
policies → retrieval → reader-7B) on the **124 Forge dev patients**. They are **not** sufficient for LEAP / LoRA rows on
Forge test, Chat or DS (teacher outputs missing → external GPUs), for reader-32B and judge columns (external GPUs), or
for held-out Chat/DS claims (splits OPEN). Model weights are downloaded separately (0.3).



The public repository contains no data. Real data comes as private archives from the data custodian's storage. Each archive:
- is a deterministic `tar.gz` whose members are paths relative to `DATA_ROOT`;
- comes with `<archive>.MANIFEST.json` (every file's path, bytes and SHA256) and `<archive>.sha256`.

**Install:** `leap data install-archive --archive <file>` (see `DATASET_SETUP.md`).

**Rebuild from source in an authorized environment:** `scripts/export_private_data.sh`.

> ⚠ ChatQA and DS archives contain MIMIC-derived data (PhysioNet Credentialed Health Data Use Agreement). Transfer them only to environments approved under your DUA. EHRForge is internal data under the user's agreement.

## 1. Archives
| Archive | Content | Files | Uncompressed | Archive size | SHA256 (archive) | Destination | Lets you skip |
|---|---|---|---|---|---|---|---|
| `forge_core.tar.gz` | 829 EHRForge bundles (chunks, timeline, MedCPT `emb.npy`, BM25, links), `questions.jsonl` / `splits.json` / `IMPORT.json`, `legacy/` sources, private manifests (split, prompt-selection, per-patient checksums) | 8,299 | 699,150,460 B | 375,201,703 B | `49a4237d477f58994bbce33da24afe3b16a4606c1760f3d98f09750e907c29e9` | `$DATA_ROOT` | chunking, MedCPT embedding, BM25, links, Forge import |
| `forge_teacher_dev124.tar.gz` | teacher outputs of the 124 Forge dev patients | 620 | 44,167,452 B | 5,587,740 B | `bff1437c13cf39d65351711d20ff34b01ccf02277597cdcad02abc20a0d0843d` | `$DATA_ROOT` | teacher generation for Forge dev (DeepSeek-R1-32B, 2 × 80 GB) |
| `chat_core.tar.gz` | 967 EHRNote-ChatQA note bundles (original 22,046-chunk store), questions, gold, private manifests | 9,676 | 201,252,864 B | 89,954,243 B | `fbd35de04fbefa7b3d6b83d785ac1dc994b9ce842648bb54aea00028c35155f4` | `$DATA_ROOT` | note-level preprocessing, Chat import (re-import after `index chat-sections`) |
| `ds_core.tar.gz` | 70 EHR-DS-QA bundles, questions, source notes, private manifests | 707 | 17,721,232 B | 8,372,852 B | `00e0a76a7ade05cd1e36e6fe15a7888a0da96d5e888ded7be92f9ee8ecad475b` | `$DATA_ROOT` | DS preprocessing and import |

**Source-file checksums** (verified by `data import`; listed in `src/leap/resources/expected_counts.json`):

| File in the archives | Bytes | SHA256 |
|---|---|---|
| `legacy/forge/benchmark.csv` | 9,785,444 | `c6941600f135907724f450907b44fa9cc1830632b50af5fad16f6c5c1290af10` |
| `legacy/chat/questions.csv` | **10,777,826** (measured on the source volume; v0.2.0 listed the Chat bundle size by mistake) | `0760cd79c2bf9719537264efc07dced38a54d033f2f5f85b5941abbd9fea59cb` |
| `legacy/ds/ehr_ds_qa.jsonl` | 387,713 | `e0f96dd53a74d67dcca6b67bb44fcf8ef5b7ad1ceb612d2f2c615019bcfc2146` |
| `legacy/manifests/internal829_gold_visits.json` | 1,722,438 | `7013a55ae80cd3d1934b27f28efa910e25004b3b6245609392a408c252f34a7e` |
| `legacy/manifests/internal829_questions.csv` | 2,524,491 | `5a07cda90b421a439a4b7c72713c6a10df3c20935a5e8099426bdbd9f036db34` |
| `legacy/manifests/chatqa_questions_gold.json` | 6,840,072 | `16f411668c210f5a784c5474514bf97856c3cd509eb8e03d19c201ed3fc06474` |
| `legacy/manifests/dsqa_eval_primary_478_correct.json` | 265,500 | `aaa9494d6f65dd7769492d0cfbe8b50bfd0f2158c6bf85b61686d7cd320b8f27` |
| `legacy/manifests/dsqa_notes.json` | 95,252 | `3d4872e8341734bf823b48572670dd4224437a5f2b9c9103f029f5a79110d06d` |

**Bundle trees** (`python scripts/tree_sha256.py --only chunks.jsonl $DATA_ROOT/datasets/<ds>/bundle`):

| Bundle tree | Bytes | Files | chunks-tree hash |
|---|---|---|---|
| forge | 677,246,482 | 8,290 | `632f8266a88f68ebd5d65988402bd0154a363cbda3c7375cc4111a065e9df49b` |
| chat | 171,051,171 | 9,670 | `3fd39245457797388d727ebe6069877c16f20c5fd0df62ee9803795a8eaabad4` |
| ds | 16,681,166 | 700 | `c7b9405f749e11e0a9606ace22c9382230c11c1e961abd49aeea63bf3728f7cb` |

Teacher tree (`python scripts/tree_sha256.py $DATA_ROOT/teacher/forge`): 44,167,452 B, 620 files, `a0fb3c2a7bcae31b6f6bb3de009f3528880050da2ebe8996bbe6e8b56c4cf370`.

## 2. Not provided: generate on UIT (see `DATASET_SETUP.md` §7)
| Artifact | Command |
|---|---|
| Chat section-bounded index + MedCPT embeddings (78,224 chunks) | `index chat-sections`, then `data import --dataset chat` |
| NV-Embed-v2 / DR.EHR-large / Qwen3-Embedding-8B passage embeddings | `index embed --encoder nv_embed\|dr_ehr\|qwen3` (only for the Table 1 rows that use them) |
| Patient adapters | `lora train` |
| Model weights | `models download` (Hugging Face, pinned revisions) |

## 3. NOT reusable (do not transfer)
| Item | Why |
|---|---|
| Earlier Llama-based adapters / releases | different base model |
| Earlier Qwen preflight adapters | 300-step cap, trained before the teacher-benchmark overlap filter, no package metadata (rejected by `verify_adapter`) |
| Earlier reader outputs | different prompt; not keyed by the generation cache |
| Old Chat chunk→section mapping (22,046-chunk store) | chunks cross section boundaries; invalid for section scoring |
| Earlier Query2doc pseudo-documents | different prompt/model; regenerate with the frozen `query2doc.variant` |

## 4. Space on UIT (data quota 100 GB; HOME 20 GB)
Full disk budget and the DATA2 option: `LEAP_SETUP_AND_EXPERIMENT_GUIDE.md` (section "Ngân sách dung lượng").

| Item | Size |
|---|---|
| Installed datasets (all three) | about 0.96 GB (+ Chat sections ≈ 0.3 GB) |
| Archives in `incoming/` | 0.48 GB (may be deleted by the user after `data setup`) |
| Environments `core` / `infer` / `train` / `embed442` (+ uv cache) | several GB each; measure with `du -sh $LEAP_DATA_ROOT/envs/*` |
| Models runnable on UIT | ≈ 86.6 GB if all are kept (0.3) — does NOT fit together with everything else in 100 GB |
| Extra passage embeddings (float16, 4096-d) | ≈ 2 GB per encoder (Forge 1.3, Chat 0.64, DS 0.02) |
| Patient adapters | **119.7 MB each (fp32); about 223 GB for all 1,866 patients, which does NOT fit.** Process them in batches (`EXPERIMENT_RUNBOOK.md` §5.3) |

## 5. Artifact transfer between UIT and external GPUs (v0.4.0 Part C)

Use this for workloads that do not fit a UIT shard: the 32B teacher, reader-32B, the Prometheus judge, and the
embedding fallback (`GPU_COMPATIBILITY.md` §4). Private data and private outputs travel ONLY through private channels
(the private archive store or institution storage). Nothing from this section may enter the public tree.

**Generation batches** (reader-32B, judge, teacher rounds). Every bundle is self-describing and hash-checked:
- `EXPORT.json` records model, revision, decoding, engine settings and the sha256 of `jobs.jsonl`;
- `results.jsonl` carries `prompt_sha256` per job and the external machine's execution fingerprint (`exec`);
- `offload import` refuses jobs whose prompt hash does not match.

```bash
# UIT: build the batch (no model loaded)
leap read --run dev1 --dataset forge --split dev --reader reader_32b --cond gold --export
# external GPU (same package version and lockfile environment `infer`; profile chosen for that GPU)
leap --profile configs/machine_large_gpu.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_gold --tensor-parallel 1 --max-model-len 8192
leap offload verify --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_gold
# UIT: import (into the generation cache), then re-run the same command without --export to write the answers
leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_gold
leap read --run dev1 --dataset forge --split dev --reader reader_32b --cond gold --export
```

Rules:
- Run every batch of one stage on ONE machine type and profile. The imported records carry `exec`, and the run's
  `EXEC_LOCK.json` refuses mixtures.
- Teacher rounds use `leap teacher generate --export`. The batches include `prompt_format: token_ids_no_special`
  and the engine settings of the profile (tensor parallel, max_model_len, max_num_seqs).
- Directory integrity: create a manifest before sending and check it after receiving. Use the same tool on both ends,
  e.g. `find DIR -type f -print0 | sort -z | xargs -0 sha256sum > DIR.sha256`, then `sha256sum -c DIR.sha256` on
  arrival.

**Adapters.** Each adapter directory contains `adapter_model.safetensors`, `adapter_config.json` and
`tracecap_adapter.json`, which records the adapter sha256, teacher sha256, snapshot, recipe sha256 and base revision.
`leap lora verify` re-checks the adapter after transfer and rejects a wrong patient or a modified adapter.

**Embeddings / retrieval caches** (fallback). Transfer `emb_<name>.npy` + `emb_<name>.json` (with `exec`) and the run's
`cache/`, `rankings/`, `scores/`. The receiving side reuses them only if every input hash matches. It never re-encodes
queries against foreign document embeddings without an equivalence record (`--accept-cross-env`).
