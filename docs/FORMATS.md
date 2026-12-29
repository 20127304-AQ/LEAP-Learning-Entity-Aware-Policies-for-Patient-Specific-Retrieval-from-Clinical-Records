# File formats — LEAP Portable UIT Package

`fixtures/` contains a **synthetic** example of every file listed here. The `SYNTHETIC` marker files make the pipeline refuse to mix those examples with real data.

## Inputs (`$LEAP_DATA_ROOT/datasets/<dataset>/`)
| File | Schema |
|---|---|
| `questions.jsonl` | `qid, pid, dataset, split, question, history[] (Chat: earlier content questions), unit_type, gold_units[], retrieval_eligible, qa_eligible, gold_evidence_eligible, exclusion_reasons[], cutoff` + Forge/DS `reference_answer`; Chat `options{A..E}, correct_option, gold_status`; DS `source_unit, eligible_units[]`; Forge `prompt_selection_patient` |
| `$DATA_ROOT/manifests/` (PRIVATE) | `forge_split.json {dev:[pids], test:[pids]}`, `prompt_selection_patients.json {pids, qids}`, `patients_<ds>.csv (pid, n_chunks, chunks_sha256, …)`; installed by `leap data install-archive`; location overridable with `LEAP_MANIFESTS`; `leap synthetic make` writes synthetic equivalents |
| `splits.json` | Forge `{dev:[pids], test:[pids], frozen:true}`; Chat/DS `{all:[pids], frozen:false}` |
| `<bundle>/<pid>/chunks.jsonl` | one chunk per line, `chunk_id, pid, visit_order, date, datetime, note_id?, chunk_index, text, num_tokens`; Chat section bundles add `unit:[note_id, section_label, occurrence], unit_index, start_char, end_char` |
| `<bundle>/<pid>/timeline.jsonl` | one document (visit/note) per line with `visit_order, text, visit_datetime|charttime, note_id?` |
| `<bundle>/<pid>/emb.npy` | MedCPT-Article float16 [n_chunks, 768]; `emb_<encoder>.npy` + `emb_<encoder>.json` for nv_embed / dr_ehr / qwen3 |
| `<bundle>/<pid>/bm25_index/` | bm25s index (stopwords `en`) |
| `<bundle>/<pid>/links.parquet` | structural link table (vendored builder): `chunk_id,row,pid,doc_id,datetime,...` |
| `teacher/<dataset>/<pid>/` | `summary.json {summary_text}`, `entities.jsonl`, `policies.jsonl {canonical_entity_id, keywords[], search_trajectories[]}`, `expressions.jsonl {canonical_entity_id, question_expressions[]}`, `TEACHER_META.json` after import |
| `adapters/<dataset>/<split>/<pid>/` | `adapter_model.safetensors`, `adapter_config.json`, `tracecap_adapter.json` (scope, pid, dataset, split, snapshot_sha256, teacher_sha256, recipe_sha256, base_revision, adapter_sha256, training log: examples, tokens, update steps, completed epochs, peak memory) |

Legacy inputs for `leap data import` (your authorized export): `forge/benchmark.csv` (columns `person_id, question, answer, reasoning_type, is_temporal, ...`), `chat/questions.csv` (`subject_id, turn_index, turn_type, question, option_a..option_e, correct_answer`), `ds/ehr_ds_qa.jsonl` (`qid, pid, question, reference_answer`), `manifests/*` (ID/hash manifests). Expected checksums are listed in `src/leap/resources/expected_counts.json`.

## Outputs (`$LEAP_DATA_ROOT/runs/<run>/<dataset>/`)
| File | Content |
|---|---|
| `resolved_config.<stage>.json` | resolved manifest + profile + software versions + input hashes + multiplier |
| `q2d/expansions.jsonl` | `qid, raw_text, class, fallback, fallback_reason, expansion, prompt_sha256` |
| `policy/concepts.jsonl`, `policy/policies_<arm>.jsonl` | concepts (`kept[]`), policies per concept, adapter name/sha |
| `cache/<system>__<retriever>/<qid>.npz` (+`.done.json`) | full pre-boost per-channel component scores (replay source) |
| `rankings/<system>__<retriever>__<off|on>.jsonl` | full ranking: `chunk_ranking, fused_scores, chunk_units, unit_ranking, channels, norm_params, search_log, mask_info, top5_vs_off (ON)` |
| `rankings/<published>__native__native.jsonl` | published systems, full ranking + stage scores |
| `scores/<same name>.jsonl` | per-question metrics (`status` ok / excluded / MISSING) |
| `qa/<reader>/<tag>.prompts_meta.jsonl, .answers.jsonl, .judge.jsonl, .scored.jsonl` | reader prompts (hash, tokens, fits), answers + extraction, judge score, merged Correct / Token-F1 |
| `../tables/tables.md, table{1,2,3}.csv, stats.json` | paper-ready Markdown, long CSV, paired statistics (MISSING flagged) |
| `gencache/<model>.jsonl` (under `runs/`) | generation cache (key = prompt + model revision + adapter + decoding) |
| `exchange/<batch>/jobs.jsonl, EXPORT.json, results.jsonl, IMPORTED.json` | export/import batches for stages that do not fit a shard |
