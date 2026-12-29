# GPU compatibility, memory profiles and reproducibility across hardware (v0.4.0 Part C)

LEAP Portable Package v0.4.0 (CLI coverage + fixes). Measured numbers are in `GPU_FEASIBILITY.md` and
`VERIFICATION_REPORT.md` (Part C). Units: GiB = 2^30 bytes everywhere (configs, checks, logs, docs, tests);
1 GB = 0.931 GiB. The UIT RTX PRO 6000 Blackwell exposes 97,887 MiB = 95.59 GiB, so a quarter of the card (one
Slurm shard) is about 23.90 GiB and half is about 47.80 GiB.

## 1. Environments (lockfile `uv.lock`; install with `uv sync --frozen --extra <env>`)

| Environment | torch | CUDA | Key libraries | sm_120 kernels |
|---|---|---|---|---|
| `train` | 2.8.0+cu128 (PyTorch cu128 index) | 12.8 | transformers 4.56.2, peft 0.21.2, PyLate 1.6.0 | yes |
| `embed442` | 2.8.0+cu128 (PyTorch cu128 index) | 12.8 | transformers 4.42.4 (NV-Embed-v2 / DR.EHR remote code) | yes |
| `infer` | 2.14.0+cu130 (PyPI default) | 13.0 | vLLM 0.33.0, transformers 5.20.2 | yes |

- `embed442` changed in v0.4.0 from torch 2.2.0/cu121 (no sm_120 kernels; its arch list stops at sm_90) to
  2.8.0+cu128. transformers stays at 4.42.4. This is an environment change, so it was equivalence-checked (section 3).
- `infer` cannot use the cu128 index: vLLM 0.33.0 pins torch==2.14.0, and torch 2.14.0 exists only as cu126 (no
  sm_120), cu130 and cu132. The PyPI default build (CUDA 13.0) contains sm_120 kernels and needs an NVIDIA driver
  >= 580. Changing the vLLM version would change the generation environment, so it was not done.
- Attention uses PyTorch SDPA or the vLLM backends. flash-attn is not a dependency of any environment.
- Arch lists were verified on CPU from the lockfile installs (`torch._C._cuda_getArchFlags()`): all three environments
  list `sm_70 ... sm_100 sm_120` (infer: from `sm_75`).

**sm_120 itself is untested.** Modal offers no sm_120 GPU. GPU tests ran on A10G (sm_86), A100 (sm_80) and H200
(sm_90), plus the optional B200 (sm_100) smoke check of the Blackwell family recorded in `VERIFICATION_REPORT.md`.
Run the doctor on the UIT GPU before any experiment.

## 2. `leap doctor --gpu-test` (run on UIT inside each environment)

```bash
leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env embed
leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env train
leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env infer
leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env infer --no-models
```

The doctor reports, as JSON, and exits 1 on failure:
- GPU name, compute capability, and whether `sm_XY` is in `torch.cuda.get_arch_list()`;
- CUDA runtime, driver, torch, vLLM and transformers versions;
- a bf16 and fp32 1024² matmul and a bf16 causal SDPA, both checked against float64 references;
- a tiny random-init transformer forward/backward pass;
- fingerprints of the environment's real models on SHIPPED SYNTHETIC text (`doctor.GPU_TEST_PASSAGES` /
  `GPU_TEST_QUERIES`; no patient data): embed → NV-Embed-v2 + DR.EHR-large, train → Qwen3-Embedding-8B,
  infer → MedCPT plus a vLLM import check;
- visible free GPU memory against the active profile's `resources.gpu_budget_gib`.

Fingerprints are compared with `src/leap/resources/gpu_reference_v040.json`. That file holds 256-d seeded random
projections of the L2-normalised embeddings, computed on Modal A10G in the v0.4.0 environments; a JL projection
preserves 1 − cosine to about ±12 % relative. A model passes when every projected cosine is ≥ 0.999
(`GPU_TEST_MIN_COSINE`) and the top-1 passage for each query is identical. Models missing from the HF cache are
reported as `skipped`, not as failures.

## 3. Embedding equivalence across environments (C1d) and the cross-environment rule

OLD (torch 2.2.0/cu121) and NEW (torch 2.8.0+cu128) were compared on A10G. Both used transformers 4.42.4 and the same
package code. The comparison used one authorized patient per dataset, every document chunk and every query variant
each retriever consumes:
- NV-Embed-v2: original, query2doc, concept_only and base_policy policy queries (policy queries exist only where
  concepts exist, i.e. Forge; Chat/DS have no teacher summaries yet);
- DR.EHR-large: native queries.

Results:
- minimum document cosine 0.999996 and minimum query cosine 0.9999998;
- maximum |Δscore| 2.0e-4, identical top-1 in 100 % of queries, minimum Kendall τ 0.9966;
- per-question retrieval metrics identical in 27 / 27 CLI ranking files (OFF and ON), including hit@1, MRR,
  recall@5, complete@5 and first gold rank.

Rankings differed only by swaps among tail near-ties (first difference typically at unit rank ≥ 27 of 59 on Forge
and ≥ 44 of 47 on Chat). The record is shipped as `src/leap/resources/equivalence_embed442_v040.json`.

Rule (`execfp.check_embedding_env`):
- `leap index embed` writes the execution fingerprint (`exec`) into `emb_<name>.json`.
- Dense retrieval and the published systems compare the document embeddings' environment identity (torch, CUDA,
  transformers, compute capability) with the query encoder's current identity.
- Different identities are refused unless an equivalence record covering both is passed with `--accept-cross-env`.
  The record must state `verdict: equivalent`, list `encoders` and `envs`, and its scope is only the listed identities.
- Archived embeddings without `exec` (original preprocessing, MedCPT `emb.npy`) are accepted and reported as
  `accepted_unknown`; `leap index build` checks them separately (cosine ≥ 0.99999).

## 4. Fallback: computing embeddings on another GPU

If an encoder cannot run on UIT, compute **all** of its embeddings elsewhere, in one environment. That means the
document embeddings and every query variant: original, query2doc, LEAP / concept / policy queries, and the
published systems' native queries. Query embeddings are computed inside `retrieve` / `published` (the full score
cache), so the fallback is to run those commands on the external GPU and bring back the run directory.

Order matters, because LEAP query texts depend on the generated policies:
1. On UIT (or wherever the policy model runs), run `q2d`, `concepts`, `policies` for every arm and the `lora` adapters
   first.
2. Transfer the dataset bundle plus the run's `q2d/` and `policy/` directories to the external GPU (sha256 manifest,
   private channel; see `TRANSFER_LIST.md`).
3. On the external GPU:

```bash
leap index embed --dataset forge --encoder nv_embed
leap retrieve --run dev1 --dataset forge --split dev --system trace_cap --retriever nv_embed --temporal both
leap published --run dev1 --dataset forge --split dev --system dr_ehr_large
```

4. Return `emb_<name>.npy/.json` (with `exec`) and the run's `cache/`, `rankings/` and `scores/`. ON/OFF are replayed
   on CPU from the score cache. Re-running `retrieve` on UIT reuses the cache only if every input hash (including the
   embedding file sha256) matches. Re-encoding queries on UIT against external document embeddings is refused unless
   an equivalence record covers both environments (section 3).

## 5. Machine profiles (hardware only; never part of the science hash)

| Profile | Slice (GiB) | Budget (GiB) | Why this budget |
|---|---|---|---|
| `configs/machine_uit_24gb.yaml` | 23.9 | 22.0 | 1.9 GiB for the CUDA context (outside the allocator cap) and workspaces |
| `configs/machine_uit_48gb.yaml` | 47.8 | 45.0 | 2.8 GiB headroom; used to resume or run workloads above 24 GB |
| `configs/machine_large_gpu.yaml` | 79.2 | 74.0 | A100/H100-80; the same budget on a 96 GB card keeps KV capacity identical |
| `configs/machine_2x80gb.yaml` | 79.2 / GPU | 74.0 / GPU | frozen teacher engine: tensor parallel 2, max_model_len 131072 |
| `configs/machine_141gb.yaml` | 139.7 | 130.0 | one H200: Prometheus-2-8x7B judge at tensor parallel 1 |

How the budget is used:
- **Before any model loads** (`memory.preflight`): the workload's requirement (`memory.WORKLOAD_GIB`, measured or
  estimated) must fit the budget, and `torch.cuda.mem_get_info` free memory must cover the budget. Otherwise the
  command exits with code 3 and names the profile to use. Recipes, contexts, max_tokens and precision are never
  changed to make something fit.
- **Enforcement**: torch workloads run under `torch.cuda.set_per_process_memory_fraction(budget/total)`; vLLM gets
  `gpu_memory_utilization = budget/total` derived from the same number.
- `expandable_segments` applies to torch workloads only and is removed before a vLLM engine starts. Measured: with it,
  vLLM 0.33.0 start-up transiently used 46.9 GiB for a 22 GiB budget (22.1 GiB without it).
- `vllm_flashinfer_autotune: false` in every GPU profile, so all profiles use the same kernels.
- **LoRA**: the recipe is fixed (micro-batch 4 × grad-accum 2) and there is no automatic fallback. Out of memory under
  24 GB exits with code 3 and a resume hint; re-run the SAME command with `configs/machine_uit_48gb.yaml` and it
  resumes from the last checkpoint. Resuming verifies recipe, data, budget and base revision (`RESUME_META.json`).
- **Teacher**: `leap teacher context` (CPU) reports per-phase context needs for every patient. `teacher generate`
  checks every request (prompt + think cap + separator + answer cap) against the profile's `teacher_max_model_len`
  before calling the model. A request that does not fit stops with code 3 and names `teacher_route_to`; it is never
  truncated.

## 6. Reproducibility across profiles (C6)

- Every generative and embedding output records an execution fingerprint: GPU model and compute capability, tensor
  parallel, max_num_seqs, max_model_len, dtype, batch size, vLLM / torch / CUDA / transformers versions, profile and
  budget.
- Generative stages (teacher, q2d, concepts, policies, reader, judge) lock `execfp.GEN_LOCK_FIELDS` per run + stage in
  `EXEC_LOCK.json`. Resuming, reusing the generation cache or importing offload results under different locked
  settings is refused (exit 2). The live engine locks first, so another profile's cache entries are never adopted.
- `--accept-exec-change` records an explicit exception in the lock history. No paper condition needs it.
- Recommendation: run all reader conditions of a table (and each generative stage) under ONE profile. Greedy outputs
  can differ with batch composition (`max_num_seqs`), tensor parallel size and kernels; the measured agreement for
  reader-7B is in `VERIFICATION_REPORT.md`.
