# LEAP — Learning Entity-Aware Policies (v0.5.0)

Paper: *LEAP: Learning Entity-Aware Policies for Patient-Specific Retrieval from Clinical Records* (target ACL 2027).
Formerly **TRACE-CAP**: v0.5.0 is a rename-only release (science hash unchanged `bbc732a0…`); `trace-cap`, `import tracecap` and `TRACECAP_*` variables keep working as aliases — see `CHANGELOG.md`.

> **Tiếng Việt — bắt đầu từ đây:** [`LEAP_SETUP_AND_EXPERIMENT_GUIDE.md`](LEAP_SETUP_AND_EXPERIMENT_GUIDE.md) (cài đặt trên UIT, ví dụ hoàn chỉnh 1 bệnh nhân, rồi từng giai đoạn thí nghiệm). Tra cứu chi tiết: [`EXPERIMENT_RUNBOOK.md`](EXPERIMENT_RUNBOOK.md); bắt đầu nhanh: [`README_UIT.md`](README_UIT.md).

LEAP retrieves patient-specific evidence for longitudinal clinical QA. Per-patient LoRA adapters on Qwen2.5-3B-Instruct turn each concept in a question into a grounded retrieval policy. Policy channels are fused with the question channel (weighted RRF, k = 60), with an optional question-derived temporal multiplier (×1.5). This package reproduces the paired experimental plan, Tables 1–3, on EHRForge, EHRNote-ChatQA and EHR-DS-QA. It runs locally or under Slurm on a 24 GB GPU shard. Stages that need more memory (32B teacher/reader, Prometheus judge) use hash-verified export/import.

This repository contains **no** patient data, patient or question IDs, gold labels, adapters, model weights or credentials. Real data comes as private archives (`TRANSFER_LIST.md`, `DATASET_SETUP.md`), installed into a private `DATA_ROOT` together with the private manifests. The licence is not yet chosen (see `PUBLIC_RELEASE_AUDIT.md`).

## Quick start
```bash
export LEAP_PROJECT_ROOT=$PWD LEAP_DATA_ROOT=/path/to/private/data
export LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit_24gb.yaml
scripts/setup_uit.sh core          # private uv environment from uv.lock (Python 3.12)
scripts/validate.sh                # offline: syntax, config, CLI, pytest, synthetic end-to-end
```
Then run `leap doctor --synthetic-test` inside `srun --gres=shard:1 --cpus-per-task=4 --mem=8G --time=02:00:00 --pty bash`.

## Documents
| Document | Content |
|---|---|
| [`LEAP_SETUP_AND_EXPERIMENT_GUIDE.md`](LEAP_SETUP_AND_EXPERIMENT_GUIDE.md) | **Vietnamese setup + experiment guide (v0.5.0)**: UIT paths and directory tree, disk budget, file inventory, environments, transfer, first complete single-patient example, every phase for Tables 1–3, readiness checklist |
| [`EXPERIMENT_RUNBOOK.md`](EXPERIMENT_RUNBOOK.md) | Vietnamese step-by-step runbook: setup, data, patient selection, teacher, LoRA, policies, retrieval, temporal boosting, readers, metrics, every table, Slurm, troubleshooting, tutorials |
| [`SOURCE_CODE_GUIDE.md`](SOURCE_CODE_GUIDE.md) | architecture, file-by-file reference, key logic, configuration, artifacts and cache rules |
| [`README_UIT.md`](README_UIT.md) | one-page Vietnamese UIT quick start |
| [`DATASET_SETUP.md`](DATASET_SETUP.md) | Vietnamese guide: obtain, transfer, install and validate the private data archives; generate only missing indexes |
| [`PUBLIC_RELEASE_AUDIT.md`](PUBLIC_RELEASE_AUDIT.md) | what was removed or moved for the public release; licences; items needing confirmation |
| [`PROTOCOL_MAP.md`](PROTOCOL_MAP.md) | table row → command, split, model revision, inputs, outputs, metric; discrepancies vs the frozen code |
| [`TRANSFER_LIST.md`](TRANSFER_LIST.md) | definitive file inventory (archives, models, included / generated / missing); what is NOT reusable |
| [`COMMAND_GUIDE.md`](COMMAND_GUIDE.md) | copy-paste commands for every Table 1/2/3 condition on all three datasets (generated from `leap plan --full`) |
| [`PARAMETER_MATRIX.md`](PARAMETER_MATRIX.md) | every parameter classified CLI / manifest / profile / hardcoded / missing / ignored / untested, with file:line (generated) |
| [`VERIFICATION_REPORT.md`](VERIFICATION_REPORT.md) | per-version verification; v0.4.0: status of every condition (tested-real / tested-synthetic / untested / external-hardware) |
| [`TEST_REPORT.md`](TEST_REPORT.md) | v0.1.0 GPU checks on development samples |
| [`CHANGELOG.md`](CHANGELOG.md) | changes per version |
| `docs/CLI_REFERENCE.md`, `docs/CONFIG_REFERENCE.md`, `docs/API_INDEX.md` | generated from the code (`python scripts/gen_reference.py`) |
| `docs/FORMATS.md`, `docs/TEMPORAL_RULES.md`, `docs/CHECKS.md` | file formats, temporal rules, named checks |

Nothing has been run on UIT itself yet (sm_120 untested on real hardware); the single-patient walkthrough was run on an A100 under the `machine_uit_24gb` budget. The open research settings and remaining blockers are listed in `VERIFICATION_REPORT.md`.
