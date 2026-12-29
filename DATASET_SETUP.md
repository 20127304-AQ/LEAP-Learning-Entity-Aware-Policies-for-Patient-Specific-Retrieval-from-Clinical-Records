# DATASET_SETUP — Chuẩn bị dữ liệu thật cho LEAP trên UIT (v0.4.0; archives unchanged since v0.3.0)

Tài liệu này **không chứa dữ liệu bệnh nhân**. Mã nguồn công khai không có ID bệnh nhân, split hay gold. Toàn bộ dữ liệu thật nằm trong **các archive riêng tư**; danh sách, kích thước và SHA256 ở `TRANSFER_LIST.md`.

> ⚠ **Điều kiện pháp lý.** EHRNote-ChatQA và EHR-DS-QA được tạo từ MIMIC-IV (PhysioNet Credentialed Health Data Use Agreement). Chỉ chuyển `chat_core` và `ds_core` lên UIT khi **UIT là môi trường được phép theo DUA của bạn**; bạn phải tự xác nhận điều này. EHRForge tuân theo thỏa thuận nội bộ.

Quy ước (có thể đổi, không bao giờ cố định trong mã):
```bash
export LEAP_PROJECT_ROOT=$HOME/LEAP     # mã nguồn (HOME 20 GB)
export LEAP_DATA_ROOT=$HOME/data/leap                 # dữ liệu riêng tư (vùng data 100 GB)
export LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit.yaml
DATA_ROOT=$LEAP_DATA_ROOT
```
Nếu vùng data 100 GB của bạn không nằm dưới `$HOME/data`, hãy trỏ `LEAP_DATA_ROOT` tới đúng vùng đó. `scripts/setup_uit.sh` sẽ cảnh báo nếu `DATA_ROOT` nằm trong quota HOME.

## Mục lục
1. [Cần những gói nào, lấy ở đâu](#1-cần-những-gói-nào-lấy-ở-đâu)
2. [Chuyển sang UIT](#2-chuyển-sang-uit)
3. [Kiểm tra và giải nén vào DATA_ROOT](#3-kiểm-tra-và-giải-nén-vào-data_root)
4. [Import câu hỏi + gold (chỉ khi cần làm lại)](#4-import-câu-hỏi--gold-chỉ-khi-cần-làm-lại)
5. [Kiểm tra số lượng bệnh nhân/câu hỏi và ánh xạ bằng chứng](#5-kiểm-tra-số-lượng-bệnh-nhâncâu-hỏi-và-ánh-xạ-bằng-chứng)
6. [Kiểm tra BM25 và embedding dense](#6-kiểm-tra-bm25-và-embedding-dense)
7. [Chỉ sinh những index còn thiếu](#7-chỉ-sinh-những-index-còn-thiếu)
8. [Dùng lại Teacher outputs](#8-dùng-lại-teacher-outputs)
9. [Một bệnh nhân đã sẵn sàng cho training + retrieval chưa?](#9-một-bệnh-nhân-đã-sẵn-sàng-cho-training--retrieval-chưa)
10. [Cả dataset đã sẵn sàng cho benchmark chưa?](#10-cả-dataset-đã-sẵn-sàng-cho-benchmark-chưa)
11. [Bộ file tối thiểu để bắt đầu nghiên cứu Forge dev](#11-bộ-file-tối-thiểu-để-bắt-đầu-nghiên-cứu-forge-dev)

## 1. Cần những gói nào, lấy ở đâu
| Archive | Nội dung | Cần cho |
|---|---|---|
| `forge_core.tar.gz` | bundle EHRForge (829 bệnh nhân: chunk, timeline, MedCPT `emb.npy`, BM25, links), `questions.jsonl`/`splits.json` đã import, file nguồn (`legacy/`), manifest riêng tư (split, prompt-selection, checksum từng bệnh nhân) | mọi thí nghiệm Forge |
| `forge_teacher_dev124.tar.gz` | Teacher outputs của 124 bệnh nhân Forge dev | LEAP / LoRA trên Forge dev |
| `chat_core.tar.gz` | bundle ghi chú EHRNote-ChatQA (967), câu hỏi, gold, manifest riêng tư | Chat (sau đó phải xây index theo section, §7) |
| `ds_core.tar.gz` | bundle EHR-DS-QA (70), câu hỏi, source note, manifest riêng tư | DS |

- Các archive nằm trong kho lưu trữ riêng tư của người giữ dữ liệu (không public). Mỗi archive đi kèm `<archive>.MANIFEST.json` (từng file: đường dẫn, byte, SHA256) và `<archive>.sha256`.
- Trong môi trường được phép, có thể dựng lại đúng các archive này từ nguồn bằng `scripts/export_private_data.sh <source_root> <out_dir>` (gọi `leap data export-archives` rồi `verify-archive`).

## 2. Chuyển sang UIT
Chạy trên máy đang giữ archive:
```bash
rsync -av --progress forge_core.tar.gz* forge_teacher_dev124.tar.gz* <user>@<uit-login-host>:~/data/leap/incoming/
scp chat_core.tar.gz chat_core.tar.gz.MANIFEST.json chat_core.tar.gz.sha256 <user>@<uit-login-host>:~/data/leap/incoming/
```
Trên UIT:
```bash
mkdir -p $DATA_ROOT/incoming && cd $DATA_ROOT/incoming && sha256sum -c *.sha256
```
Kiểm tra thành công: mọi dòng in `OK`.

## 3. Kiểm tra và giải nén vào DATA_ROOT
Chạy trong job (node đăng nhập chỉ có 1 CPU / 2 GB):
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu -- data verify-archive --archive $DATA_ROOT/incoming/forge_core.tar.gz
slurm/submit.sh cpu -- data install-archive --archive $DATA_ROOT/incoming/forge_core.tar.gz
slurm/submit.sh cpu -- data install-archive --archive $DATA_ROOT/incoming/forge_teacher_dev124.tar.gz
slurm/submit.sh cpu -- data install-archive --archive $DATA_ROOT/incoming/chat_core.tar.gz
slurm/submit.sh cpu -- data install-archive --archive $DATA_ROOT/incoming/ds_core.tar.gz
```
- `install-archive` làm các việc sau:
  - kiểm tra SHA256 của archive và của **từng file** so với MANIFEST;
  - giải nén đúng cấu trúc `$DATA_ROOT`;
  - từ chối ghi đè file khác nội dung (trừ khi có `--force`);
  - ghi `$DATA_ROOT/manifests/INSTALLED_<archive>.json`.
- Chỉ cài vài bệnh nhân: thêm `--pids <id1>,<id2>`. File không gắn với bệnh nhân (câu hỏi, manifest) luôn được cài.
- Kết quả:
```
$DATA_ROOT/datasets/{forge,chat,ds}/bundle/<pid>/...
$DATA_ROOT/datasets/{forge,chat,ds}/{questions.jsonl,splits.json,IMPORT.json}
$DATA_ROOT/legacy/...                 (file nguồn để import lại)
$DATA_ROOT/manifests/...              (RIÊNG TƯ: split, prompt-selection, checksum từng bệnh nhân)
$DATA_ROOT/teacher/forge/<pid>/...    (124 Forge dev)
```
- Manifest riêng tư được đọc từ `$DATA_ROOT/manifests` (khóa profile `paths.manifests`). Muốn để chỗ khác thì đặt `export LEAP_MANIFESTS=/path/to/manifests`. Nếu thiếu, mọi lệnh trên dữ liệu thật dừng với thông báo `private manifest '…' not found` (exit 2).

## 4. Import câu hỏi + gold (chỉ khi cần làm lại)
Archive đã chứa `questions.jsonl` được import sẵn. Chỉ import lại khi đổi phiên bản gói hoặc nghi ngờ file:
```bash
slurm/submit.sh cpu -- data import --dataset forge --legacy $DATA_ROOT/legacy
slurm/submit.sh cpu -- data import --dataset ds --legacy $DATA_ROOT/legacy
slurm/submit.sh cpu -- data import --dataset chat --legacy $DATA_ROOT/legacy
```
Với Chat, chạy lại `data import --dataset chat` **sau** `index chat-sections` (§7), để gold được ánh xạ trên các unit thật của index.

## 5. Kiểm tra số lượng bệnh nhân/câu hỏi và ánh xạ bằng chứng
```bash
slurm/submit.sh cpu -- data validate --dataset forge --strict
slurm/submit.sh cpu -- data validate --dataset chat
slurm/submit.sh cpu -- data validate --dataset ds --strict
leap data manifest
```
**Số mong đợi** (cũng có trong `src/leap/resources/expected_counts.json`):

| Dataset | Mong đợi |
|---|---|
| Forge | 829 bệnh nhân, 158.989 chunk, 10.742 câu hỏi (dev 1.420 / test 9.322), 20 câu có hơn 5 visit gold |
| Chat | 967 bệnh nhân, 22.046 chunk gốc (**không** theo section), 8.036 câu content; gold 5.678 single / 2.136 multi / 214 partially mapped / 8 unresolved |
| DS | 70 bệnh nhân, 2.320 chunk, 478 câu QA, 332 câu (47 bệnh nhân) đủ điều kiện xếp hạng |

- **Ánh xạ bằng chứng:**
  - Forge: `gold_units` = visit;
  - Chat: `gold_status` + `gold_units` = section;
  - DS: `source_unit` + `eligible_units`.
- Số liệu nằm trong `datasets/<ds>/IMPORT.json`. Nếu có trường `hash_mismatch` thì file nguồn khác bản đã kiểm chứng.

## 6. Kiểm tra BM25 và embedding dense
Embedding MedCPT-Article (`emb.npy`, float16 × 768) và index BM25 nằm **trong** các bundle, căn hàng theo `chunks.jsonl`:
```bash
slurm/submit.sh cpu -- data check-ready --dataset forge --pids $PID
slurm/submit.sh cpu -- data check-ready --dataset ds
```
- `check-ready` kiểm tra từng bệnh nhân: số hàng embedding = số chunk, BM25 nạp được và đúng số tài liệu, links đúng số dòng, có câu hỏi, và có Teacher (Forge).
- Thử truy hồi thật cho một bệnh nhân (BM25 chạy trên CPU; MedCPT/Hybrid cần môi trường `infer`):
```bash
slurm/submit.sh cpu -- retrieve --run check --dataset forge --pids $PID --system original --retriever bm25 --temporal both --verify-direct --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run check --dataset forge --pids $PID --system original --retriever hybrid --temporal both --verify-direct --score
```
- **Kiểm tra:** `direct_equal_replay.n_equal = n`, và `scores/original__hybrid__off.jsonl` có `status: ok`.

## 7. Chỉ sinh những index còn thiếu
| Thiếu | Lệnh | Mẫu Slurm | Ước tính (**chưa đo trên UIT**) |
|---|---|---|---|
| Index Chat theo section + MedCPT-Article (78.224 chunk) | `index chat-sections` | `slurm/gpu_array.sbatch` qua `submit.sh array` | khoảng 15–25 phút GPU tổng (preflight đo ~120 chunk/s trên A10G); VRAM < 4 GB |
| NV-Embed-v2 (mỗi dataset) | `index embed --dataset forge --encoder nv_embed` | `slurm/gpu_stage.sbatch` (env `embed442`) | Forge 158.989 chunk: khoảng 1,5–3 giờ (A100 đo 16–28 chunk/s); VRAM ~16 GB sau khi nạp. Sát shard: thử 1 bệnh nhân trước |
| DR.EHR-large | `index embed --dataset forge --encoder dr_ehr` | như trên | tương tự NV-Embed-v2 (~20 chunk/s trên A100; ~16 GB) |
| Qwen3-Embedding-8B (Hybrid RAG) | `index embed --dataset forge --encoder qwen3` | `slurm/gpu_stage.sbatch` (env `train`) | khoảng 1,5–2 giờ cho Forge (A100 ~26 chunk/s); mô hình 8B bf16 ≈ 16 GB + activation: **có thể vượt 24 GB**; thử 1 bệnh nhân trước |

```bash
N=4; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=infer,LEAP_NUM_SHARDS=$N -- index chat-sections
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset forge --encoder nv_embed --pids $PID
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset forge --encoder dr_ehr --pids $PID
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- index embed --dataset forge --encoder qwen3 --pids $PID
```
- Embedding đã có và khớp (hash chunk + revision) sẽ tự bỏ qua. **Đừng tạo lại** MedCPT `emb.npy` của các bundle: chúng đã được kiểm chứng.
- Nghiên cứu Forge dev với Hybrid **không cần** các embedding ở bảng trên; chúng chỉ dùng cho các hàng NV-Embed-v2, DR.EHR-large và Hybrid RAG của Bảng 1.

## 8. Dùng lại Teacher outputs
```bash
leap teacher status --dataset forge --split dev
leap check teacher-overlap --dataset forge
```
- **Kết quả mong đợi:**
  - `n_missing: 0` cho 124 bệnh nhân dev. Trạng thái "present_unverified" là bình thường: file có đủ nhưng chưa đi qua `teacher import`.
  - Bộ lọc trùng lặp benchmark: 74 / 135.744 ví dụ bị loại, 318 mục target bị bỏ.
- Teacher outputs tương thích với gói hiện tại: đủ 4 file; mọi policy trỏ tới entity có thật; 28.910 entity / 28.729 policy.
- Adapter cũ (pilot/preflight) **không** dùng được; xem `TRANSFER_LIST.md`.

## 9. Một bệnh nhân đã sẵn sàng cho training + retrieval chưa?
```bash
leap data check-ready --dataset forge --pids $PID
leap teacher status --dataset forge --pids $PID
```
Sẵn sàng khi `ready: true`, danh sách `patients_not_ready` rỗng, và Teacher không thiếu. Sau đó có thể chạy `lora train --pids $PID` (xem `EXPERIMENT_RUNBOOK.md` §5).

## 10. Cả dataset đã sẵn sàng cho benchmark chưa?
```bash
slurm/submit.sh cpu -- data check-ready --dataset forge --strict
slurm/submit.sh cpu -- data check-ready --dataset chat --strict
slurm/submit.sh cpu -- data check-ready --dataset ds --strict
leap plan --run dev1 --datasets forge
```
- Sẵn sàng khi `ready: true` và `dataset_level.patient_count_matches_expected: true`.
- Với Chat, `check-ready` kiểm tra index **theo section** (`bundle_sections`), nên sẽ báo chưa sẵn sàng cho tới khi chạy xong `index chat-sections` (§7).
- `plan` liệt kê mọi điều kiện còn MISSING cùng lệnh để chạy.

## 11. Bộ file tối thiểu để bắt đầu nghiên cứu Forge dev
- **Archive:** `forge_core.tar.gz` + `forge_teacher_dev124.tar.gz` (kèm MANIFEST và `.sha256`).
- **Mô hình:** `leap models download --only policy_base,query_encoder,article_encoder,reader_7b`.
- **Các bước:** §3 → §5 (Forge) → §6 → §8 → `EXPERIMENT_RUNBOOK.md` §14B.
- **Không cần:** Chat/DS, NV-Embed, DR.EHR, Qwen3 hay index theo section.
