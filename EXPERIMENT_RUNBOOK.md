# EXPERIMENT_RUNBOOK — LEAP Portable UIT Package (v0.5.0; nội dung từ v0.2.0–v0.4.0, đổi tên TRACE-CAP → LEAP)

> **v0.5.0:** hướng dẫn chính cho UIT nay là [`LEAP_SETUP_AND_EXPERIMENT_GUIDE.md`](LEAP_SETUP_AND_EXPERIMENT_GUIDE.md)
> (cây thư mục và ngân sách dung lượng lấy từ mã nguồn, ví dụ hoàn chỉnh 1 bệnh nhân đã chạy thật, nhãn nơi chạy cho
> từng lệnh). Runbook này giữ vai trò tra cứu chi tiết. `trace-cap` = `leap`; `TRACECAP_*` = `LEAP_*` (LEAP thắng).

Đây là hướng dẫn chạy toàn bộ thí nghiệm trên máy chủ UIT (Slurm), từng bước theo thứ tự. Thuật ngữ kỹ thuật và tên lệnh giữ nguyên tiếng Anh.

**Phạm vi đã kiểm chứng.** Mọi lệnh `leap …` trong tài liệu này đã được chạy, hoặc ít nhất được parse (`--help`/dry-run), từ một bản giải nén sạch (xem `VERIFICATION_REPORT.md`). Danh sách tham số đầy đủ, sinh tự động từ mã nguồn, nằm trong `docs/CLI_REFERENCE.md`; cấu hình nằm trong `docs/CONFIG_REFERENCE.md`; cấu trúc mã nằm trong `SOURCE_CODE_GUIDE.md`. **Chưa có bước nào được chạy trên UIT**: phần "UIT-specific" phải do bạn kiểm tra.

**Quy ước placeholder** (thay bằng giá trị của bạn):
- `$TRACE_ROOT`: thư mục mã nguồn đã giải nén, trong HOME.
- `$DATA_ROOT`: thư mục dữ liệu riêng, trong quota data 100 GB.
- `<RUN>`: tên lượt chạy, ví dụ `dev1`.
- `<PID>`: mã bệnh nhân.
- `<JOBID>`: mã job Slurm.

Mã nguồn đọc hai biến `LEAP_PROJECT_ROOT` và `LEAP_DATA_ROOT`, nên luôn đặt:
```bash
export LEAP_PROJECT_ROOT=$TRACE_ROOT
export LEAP_DATA_ROOT=$DATA_ROOT
export LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit.yaml
```

**Mã thoát.** `0` = thành công. `2` = lỗi có thông báo rõ: thiếu input, cache cũ (stale), adapter sai bệnh nhân, cấu hình sai… Thông báo được in ra stderr dạng `leap: error: …`. Mã khác `0`/`2` là lỗi không lường trước (traceback); hãy gửi log về.

## Mục lục
1. [Thiết lập máy chủ ban đầu](#1-thiết-lập-máy-chủ-ban-đầu)
2. [Chuẩn bị dữ liệu](#2-chuẩn-bị-dữ-liệu)
3. [Chọn bệnh nhân](#3-chọn-bệnh-nhân)
4. [Teacher và dữ liệu huấn luyện](#4-teacher-và-dữ-liệu-huấn-luyện)
5. [Patient-specific LoRA](#5-patient-specific-lora-qwen25-3b-instruct)
6. [Sinh policy và Query2doc](#6-sinh-policy-và-query2doc)
7. [Retrieval](#7-retrieval)
8. [Temporal boosting](#8-temporal-boosting)
9. [Sinh câu trả lời](#9-sinh-câu-trả-lời)
10. [Metric và thống kê](#10-metric-và-thống-kê)
11. [Tái lập từng bảng](#11-tái-lập-từng-bảng)
12. [Slurm](#12-slurm)
13. [Xử lý sự cố](#13-xử-lý-sự-cố)
14. [Tutorials](#14-tutorials)

---

## 1. Thiết lập máy chủ ban đầu

**Ràng buộc UIT:**
- Ubuntu 24.04, Python 3.12, uv, Slurm.
- Một RTX PRO 6000 96 GB chia thành 4 shard; xin bằng `--gres=shard:1`. Một shard **không đảm bảo** đủ 24 GB, nên mục tiêu là < 20 GB mỗi job.
- Bộ nhớ đã đo trên A10G 24 GB:
  - LoRA, bệnh nhân 491 example: reserved đỉnh 21,7 GiB (allocated 17,5 GiB). **Sát giới hạn.**
  - Reader 7B (vLLM): 18,6 GiB, do vLLM cấp phát trước theo ngân sách 20 GB.
- Mỗi job: ≤ 8 CPU, ≤ 16 GB RAM, ≤ 72 giờ.
- Ngoài Slurm chỉ có 1 CPU / 2 GB, nên mọi việc nặng (kể cả CPU) đều chạy qua `sbatch`/`srun`.
- Quota: HOME 20 GB (chỉ mã nguồn), DATA 100 GB (dữ liệu, mô hình, adapter, cache, output, log).

### 1.1 Giải nén và đặt thư mục gốc
- **Mục tiêu:** có mã nguồn trong HOME và mọi thứ lớn dưới `$DATA_ROOT`.
- **Điều kiện tiên quyết:** quyền truy cập repository mã nguồn (hoặc bản `tar.gz` công khai kèm `.sha256`), và các archive dữ liệu riêng tư (`DATASET_SETUP.md`).
- **Lệnh chính xác:**
```bash
mkdir -p ~/LEAP && git clone <REPO_URL> ~/LEAP
TRACE_ROOT=~/LEAP
DATA_ROOT=$HOME/data/leap          # hoặc đường dẫn vùng data 100 GB của bạn
export LEAP_PROJECT_ROOT=$TRACE_ROOT LEAP_DATA_ROOT=$DATA_ROOT
export LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit.yaml
mkdir -p $LEAP_DATA_ROOT/{datasets,legacy,teacher,adapters,runs,exchange,hf,cache,tmp,slurm_logs,envs}
cd $LEAP_PROJECT_ROOT && sha256sum -c --quiet MANIFEST.sha256 && echo MANIFEST OK
```
- **Output:** cây thư mục dưới `$DATA_ROOT`. Theo `configs/machine_uit.yaml`, các đường dẫn là: `datasets/`, `teacher/`, `adapters/`, `runs/`, `exchange/`, `envs/`, `hf/` (= HF_HOME), `cache/uv`, `cache/pip`, `tmp/` (= TMPDIR), `slurm_logs/`.
- **Kiểm tra thành công:** lệnh cuối in `MANIFEST OK`.
- **Lỗi thường gặp:** `sha256sum` báo FAILED, tức file bị hỏng khi chuyển; hãy tải lại.
- **Có thể bỏ qua khi nào:** không bao giờ. Nên thêm ba dòng `export` vào `~/.bashrc`.

### 1.2 Môi trường `core` (CPU) và kiểm tra offline
- **Mục tiêu:** có môi trường riêng theo `uv.lock` (Python 3.12) và bộ kiểm tra tổng hợp chạy qua.
- **Cấu hình:** `scripts/setup_uit.sh` đặt `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TMPDIR` và `UV_PYTHON_INSTALL_DIR` vào `$DATA_ROOT`, kiểm tra quyền ghi và dung lượng trống, và cảnh báo nếu `$DATA_ROOT` nằm trong HOME.
- **Lệnh chính xác:**
```bash
cd $LEAP_PROJECT_ROOT
scripts/setup_uit.sh core
scripts/validate.sh
```
- **Output:** `$DATA_ROOT/envs/core`; dòng cuối in `ALL VALIDATION STEPS PASSED`.
- **Kiểm tra:** `$LEAP_DATA_ROOT/envs/core/bin/leap --version` in `leap 0.2.0`.
- **Lỗi thường gặp:**
  - `uv not found`: cài uv cho người dùng hiện tại (`pip install --user uv`).
  - `less than 10 GB free`: giải phóng dung lượng.
- **Có thể bỏ qua khi nào:** khi môi trường đã tồn tại và `validate.sh` vẫn chạy qua.

### 1.3 Môi trường GPU (`infer`, `train`, `embed442`)
- **Mục tiêu:** ba môi trường khóa phiên bản, xung đột nhau nên tách riêng:

| Môi trường | Gói chính | Dùng cho |
|---|---|---|
| `infer` | vLLM 0.33.0 | Qwen 3B/7B, MedCPT, export/import |
| `train` | torch 2.8.0, transformers 4.56.2, peft 0.21.2, PyLate 1.6.0 | LoRA, Hybrid RAG reranker |
| `embed442` | torch 2.2.0, transformers 4.42.4 | NV-Embed-v2, DR.EHR-large |

- **Lệnh chính xác** (chạy trong job Slurm vì node đăng nhập quá yếu):
```bash
sbatch --cpus-per-task=4 --mem=8G --time=04:00:00 -o $LEAP_DATA_ROOT/slurm_logs/setup-%j.out \
  --wrap "cd $LEAP_PROJECT_ROOT && scripts/setup_uit.sh infer && scripts/setup_uit.sh train && scripts/setup_uit.sh embed442"
```
- **Kiểm tra:** `ls $LEAP_DATA_ROOT/envs` có `core infer train embed442`; xem `du -sh $LEAP_DATA_ROOT/envs`.
- **Lỗi thường gặp:** hết quota khi cài torch. Dọn `$DATA_ROOT/cache/uv` sau khi cài xong (`rm -rf $LEAP_DATA_ROOT/cache/uv`); môi trường vẫn dùng được.
- **Có thể bỏ qua khi nào:** chỉ cần môi trường của những bước bạn chạy. Ví dụ: chỉ chấm điểm và lập bảng thì `core` là đủ.

### 1.4 Tải mô hình (lệnh DUY NHẤT dùng mạng)
- **Mục tiêu:** đưa các mô hình, đúng revision trong `configs/research_manifest.yaml` (`models.*`), vào `$DATA_ROOT/hf`.
- **Lệnh chính xác:**
```bash
source $LEAP_DATA_ROOT/envs/infer/bin/activate
leap models download --dry-run
sbatch --cpus-per-task=2 --mem=4G --time=12:00:00 -o $LEAP_DATA_ROOT/slurm_logs/dl-%j.out --wrap \
  "source $LEAP_DATA_ROOT/envs/infer/bin/activate && leap models download --only policy_base,query_encoder,article_encoder,reader_7b"
```
- **Output:** JSON có các trường `requested` và `resolved` cho từng mô hình. MedCPT chưa có revision ghi nhận trong manifest (`null`): hãy chép `resolved` vào `models.query_encoder.revision` và `models.article_encoder.revision`.
- **Kiểm tra:** chạy lại `--dry-run`; dung lượng `du -sh $LEAP_DATA_ROOT/hf` tăng.
- **Lỗi thường gặp:**
  - `only … GiB free under hf_home`: thiếu dung lượng (ngưỡng ở `quota.min_free_gib_before_download`, 23.3 GiB = 25 GB).
  - Mạng bị chặn trên node tính toán: chạy trên node có mạng nếu quy định UIT cho phép.
- **Có thể bỏ qua:** NV-Embed-v2/DR.EHR-large/Qwen3-Embedding-8B/ColBERT nếu chưa chạy Bảng 1 phần đó. Các mô hình 32B và Prometheus 8x7B chỉ cần ở máy export/import (§9.4).

### 1.5 Kiểm tra GPU/CUDA/torch trong Slurm + test tổng hợp
- **Lệnh chính xác:**
```bash
srun --gres=shard:1 --cpus-per-task=4 --mem=8G --time=02:00:00 --pty bash
source $LEAP_DATA_ROOT/envs/infer/bin/activate
nvidia-smi
leap doctor --synthetic-test > $LEAP_DATA_ROOT/doctor.json
free -g; df -h $LEAP_DATA_ROOT; quota -s
exit
```
- **Kiểm tra trong `doctor.json`:**
  - `synthetic_test.passed: true`;
  - `gpu.torch.cuda_available: true`;
  - `gpu.torch.free_gib`: bộ nhớ thực sự trống của shard (GiB). Nếu nhỏ hơn `resources.gpu_budget_gib` (22.0 GiB trong `configs/machine_uit_24gb.yaml`), mọi lệnh GPU dừng với mã thoát 3 TRƯỚC khi nạp mô hình và nêu profile cần dùng; kiểm tra bằng `leap doctor --gpu-test --env embed|train|infer`.
- **Gửi lại:** `doctor.json`. File này không có dữ liệu bệnh nhân.

---

## 2. Chuẩn bị dữ liệu

**Nguyên tắc.**
- Dữ liệu thật được cung cấp dưới dạng **các archive riêng tư** (`forge_core`, `forge_teacher_dev124`, `chat_core`, `ds_core`, …), kèm MANIFEST và SHA256. Archive giữ đúng cấu trúc `$DATA_ROOT`. Cách lấy, chuyển sang UIT, cài đặt và kiểm tra nằm trong **`DATASET_SETUP.md`**; danh sách archive nằm trong `TRANSFER_LIST.md`.
- Dữ liệu hạn chế và manifest riêng tư (ID bệnh nhân, split) **không bao giờ** nằm trong mã nguồn công khai.

### 2.0 Cài đặt archive dữ liệu (chung cho cả 3 dataset)
```bash
leap data verify-archive --archive $DATA_ROOT/incoming/forge_core.tar.gz
leap data install-archive --archive $DATA_ROOT/incoming/forge_core.tar.gz
```
Sau khi cài các archive, cây thư mục là:
```
$DATA_ROOT/datasets/forge/bundle/<pid>/{chunks.jsonl,timeline.jsonl,emb.npy,bm25_index/,links.parquet,store_meta.json}   (829)
$DATA_ROOT/datasets/chat/bundle/<pid>/{...cùng tên...}                                                                (967)
$DATA_ROOT/datasets/ds/bundle/<pid>/{...cùng tên...}                                                                   (70)
$DATA_ROOT/datasets/<ds>/{questions.jsonl,splits.json,IMPORT.json}       (đã import sẵn trong archive)
$DATA_ROOT/legacy/...                                                    (file nguồn để import lại khi cần)
$DATA_ROOT/manifests/{forge_split.json,prompt_selection_patients.json,patients_<ds>.csv}   (RIÊNG TƯ)
$DATA_ROOT/teacher/forge/<pid>/{summary.json,entities.jsonl,policies.jsonl,expressions.jsonl}                            (124 Forge dev)
```
- **Kiểm tra:** `data validate` so sánh SHA256 của từng `chunks.jsonl` với `$DATA_ROOT/manifests/patients_<ds>.csv` (riêng tư).

**Biểu diễn chung** (schema đầy đủ trong `docs/FORMATS.md`; ví dụ tổng hợp trong `fixtures/inputs/`):

| Khái niệm | Biểu diễn |
|---|---|
| Bệnh nhân | `pid` (chuỗi), mỗi bệnh nhân một thư mục bundle |
| Câu hỏi | một dòng trong `questions.jsonl` (`qid, pid, dataset, split, question, history, gold_units, retrieval_eligible, qa_eligible, gold_evidence_eligible, exclusion_reasons, …`) |
| Chunk | một dòng trong `chunks.jsonl`; 400 token MedCPT-Article, overlap 50, không vượt qua ranh giới visit/note (Chat: không vượt qua ranh giới section) |
| Đơn vị truy hồi (unit) | Forge `visit_order` (chuỗi). Chat `"<note_id>\|<section label>\|<occurrence>"`. DS `visit_order` của note |
| Ngày | `date` (YYYY-MM-DD) trên chunk và `links.parquet`; chunk không có ngày thì không bao giờ khớp mask thời gian |
| Candidate pool | mọi chunk của chính bệnh nhân đó (không gộp chéo bệnh nhân; `PatientBundle` kiểm tra `pid`) |

### 2.1 EHRForge (`forge`)
- **File cần có:** `legacy/forge/benchmark.csv` (cột `person_id, question, answer, reasoning_type, is_temporal, …`), `legacy/manifests/internal829_gold_visits.json` (`qid, row, pid, gold_visit_orders`), tùy chọn `internal829_questions.csv` (kiểm tra hash câu hỏi), và các bundle trong `datasets/forge/bundle/`.
- **Lệnh:**
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu -- data import --dataset forge --legacy $LEAP_DATA_ROOT/legacy
slurm/submit.sh cpu -- data validate --dataset forge --strict
```
- **Output:** `datasets/forge/{questions.jsonl, splits.json, IMPORT.json}`.
- **Kiểm tra:** trong `IMPORT.json`, `n_questions = 10742`, `by_split = {dev: 1420, test: 9322}`, `n_gold_gt5 = 20`, `n_question_sha_mismatch = 0`, `n_prompt_selection_questions = 752` (toàn bộ câu hỏi của 30 bệnh nhân prompt-selection), và không có trường `hash_mismatch`. `data validate` in `"ok": true`.
- **Split:** dev 124 bệnh nhân / test 705, cố định (`$DATA_ROOT/manifests/forge_split.json`, riêng tư).
- **Câu hỏi loại khỏi chấm retrieval:** không có gold visit thì `exclusion_reasons = ["no_gold_visit"]` (0 câu trên dữ liệu hiện tại).
- **Có thể bỏ qua:** khi `questions.jsonl` đã tồn tại và `IMPORT.json` khớp các số trên.

### 2.2 EHRNote-ChatQA (`chat`)
- **File cần có:** `legacy/chat/questions.csv` (16.072 lượt: `subject_id, turn_index, turn_type, question, option_a…option_e, correct_answer`), `legacy/manifests/chatqa_questions_gold.json`, và bundle ghi chú gốc trong `datasets/chat/bundle/<pid>/timeline.jsonl`.
- **Bước 1: index theo section** (chunk không bao giờ vượt section; unit = (note, nhãn section, lần xuất hiện)). Cần GPU để nhúng bằng MedCPT-Article; job array chia theo bệnh nhân:
```bash
N=4; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=infer,LEAP_NUM_SHARDS=$N -- index chat-sections
```
  `index chat-sections --no-embed` chỉ chunk + BM25 + links, chạy được trên CPU; khi đó **chỉ BM25 dùng được**.
- **Bước 2: import câu hỏi và gold** (luật của preflight: một section có đúng 1 unit cùng nhãn thì là mapped; nhiều unit thì partial; không có thì partial hoặc not found):
```bash
slurm/submit.sh cpu -- data import --dataset chat --legacy $LEAP_DATA_ROOT/legacy
slurm/submit.sh cpu -- data validate --dataset chat
```
- **Kiểm tra:**
  - `IMPORT.json → gold_status = {single: 5678, multi: 2136, partially_mapped: 214, unresolved: 8}` và `gold_status_matches_expected: true`.
  - Tổng số section/chunk phải là 69.709 / 78.224 (`store_meta.json` của từng bệnh nhân có `n_units`, `n_chunks`).
- **History:** chỉ gồm các câu hỏi CONTENT trước đó, không có câu trả lời hay lượt source; câu hiện tại đặt trước. Dùng giống nhau cho retrieval, concepts, policies, Query2doc và reader.
- **Loại trừ:** câu partial/unresolved bị loại khỏi chấm section và khỏi Gold evidence (`retrieval_eligible: false`), nhưng **vẫn ở trong QA**.
- **Split:** chưa có (mọi câu có `split: all`); đây là cài đặt mở `splits.chat`.
- **Có thể bỏ qua:** bước 1 cho bệnh nhân đã có `bundle_sections/<pid>/store_meta.json` khớp hash timeline (tự động bỏ qua).

### 2.3 EHR-DS-QA (`ds`)
- **File cần có:** `legacy/ds/ehr_ds_qa.jsonl` (`qid, pid, question, reference_answer`), `legacy/manifests/dsqa_eval_primary_478_correct.json`, `legacy/manifests/dsqa_notes.json`, và các bundle.
- **Lệnh:**
```bash
slurm/submit.sh cpu -- data import --dataset ds --legacy $LEAP_DATA_ROOT/legacy
slurm/submit.sh cpu -- data validate --dataset ds
```
- **Kiểm tra:** `n_questions = 478`, `n_retrieval_eligible = 332`, `n_retrieval_patients = 47`.
- **Điều kiện xếp hạng:** ≥ 2 note đủ điều kiện **và** một source note đã kiểm chứng nằm trong số đó.
  - Hồ sơ chỉ có một note: `exclusion_reasons = ["single_note_record_excluded_from_ranking"]`, bị loại khỏi Bảng 1 nhưng vẫn ở trong Bảng 2.
- **Tham chiếu:** random Hit@1 0,276, random MRR 0,511, earliest-note Hit@1 0,358 (`src/leap/resources/expected_counts.json`).

### 2.4 Embedding cho NV-Embed-v2, DR.EHR-large, Qwen3 (chỉ cần cho Bảng 1)
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset forge --encoder nv_embed
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset forge --encoder dr_ehr
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train    -- index embed --dataset forge --encoder qwen3
```
- Làm lại cho `--dataset chat` và `--dataset ds`.
- **Output:** `<bundle>/<pid>/emb_<enc>.npy` + `emb_<enc>.json` (revision, hash chunks). Lần sau tự bỏ qua.
- **Trạng thái:** **chưa chạy trên dữ liệu thật** (chỉ synthetic). Đo bộ nhớ trên shard trước khi chạy cả cohort, bằng `--pids` với 1 bệnh nhân.
- **Lỗi thường gặp:** `CUDA out of memory`. Hãy thử trước với một bệnh nhân; không tự bật quantization.

### 2.5 Phát hiện bản ghi thiếu hoặc lỗi
- `data validate` liệt kê bệnh nhân lạ, `chunks.jsonl` bị thiếu, checksum khác và qid trùng; `--strict` cho exit 2 nếu có vấn đề.
- `PatientBundle` dừng với `duplicate chunk ids`, chunk thuộc bệnh nhân khác (`PatientIsolationError`) hoặc số dòng embedding ≠ số chunk.

---

## 3. Chọn bệnh nhân

Trong các ví dụ, `$PID` và `$OTHER_PID` là mã bệnh nhân lấy từ manifest riêng tư (`$DATA_ROOT/manifests/forge_split.json`). Mã nguồn công khai không chứa ID thật.

Các stage theo câu hỏi (`q2d`, `concepts`, `policies`, `retrieve`, `published`, `read`, `judge`, `qa-score`) dùng chung các tham số chọn sau. `lora train`, `index` và `teacher` dùng các tham số bệnh nhân giống vậy.

| Cách chọn | Tham số | Ghi chú |
|---|---|---|
| Một bệnh nhân | `--pids $PID` | |
| Nhiều bệnh nhân | `--pids $PID,$OTHER_PID` | |
| Từ file | `--pids-file my_pids.txt` | mỗi dòng một ID; cho phép dòng trống và comment `#` |
| Tập con ngẫu nhiên có seed | `--sample-patients 10 --seed 42` | lấy sau khi đã lọc split, sắp xếp lại theo ID |
| Toàn bộ dev | `--split dev` | Forge; Chat/DS chỉ có `all` |
| Toàn bộ cohort | không truyền `--split`/`--pids` | |
| Loại 30 bệnh nhân prompt-selection | `--exclude-prompt-selection` | chỉ tác động trên `forge` |
| Chia theo Slurm array | `--shard auto` (hoặc `--shard 0/4`) | chia theo bệnh nhân |
| Giới hạn số câu | `--limit 5`, `--qids <FORGE_DEV_QID_1>` | |

- **ID không hợp lệ:** ID không thuộc dataset/split thì **báo lỗi** (exit 2, `requested patient IDs are not in dataset …`), không bị bỏ qua lặng lẽ. Đây là cách kiểm tra ID có đúng dataset/split hay không.
- **Bỏ qua phần đã xong / resume:** mọi stage tự bỏ qua output đã kiểm chứng (hash). Submit lại cùng lệnh là đủ.
- **Bệnh nhân prompt-selection:** 42 câu hỏi của 30 bệnh nhân Forge dev đã được dùng để chọn prompt Query2doc. Danh sách nằm trong manifest riêng tư `$DATA_ROOT/manifests/prompt_selection_patients.json`; trong `questions.jsonl` chúng có cờ `prompt_selection_patient: true`. Với mọi quyết định phát triển, thêm `--exclude-prompt-selection`, để còn 94 bệnh nhân dev.
```bash
leap retrieve --run dev1 --dataset forge --split dev --exclude-prompt-selection --system original --retriever hybrid --temporal both --score
```

---

## 4. Teacher và dữ liệu huấn luyện

### 4.1 Teacher (DeepSeek-R1-Distill-Qwen-32B): `leap teacher generate` (từ v0.4.0)
- **Mục tiêu:** mỗi bệnh nhân có `summary.json`, `entities.jsonl` (canonical entities: `canonical_entity_id, canonical_name, aliases, type, occurrences`), `policies.jsonl` (`canonical_entity_id, keywords, search_trajectories`) và `expressions.jsonl` (`canonical_entity_id, question_expressions`).
- **Phần cứng:** teacher cần 2 × 80 GB GPU (tensor parallel 2, `max_model_len` 131072) và **không vừa một shard**. Từ v0.4.0 gói có `leap teacher generate`: bản port không dùng Modal của mã teacher đóng băng (prompt vendored byte-identical, cùng model/revision, temperature 0,6, top_p 0,95, 4 pha: map + mentions, reduce + block merge, patient merge, policy). Chạy trực tiếp bằng vLLM trên máy 2 × 80 GB, hoặc dùng `--export` để xuất các lượt gọi cho `offload run` trên máy khác.
- **Dùng lại output có sẵn:** 124 bệnh nhân Forge dev đã có output teacher (xem `TRANSFER_LIST.md`). Đặt chúng vào `teacher/forge/<pid>/`, rồi kiểm tra:
```bash
leap teacher status --dataset forge --split dev
```
  Kết quả có `n_verified`, `n_present_unverified` (file có đủ nhưng chưa import qua gói) và `n_missing`. Output đã có sẵn có thể dùng trực tiếp: `lora train` và `concepts` chỉ đọc 4 file.
- **Sinh cho bệnh nhân thiếu (v0.4.0):**
```bash
# trên máy có 2 x 80 GB GPU (env infer); --import đưa kết quả qua bước import có kiểm tra
leap teacher generate --dataset forge --pids $PID --tensor-parallel 2 --import
# không có GPU lớn tại chỗ: các vòng export -> offload run -> offload import, lặp lại tới khi n_pending = 0
leap teacher generate --dataset forge --pids $PID --export
leap offload run --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_map_step1 --tensor-parallel 2 --max-model-len 131072
leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_map_step1
leap teacher generate --dataset forge --pids $PID --export --import
# Chat/DS: --split mặc định là 'all'
leap teacher generate --dataset chat --pids $PID --tensor-parallel 2 --import
```
  Chạy lại sẽ tiếp tục từ cache sinh văn bản (khoá = sha256 prompt + model + revision + decoding gồm seed); bệnh nhân đã có `done.json` được bỏ qua (trừ khi `--force`). Cách cũ vẫn dùng được:
```bash
leap teacher export --dataset forge --pids $PID --out $LEAP_DATA_ROOT/exchange/teacher_batch1
leap teacher import --dataset forge --src /path/to/teacher_outputs
```
- **Kiểm tra khi import:** đủ 4 file; mọi policy trỏ tới entity có thật; summary không rỗng. Sau đó gói ghi `TEACHER_META.json` (snapshot hash, teacher hash).
- **Trạng thái (v0.4.0):** `teacher generate` đã chạy thật trên 1 bệnh nhân Forge dev (Modal, 2 × A100-80GB, 288 s; chạy lại 0 lượt gọi mới) và vòng export đầu tiên; luồng export → offload → import kiểm thử đầy đủ trên synthetic. Output khác bản đóng băng về nội dung (lấy mẫu T = 0,6) nhưng cùng cấu trúc (xem `VERIFICATION_REPORT.md`).
- **Có thể bỏ qua:** khi bệnh nhân đã có output teacher.

### 4.2 Dữ liệu huấn luyện và bộ lọc rò rỉ (tự động trong `lora train`)
- **Ví dụ huấn luyện.** Mỗi entity sinh một ví dụ cho mỗi biến thể (tên chuẩn, alias, question expression). Prompt là `build_policy_prompt_cap(summary, biến thể)`; target là JSON policy. Loss chỉ tính trên completion.
- **Train/val.** 15 % entity (seed `42-<pid>`) làm validation.
- **Bộ lọc rò rỉ** so với câu hỏi/đáp án benchmark của chính bệnh nhân đó, trên mọi split:
  - Phía input: loại ví dụ có biến thể trùng hẳn một câu hỏi, trùng một đáp án ≥ 3 từ, có trigram containment ≥ 0,8 (với `question_expression`), hoặc là chuỗi con ≥ 6 từ của một câu hỏi.
  - Phía target: bỏ keyword/trajectory trùng.
  - Trên 124 Forge dev: loại **74 / 135.744** ví dụ (38 bệnh nhân, đều trùng hoàn toàn) và bỏ **318 / 131.113** mục target.
  - Thông số nằm trong `teacher_overlap.*`; ngưỡng là cài đặt mở.
- **Xem tổng hợp mà không huấn luyện:**
```bash
leap check teacher-overlap --dataset forge
```
- **Tương thích:** adapter pilot/preflight cũ được train **trước** bộ lọc này và không có `tracecap_adapter.json` đúng chuẩn, nên **không dùng được** (xem `TRANSFER_LIST.md`).

---

## 5. Patient-specific LoRA (Qwen2.5-3B-Instruct)

**Công thức** (`lora.recipe`, cố định):

| Tham số | Giá trị |
|---|---|
| Mô hình gốc | Qwen2.5-3B-Instruct @aa8e7253 |
| LoRA | r 16, alpha 32, dropout 0,05; q/k/v/o/gate/up/down |
| Tối ưu | lr 2e-4, AdamW, warmup 3 %, linear |
| Batch | 4 × grad accumulation 2 |
| Khác | bf16, max_length 2048, seed 42, gradient checkpointing |

- **Ngân sách:** `lora.budget.rule = epochs` (3 epoch đầy đủ, không giới hạn bước; đây là cài đặt mở). Tùy chọn khác: `tokens` (cần `lora.budget.token_cap`) và `legacy_step_cap` (chỉ để audit).
- **Checkpoint:** mỗi 50 bước tại `adapters/<ds>/<split>/<pid>/_checkpoints/`.

### 5.1 Huấn luyện
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids $PID
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset chat --split all --pids <PID>
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset ds --split all --pids <PID>
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids-file my_pids.txt
N=8; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=$N -- lora train --dataset forge --split dev
```
- Chat/DS cần output teacher; hiện chỉ Forge dev có sẵn.
- **Output:** `adapters/<ds>/<split>/<pid>/{adapter_model.safetensors, adapter_config.json, tracecap_adapter.json}`.
- **Kiểm tra hoàn thành:** trong JSON stdout (và `tracecap_adapter.json → training`):
  - `status: complete`;
  - `completed_epochs` ≈ `budget.planned_epochs` (3,0);
  - `optimizer_updates` so với `budget.max_steps`; HF có thể kém 1 bước do bước accumulation cuối chưa đủ.

  Lỗi off-by-one khi resume (185/186 bước bị coi là bị ngắt nên không lưu adapter) **đã sửa**: nay một lượt chạy là hoàn thành khi vòng train tự kết thúc mà không bị callback ngắt.
- **Resume:** submit lại cùng lệnh; checkpoint mới nhất được dùng tự động (`resumed_from: checkpoint-…`).
- **Bỏ qua:** adapter đã kiểm chứng sẽ báo `skipped_verified`. Muốn train lại thì thêm `--force`.
- **Checkpoint hỏng:** nếu resume báo lỗi đọc checkpoint, xóa `adapters/<ds>/<split>/<pid>/_checkpoints/checkpoint-*` mới nhất rồi chạy lại. Có thể mất tối đa 50 bước.
- **Bộ nhớ:**

| Bệnh nhân | Allocated / reserved |
|---|---|
| Ngắn, 11 example | 10,8 / 16,2 GiB |
| 491 example | 17,5 / 21,7 GiB (sát 24 GB) |

  Nếu bị OOM trên shard: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` trước khi submit (biến được truyền qua `--export=ALL`). Không đổi công thức mà không ghi lại.
- **Thời gian (A10G):** 11 example → 14 s; 491 example → 832 s cho 3 epoch. Hai số này **không** dùng để ước tính bệnh nhân lớn (preflight đo khoảng 2.700 s mỗi 300 bước ở nhóm top-decile).

### 5.2 Kiểm tra và nạp adapter
```bash
leap lora verify --dataset forge --split dev --pid $PID
leap lora verify --dataset forge --split dev --pid $PID --adapter-pid $OTHER_PID   # phải bị từ chối, exit 2
```
`policies --arm patient_lora` tự nạp đúng adapter của từng bệnh nhân và từ chối mọi sai lệch (§6).

### 5.3 Dung lượng: KHÔNG vừa quota
- Một adapter fp32 (chỉ trọng số adapter) = 119,8 MB, nên khoảng 1.866 adapter ≈ 223,5 GB > 100 GB; bf16 khoảng 112 GB, vẫn vượt. Xem ước tính bằng:
```bash
leap lora storage --dataset forge
```
- **Cách làm mà mã hiện hỗ trợ:**
  - Chạy theo lô bệnh nhân: `lora train` → `policies --arm patient_lora` cho đúng lô đó → chuyển thư mục `adapters/<ds>/<split>/<pid>/` ra kho khác (hoặc xóa).
  - Policy đã sinh được lưu và có cache, nên chạy lại `policies` sẽ không đụng tới câu hỏi đã xong.
  - Retrieval chỉ đọc file policy, không cần adapter.
  - Có thể dùng thêm `--set lora.adapter_save_dtype=bfloat16` (cài đặt mở; phải dùng nhất quán).
- **Chưa có** lệnh tự xóa adapter. Thao tác này làm thủ công và nên ghi lại.

### 5.4 Shared LoRA (cross-fitting 2-fold, theo bệnh nhân): CHƯA kiểm thử trên GPU
```bash
leap lora folds --dataset forge --split dev --out $LEAP_DATA_ROOT/runs/folds.json
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train-shared --dataset forge --folds $LEAP_DATA_ROOT/runs/folds.json --fold 0
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train-shared --dataset forge --folds $LEAP_DATA_ROOT/runs/folds.json --fold 1
```
- Fold k train trên bệnh nhân của fold còn lại, trừ 15 % bệnh nhân validation (early stopping, đánh giá mỗi 100 bước, patience 3), và chỉ áp dụng cho bệnh nhân của fold k.
- Số example/token/bước được ghi trong metadata. **Không** được khẳng định ngân sách tương đương patient LoRA chỉ dựa vào số epoch.
- Ước tính khoảng $38–54 (A10G) và hơn 24 giờ mỗi job, nên dựa vào checkpoint/resume.
- Hàng Bảng 3 do `tables.table3_include_shared_lora` điều khiển: `conditional` hiện MISSING cho đến khi có kết quả.

---

## 6. Sinh policy và Query2doc

### 6.1 Concepts (một lần cho mỗi câu, mô hình gốc, không adapter)
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- concepts --run dev1 --dataset forge --split dev
```
- **Output:** `runs/dev1/forge/policy/concepts.jsonl` (`kept[]` ≤ 5 concept, đã loại trùng sau chuẩn hóa). Cần `teacher/<ds>/<pid>/summary.json`; nếu thiếu, câu đó có `status: no_teacher_summary`.

### 6.2 Policies
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- policies --run dev1 --dataset forge --split dev --arm base_policy
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- policies --run dev1 --dataset forge --split dev --arm patient_lora
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- policies --run dev1 --dataset forge --split dev --arm shared_lora --folds $LEAP_DATA_ROOT/runs/folds.json
leap policies --run try --dataset forge --qids syn_forge_900001_0 --arm base_policy --synthetic   # thử nhanh trên fixtures (sau `synthetic make` + `concepts`)
```
- **Prompt và decoding:** prompt policy là `build_policy_prompt_cap`, ChatML giống hệt chat template của Qwen (đã kiểm chứng byte-identical). Decoding greedy, tối đa 320 token mới.
- **Grounding:** chỉ giữ keyword xuất hiện nguyên văn (sau chuẩn hóa) trong hồ sơ của chính bệnh nhân. Policy hợp lệ khi parse được và còn ≥ 1 keyword.
- **Đếm tách biệt trong `search_log`:**
  - concept-only cho ra *intended concept searches*;
  - policy hợp lệ cho ra *policy searches*;
  - policy hỏng thì tìm bằng tên concept: *policy-fallback concept searches*;
  - không còn search entity nào thì dùng câu hỏi một mình (`no_entity_search`).
- **Chọn adapter:** `patient_lora` chỉ nạp adapter có metadata khớp pid/split/snapshot/teacher/base revision; nếu không, báo `AdapterMismatchError`. `shared_lora` từ chối nếu bệnh nhân nằm trong train/val của adapter đó.
- **Output:** `policy/policies_<arm>.jsonl`; mỗi concept có `keywords_kept`, `n_keywords_dropped`, `valid` và `raw_text`. Thiếu adapter thì câu đó có `status: adapter_missing`, và retrieval sau đó báo `MISSING_INPUT`.
- **Cache:** theo `inputs_sha256` (concepts + sha adapter + sha summary); chạy lại sẽ bỏ qua câu đã xong.

### 6.3 Query2doc
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- q2d --run dev1 --dataset forge --split dev
```
- **Prompt:** `query2doc.variant` (cài đặt MỞ). Mặc định `v1_chat_fewshot` (instruction làm system, 4 demo MS-MARCO seed 42 dạng lượt chat); phương án còn lại là `v3_no_default_system`.
- **Decoding:** greedy, tối đa 128 token, dừng ở `"\nQuery:"`/`<|im_end|>`.
- **Fallback:** output không dùng được (`meta_refusal`, `echo_*`, `empty`, `degenerate_repetition`) thì dùng câu hỏi gốc. Vẫn được tính điểm và được ghi lại (`fallback`, `fallback_reason`); JSON stdout có `fallback_rate`. Bộ phân loại từ chối đã được mở rộng ("without access…", "impossible to provide…").
- **Kết quả kiểm tra trên 2 câu prompt-selection:** cả V1 lẫn V3 đều từ chối. Phải quyết định trên tập lớn hơn (chỉ dùng câu prompt-selection) trước khi đóng băng.
- **Cache:** theo `prompt_sha256`. Đổi variant với cùng tên run thì báo `StaleCacheError`; hãy dùng `--run` mới.

---

## 6b. Lệnh mới của v0.4.0 (tóm tắt)
- **Cài dữ liệu một lệnh:** `data setup` = verify-archive → install-archive → validate --strict → check-ready (thêm `--strict` để báo lỗi khi chưa sẵn sàng).
```bash
leap data setup --dataset forge --archive $ARCHIVES/forge_core.tar.gz
```
- **Kiểm tra dựng lại chỉ mục:** `index build` dựng lại BM25 hoặc embedding MedCPT từ `chunks.jsonl` có sẵn (không chia chunk lại) và chỉ ghi đè khi có `--force --label`.
```bash
leap index build --dataset ds --retriever bm25
```
- **Kế hoạch đầy đủ:** `plan --full` liệt kê 78 + 48 + 5 điều kiện, lệnh chính xác, phụ thuộc và trạng thái; `COMMAND_GUIDE.md` là bản in sẵn cho cả 3 dataset.
```bash
leap plan --run dev1 --full --format commands
```
- **Một run = một split + một cấu hình khoa học** (`RUN_META.json`): đổi `--split` hoặc `--set` trong cùng run bị từ chối; hãy dùng tên run mới.
- **Shard an toàn:** với `--shard I/N` (hoặc `auto` trong Slurm array) mỗi shard ghi file riêng `<file>.shard<I>of<N>.jsonl`; mọi bước đọc gộp theo qid. Chạy lại một tập con `--pids` không xoá kết quả của bệnh nhân khác.
- **Tham số:** `PARAMETER_MATRIX.md` phân loại mọi tham số (CLI, manifest, profile, hardcoded, ...).

## 7. Retrieval

**Cấu hình chung:**
- Hybrid = 0,5·minmax(BM25) + 0,5·minmax(MedCPT).
- Weighted RRF k = 60: kênh câu hỏi có trọng số 1, các kênh entity chia đều tổng trọng số 1, tối đa 5 entity.
- Tie theo store row.
- Lưu **toàn bộ** xếp hạng của bệnh nhân (không chỉ top-5).
- Cap của MedCPT query encoder: `retrieval.query_encoder_max_tokens` (mở; 64 so với 192), áp dụng cho mọi hệ.
- Query BM25 = câu hỏi ×5 + pseudo-document. Query dense = câu hỏi [+ history Chat] + `" [SEP] "` + pseudo-document.

| Retriever | Môi trường | Embedding cần có |
|---|---|---|
| `bm25` | core | không |
| `medcpt`, `hybrid` | infer | `emb.npy` (có sẵn trong bundle) |
| `nv_embed` | embed442 | `emb_nv_embed.npy` (§2.4) |

**Lệnh cho mỗi dataset** (thay `forge` bằng `chat` hoặc `ds`):
```bash
slurm/submit.sh cpu -- retrieve --run dev1 --dataset forge --system original --retriever bm25 --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --system original --retriever medcpt --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --system original --retriever hybrid --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- retrieve --run dev1 --dataset forge --system original --retriever nv_embed --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --system query2doc --retriever hybrid --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --system trace_cap --retriever hybrid --temporal both --score
```
- Lặp lại cho `--system query2doc|trace_cap` × `--retriever bm25|medcpt|hybrid|nv_embed`.
- `query2doc` cần `q2d/expansions.jsonl`; `trace_cap` cần `concepts.jsonl` + `policies_patient_lora.jsonl`.
- **Output:**
  - `cache/<system>__<retriever>/<qid>.npz`;
  - `rankings/<system>__<retriever>__{off,on}.jsonl` (`chunk_ranking` đầy đủ, `chunk_units`, `unit_ranking`, `channels`, `search_log`, `mask_info`);
  - `scores/…`.
- **Gộp unit:** Chat = hạng của section là hạng chunk tốt nhất; DS = theo note.
- **Kiểm tra:**
  - JSON stdout có `n`, `n_scored`, `n_cached_reused`, `n_missing_inputs` (> 0 thì xem `detail` trong file ranking).
  - Thêm `--verify-direct` để kiểm chứng replay = chấm trực tiếp.
- **Dùng lại:** pseudo-document và policy được dùng chung cho mọi retriever; ranking Hybrid được dùng lại cho Bảng 2 và 3.

**Hệ đã công bố (chỉ native, không nhân hệ số thời gian):**
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- published --run dev1 --dataset forge --system dr_ehr_large --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- published --run dev1 --dataset forge --system hybrid_rag --score
```
- **DR.EHR-large:** dùng max_length 1.024. Đây là **điều chỉnh, không phải native** (model card ghi 512; 512 làm cụt 446/512 chunk DS). Record có trường `adaptation`.
- **Hybrid RAG:** BM25 top-2000 + Qwen3-Embedding-8B top-2000, gộp bằng RRF 60, rồi Reason-ModernColBERT rerank toàn bộ hợp. Chunk ngoài tập hợp được nối vào theo store row, nên **luôn khôi phục được toàn bộ xếp hạng**. Chunk phải được nhúng trước (`index embed --encoder qwen3`).
- **Trạng thái:** hai hệ này **chưa chạy trên dữ liệu thật** (chỉ synthetic với reranker giả lập).

---

## 8. Temporal boosting

**Quy tắc** (chi tiết trong `docs/TEMPORAL_RULES.md`):
- Cửa sổ thời gian lấy **chỉ từ câu hỏi hiện tại**; Chat không lấy history.
- Định dạng ngày theo dataset: `forge` dd/mm, `chat`/`ds` mm/dd (MIMIC, ngày bị dịch).
- `explicit_v1` (cài đặt mở; phương án còn lại là `legacy_preflight`):
  - `before` → < ngày bắt đầu; `after` → > ngày kết thúc;
  - `since`/`from` → ≥; `until`/`through` → ≤;
  - `between X and Y` → bao gồm cả hai đầu;
  - độ chính xác ngày/tháng/năm;
  - ngày kiểu slash không hợp lệ theo thứ tự dataset sẽ bị đảo và gắn cờ `slash_swapped`.
- Chunk không có ngày không bao giờ khớp. Câu không có ràng buộc thời gian thì mask không hoạt động, nên ON = OFF.
- ON: nhân **1,5** (cố định) một lần vào điểm kênh của các chunk khớp, **trước** khi sắp xếp từng kênh và trước fusion. Chunk không khớp giữ nguyên.
- Văn bản sinh ra (pseudo-document, policy, câu trả lời) không bao giờ vào parser.

**Lệnh:**
```bash
leap retrieve --run dev1 --dataset forge --system trace_cap --retriever hybrid --temporal off
leap retrieve --run dev1 --dataset forge --system trace_cap --retriever hybrid --temporal on
leap retrieve --run dev1 --dataset forge --system trace_cap --retriever hybrid --temporal both --verify-direct
```
- **Replay:** chấm điểm một lần (cache điểm thành phần **trước boost**), rồi xếp hạng từng trạng thái từ cache. Chạy `--temporal on` sau khi đã có OFF chỉ là replay trên CPU (`n_cached_reused`), không sinh lại policy, không train lại.
- **So sánh xếp hạng:** mỗi record ON có `top5_vs_off`: số unit vào/ra top-5 và trong đó bao nhiêu unit thuộc mask.
- **Thay đổi bằng chứng/prompt:** `read` ghi `prompt_sha256` cho từng câu. Cặp ON/OFF đóng gói ra cùng prompt sẽ dùng chung một lần gọi mô hình (thấy trong `n_reused`).
- **Phân biệt với điều kiện bắt buộc:** boost chỉ đổi thứ hạng. Information cutoff (`cutoff` của câu hỏi) luôn loại chunk ở **cả hai** trạng thái. Hiện không dataset nào có cutoff theo câu hỏi (mỗi bệnh nhân một snapshot).
- **Kiểm tra trên dữ liệu thật** (đã làm): mask hoạt động ở Forge dev 1.124/1.420, Chat 2.435/8.036, DS 54/478 (`explicit_v1`).

---

## 9. Sinh câu trả lời

**Cấu hình** (`readers.*`, cố định):
- Greedy, 256 token mới, `max_model_len` 8.192.
- Bằng chứng:
  - Forge/Chat: chunk tốt nhất của mỗi unit trong 5 unit khác nhau đứng đầu;
  - DS: tối đa 5 chunk (có thể cùng một note).
- Trần 3.500 token reader, **tính cả header ngày và nhãn unit**. Đóng gói theo thứ hạng, cắt bớt passage cuối, rồi sắp lại theo thời gian (header `[S<i> | date: YYYY-MM-DD | <unit>]`).
- Chat: history là các câu content trước đó; các lựa chọn chỉ đưa cho reader.
- Gold evidence: đơn vị được chú thích, theo thời gian, cùng trần 3.500; `gold_truncated` được ghi lại.

| Điều kiện | Tham số |
|---|---|
| No retrieval | `--cond none` |
| Gold evidence | `--cond gold` |
| Original / Query2doc / LEAP | `--cond retrieved --system original\|query2doc\|trace_cap --state off\|on` (ranking Hybrid) |

### 9.1 Reader 7B (chạy trên shard)
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read --run dev1 --dataset forge --reader reader_7b --cond none
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read --run dev1 --dataset forge --reader reader_7b --cond gold
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read --run dev1 --dataset forge --reader reader_7b --cond retrieved --system trace_cap --state off
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read --run dev1 --dataset forge --reader reader_7b --cond retrieved --system trace_cap --state on
```
- **Output:** `qa/reader_7b/<tag>.{prompts_meta,answers}.jsonl`, với `<tag>` là `none`, `gold` hoặc `<system>__hybrid__<state>`. Với Chat, `.scored.jsonl` được tạo luôn.
- **Kiểm tra:** `n_missing = 0`; `max_prompt_tokens` < 8.192 − 256. Nếu prompt vượt thì lệnh dừng với `prompts exceed max_model_len`.

### 9.2 Trích xuất câu trả lời
- Open answer: ưu tiên dòng `FINAL ANSWER: …`; nếu không có thì dùng toàn bộ câu trả lời không rỗng (`readers.answer_line_patterns`).
- Chuẩn hóa kiểu SQuAD cho Token-F1.
- Chat: một chữ cái A–E; thiếu, sai hoặc mơ hồ thì tính là **sai**, và tỉ lệ invalid được báo (`invalid`).
- Kiểm tra trên output đã lưu:
```bash
leap check answer-extraction --file /path/to/answers.jsonl
```

### 9.3 Judge (Forge/DS): Prometheus-2-8x7B, KHÔNG vừa shard → export/import
```bash
leap judge --run dev1 --dataset forge --reader reader_7b --tag trace_cap__hybrid__off --export
```
- Prompt judge gồm system + rubric + câu hỏi + câu trả lời đã trích + đáp án tham chiếu (giao thức đóng băng). Seed = `input_hash`. Điểm ≥ 4 là Correct. Parse lấy `[RESULT] n` cuối cùng, thử lại một lần, vẫn không có thì tính là không đúng.
- Sau khi import kết quả (§9.4), chạy lại đúng lệnh trên để tạo `.judge.jsonl` và `.scored.jsonl`.

### 9.4 Reader 32B và judge: export → chạy nơi khác → import (có kiểm hash)
`read`/`judge --export` không nạp trọng số mô hình, nhưng cần **tokenizer** của reader/judge để đóng gói và render prompt. Vì vậy hãy chạy trong môi trường `infer` (`source $LEAP_DATA_ROOT/envs/infer/bin/activate`), sau khi đã tải tokenizer bằng `models download`. Thêm `--synthetic` để thử đường export/import trên fixtures với tokenizer giả lập.
```bash
leap read --run dev1 --dataset forge --reader reader_32b --cond none --export
# → exchange/read_forge_reader_32b_none/{jobs.jsonl, EXPORT.json}
# Trên máy ≥ 2×80 GB, cùng gói, môi trường infer:
leap offload run --batch-dir /path/to/read_forge_reader_32b_none --tensor-parallel 2 --max-model-len 8192
# Mang results.jsonl về UIT:
leap offload verify --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_none
leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_none
leap read --run dev1 --dataset forge --reader reader_32b --cond none --export
```
- Lần chạy cuối đọc từ cache và ghi `answers.jsonl`; `n_missing` phải bằng 0.
- `offload import` từ chối nếu `jobs.jsonl` bị sửa, sai hash prompt, sai mô hình/revision, hoặc có job thiếu/trùng.
- **Trạng thái:** chỉ kiểm thử trên synthetic; `offload run` chưa từng chạy với mô hình thật.
- **An toàn khi dùng lại:** câu trả lời chỉ được dùng lại khi prompt (đã serialize), revision mô hình và decoding trùng hệt (khóa `gen_key`). Judge chỉ dùng lại khi toàn bộ prompt judge, revision và decoding (kể cả seed) trùng hệt. Không bao giờ sửa câu trả lời hay điểm judge.

---

## 10. Metric và thống kê

Mọi metric đều tính lại được từ ranking và prediction đã lưu, **không cần chạy lại suy luận**:
- `leap score` tính lại retrieval;
- `leap qa-score` tính lại QA.

Đã kiểm chứng: metric Forge dev Hybrid OFF/ON đã lưu của pilot (6 trạng thái × 1.420 câu) được tính lại khớp tuyệt đối, sai khác ≤ 1e-9 trên từng câu.

| Metric | Công thức | Hàm / file | Input | Output |
|---|---|---|---|---|
| Recall@5 (Forge visit, Chat section) | \|G ∩ top5\| / \|G\| trên danh sách unit đã gộp | `metrics.unit_metrics` | `rankings/*.jsonl`, `questions.jsonl` | `scores/*.jsonl` → `recall@5` |
| Complete@5 | 1 nếu G ⊆ top5 | như trên | như trên | `complete@5` |
| MRR (toàn bộ xếp hạng) | 1 / hạng của unit gold đầu tiên | như trên | như trên | `mrr` |
| DS Hit@1, MRR | xếp hạng chỉ trên các note đủ điều kiện; cần ≥ 2 note và source đã kiểm chứng | `metrics.note_metrics` | như trên | `hit@1`, `mrr` |
| DS random | Hit@1 = 1/N; RR = (1 + 1/2 + … + 1/N)/N | `metrics.random_reference` | số note | (tham chiếu) |
| DS earliest-note | note cũ nhất xếp đầu, tie theo note id | `metrics.earliest_note_ranking` | ngày note | (tham chiếu) |
| Token-F1 | F1 token sau chuẩn hóa SQuAD | `readers.token_f1` | `answers.jsonl` | `scored.jsonl → token_f1` |
| Correct % (Forge/DS) | judge ≥ 4; parse lỗi tính là sai | `qa.correct_from_score` | `judge.jsonl` | `scored.jsonl → correct` |
| Chat MCQ accuracy | chữ cái đúng; invalid tính là sai | `readers.score_mcq` | `answers.jsonl` | `scored.jsonl → correct, invalid` |

**Ví dụ số:**
- Retrieval: 3 unit gold, trúng ở hạng 2 và 4 → R@5 = 2/3, C@5 = 0, RR = 0,5.
- Token-F1: dự đoán "The Aspirin." với tham chiếu "aspirin" → 1,0.
- DS random: với N = 2 thì Hit@1 = 0,5 và RR = 0,75.
```bash
leap check metrics-example
```

**Mẫu số và loại trừ:**
- Forge: mọi câu có gold, kể cả |G| > 5 (cờ `structurally_limited`).
- Chat: chỉ câu single/multi.
- DS ranking: chỉ câu đủ điều kiện (332).
- QA: mọi câu `qa_eligible`.
- Câu thiếu output có `status: MISSING`, không bao giờ tính là 0.

**Thống kê** (`leap stats --run <RUN>`):
- Ghép cặp theo câu hỏi (các câu `ok` chung; `n_not_paired` được báo).
- Bootstrap theo **bệnh nhân**: 10.000 lần, seed 42, khoảng 95 % percentile.
- Sign-flip hai phía theo bệnh nhân: 10.000 lần, seed 42.
- Holm trong từng họ:
  - `primary`: Forge Hybrid OFF R@5, LEAP so với Original và so với Query2doc;
  - `temporal_secondary`: LEAP ON so với OFF, cho R@5 và Correct % của từng reader.
- **Output:** `runs/<RUN>/tables/stats.json`. Thiếu input thì ghi `MISSING (family incomplete)`.
```bash
slurm/submit.sh cpu -- score --run dev1 --dataset forge
slurm/submit.sh cpu -- qa-score --run dev1 --dataset forge --reader reader_7b --tag trace_cap__hybrid__off
slurm/submit.sh cpu -- stats --run dev1
```

---

## 11. Tái lập từng bảng

Xem toàn bộ ma trận cùng trạng thái hiện có/MISSING và lệnh tương ứng bằng `leap plan --run <RUN>`. Thêm `--full` để xem mọi điều kiện, `--datasets forge` hoặc `--tables table1` để lọc.

**Quy mô:**

| Bảng | Điều kiện | Số lượng |
|---|---|---|
| Bảng 1 | 26 điều kiện xếp hạng mỗi dataset | 78 tổng; 42 lượt chấm điểm thật + 36 replay CPU |
| Bảng 2 | 16 điều kiện mỗi dataset | 48 |
| Bảng 3 | 5 hàng Forge | 5 |

### 11.1 Bảng 1 (14 hàng × 3 dataset)
| Hàng | Retriever | Mô hình / cấu hình | Temporal | Artefact cần có | Lệnh (mỗi `--dataset forge\|chat\|ds`) | File kết quả | Metric |
|---|---|---|---|---|---|---|---|
| DR.EHR-large | dense native | THUMedInfo/DR.EHR-large @daf56526, 1.024 token (điều chỉnh) | native | `emb_dr_ehr.npy` | `published --system dr_ehr_large --score` | `scores/dr_ehr_large__native__native.jsonl` | Forge/Chat R@5, C@5, MRR; DS H@1, MRR |
| Hybrid RAG | BM25 + Qwen3-8B → RRF → ColBERT | revisions trong manifest | native | `emb_qwen3.npy` | `published --system hybrid_rag --score` | `scores/hybrid_rag__native__native.jsonl` | như trên |
| BM25 / MedCPT / Hybrid / NV-Embed-v2 | R | câu hỏi gốc (+ history Chat) | ON (OFF) | bundle (+ `emb_nv_embed.npy`) | `retrieve --system original --retriever R --temporal both --score` | `scores/original__R__{on,off}.jsonl` | như trên |
| Query2doc + R | R | Qwen2.5-3B, `query2doc.variant` | ON (OFF) | `q2d/expansions.jsonl` | `q2d`; `retrieve --system query2doc --retriever R --temporal both --score` | `scores/query2doc__R__*.jsonl` | như trên |
| LEAP + R | R | patient LoRA Qwen2.5-3B | ON (OFF) | teacher, adapter, `concepts.jsonl`, `policies_patient_lora.jsonl` | `concepts`; `lora train`; `policies --arm patient_lora`; `retrieve --system trace_cap --retriever R --temporal both --score` | `scores/trace_cap__R__*.jsonl` | như trên |

**Dùng lại:** một pseudo-document cho cả 4 retriever, một bộ policy cho cả 4 retriever, và ON luôn được replay từ cache.

### 11.2 Bảng 2 (2 reader × 5 điều kiện × 3 dataset; ON (OFF) cho 3 phương pháp truy hồi)
| Hàng | Lệnh | Artefact cần có | File kết quả | Metric |
|---|---|---|---|---|
| 7B / 32B, No retrieval | `read --reader R --cond none` (+ `judge --tag none` cho Forge/DS) | `questions.jsonl` | `qa/R/none.scored.jsonl` | Forge/DS Correct %; Chat Acc. % |
| 7B / 32B, Hybrid Original, Query2doc, LEAP | `read --reader R --cond retrieved --system S --state off\|on` (+ `judge --tag S__hybrid__<state>`) | `rankings/S__hybrid__<state>.jsonl` | `qa/R/S__hybrid__<state>.scored.jsonl` | như trên |
| 7B / 32B, Gold evidence | `read --reader R --cond gold` (+ `judge --tag gold`) | `gold_units` | `qa/R/gold.scored.jsonl` | như trên |

- Reader 32B và judge chạy qua export/import (§9.4).
- Bằng chứng được dùng chung giữa hai reader; độ vừa được kiểm tra bằng tokenizer của từng reader (`fits`).

### 11.3 Bảng 3 (Forge, Hybrid, OFF, không cần reader)
| Hàng | Lệnh | Ghi chú |
|---|---|---|
| Original | dùng lại Bảng 1 (`original__hybrid__off`) | 1 search |
| Concept-only | `retrieve --dataset forge --system concept_only --retriever hybrid --temporal off --score` | cần `concepts.jsonl` |
| Base Policy | `policies --arm base_policy`; `retrieve --system base_policy --retriever hybrid --temporal off --score` | |
| Shared LoRA (nếu hợp lệ) | §5.4; `policies --arm shared_lora --folds …`; `retrieve --system shared_lora --retriever hybrid --temporal off --score` | `tables.table3_include_shared_lora` |
| Patient LoRA | dùng lại Bảng 1 (`trace_cap__hybrid__off`) | |

Kiểm tra độ khớp giữa các arm (cùng thứ tự concept, số slot, trọng số, độ sâu) và đếm search:
```bash
leap check table3-arm-matching --run dev1
```

### 11.4 Tổng hợp và xuất
```bash
slurm/submit.sh cpu -- tables --run dev1
leap tables --run dev1 --tables table1,table3 --out $LEAP_DATA_ROOT/runs/dev1/tables_subset
```
- **Output:** `runs/<RUN>/tables/tables.md` (ô dạng "ON (OFF)") và `table1.csv`, `table2.csv`, `table3.csv` (dạng dài, có n, n_patients, n_missing).
- **Ký hiệu trong ô:** `MISSING` = chưa chạy (không bao giờ là 0); `*` = thiếu một phần câu hỏi.

---

## 12. Slurm

**Mẫu có sẵn** (`slurm/`):

| File | Tài nguyên | Dùng cho |
|---|---|---|
| `gpu_stage.sbatch` | `--gres=shard:1 --cpus-per-task=8 --mem=16G --time=72:00:00` | một stage GPU |
| `gpu_array.sbatch` | như trên, thêm `--shard auto` | chia theo bệnh nhân, cần `LEAP_NUM_SHARDS` |
| `cpu_stage.sbatch` | 4 CPU / 8 GB / 24 h | stage CPU |

- `submit.sh` tạo thư mục log **trước khi** `sbatch` rồi submit từ đó; log nằm ở `$DATA_ROOT/slurm_logs/<job>-<id>.out/.err`.
- `run_local.sh` chạy cùng lệnh mà không qua Slurm (dùng trong `srun --pty`).
- Biến `LEAP_ENV` chọn môi trường: `core`, `infer`, `train` hoặc `embed442`.

```bash
# phiên tương tác
srun --gres=shard:1 --cpus-per-task=4 --mem=8G --time=02:00:00 --pty bash
LEAP_ENV=infer slurm/run_local.sh doctor
# sbatch một stage
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --system original --retriever hybrid --temporal both --score
# thử yêu cầu tài nguyên mà không xếp hàng
DRY=1 slurm/submit.sh gpu -- doctor
# array có giới hạn: 8 phần, tối đa 2 chạy cùng lúc
N=8; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=$N -- lora train --dataset forge --split dev
# phụ thuộc: chỉ sinh policy sau khi train xong
J=$(slurm/submit.sh gpu --parsable --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids-file batch1.txt)
slurm/submit.sh gpu --dependency=afterok:$J --export=ALL,LEAP_ENV=infer -- policies --run dev1 --dataset forge --arm patient_lora --pids-file batch1.txt
```

**Lô adapter tuần tự** (để giữ quota, §5.3): lặp các file `batchK.txt` theo chuỗi train → policies (`afterok`) → chuyển adapter của lô ra kho khác.

**Theo dõi:**

| Việc | Lệnh |
|---|---|
| Danh sách job | `squeue -u $USER` |
| Bộ nhớ/CPU khi đang chạy | `sstat -j <JOBID> --format=JobID,MaxRSS,AveCPU` |
| GPU (trong srun) | `nvidia-smi` |
| Sau khi chạy | `sacct -j <JOBID> --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode`; `seff <JOBID>` |
| Hủy một job | `scancel <JOBID>`; hủy một task của array: `scancel <JOBID>_<TASK>` |

**Giới hạn 72 giờ:** mọi stage resume được. Job bị dừng thì submit lại đúng lệnh: kết quả đã kiểm chứng bị bỏ qua, LoRA tiếp tục từ checkpoint. Việc dài nên chia theo `--shard`, `--pids-file` hoặc array.

**Đổi tài nguyên mà không đổi khoa học:**
- Truyền tham số sbatch trước `--`, ví dụ `slurm/submit.sh gpu --mem=12G --time=24:00:00 -- …` (tham số dòng lệnh ghi đè `#SBATCH`).
- Ngân sách bộ nhớ GPU (GiB, 2^30 byte): `resources.gpu_budget_gib` trong `configs/machine_uit_24gb.yaml` / `machine_uit_48gb.yaml` / `machine_large_gpu.yaml`; torch memory fraction và vLLM `gpu_memory_utilization` đều suy ra từ cùng giá trị này.
- Các khóa `resources.cpus_per_task`, `time_limit` và `slurm.*` trong profile chỉ để tài liệu (không được đọc); `resources.ram_budget_gib` chỉ dùng để so sánh RSS đo được.
- **Không** đổi `configs/research_manifest.yaml` để cho vừa tài nguyên.

---

## 13. Xử lý sự cố

| Triệu chứng | Chẩn đoán | Cách xử lý an toàn |
|---|---|---|
| `CUDA out of memory` / mã thoát 3 | `nvidia-smi` trong srun; `doctor.json → gpu.torch.free_gib`; `leap doctor --gpu-test` | dùng profile lớn hơn được nêu trong thông báo (`configs/machine_uit_48gb.yaml`, `machine_large_gpu.yaml`); LoRA: chạy lại CÙNG lệnh với `configs/machine_uit_48gb.yaml` (tiếp tục từ checkpoint, cùng công thức 4 x 2); không bao giờ giảm công thức/ngữ cảnh; không bật quantization |
| Job bị kill vì RAM | `sacct … MaxRSS`, `seff`; State `OUT_OF_MEMORY` | `--mem` cao hơn (≤ 16G) hoặc chia nhỏ (`--shard`) |
| Hết dung lượng | `df -h $DATA_ROOT`, `quota -s`, `du -sh $DATA_ROOT/*` | xóa `tmp/`, `cache/uv`; chuyển adapter đã sinh policy ra kho khác (§5.3) |
| Lỗi import torch/vLLM, CUDA không khớp | `leap doctor` (phiên bản torch, CUDA, driver) | dùng đúng môi trường (`LEAP_ENV`); tạo lại bằng `scripts/setup_uit.sh <env>`; không cài gói vào môi trường dùng chung |
| `machine profile path '…' is not set` | biến môi trường chưa đặt | `export LEAP_PROJECT_ROOT=… LEAP_DATA_ROOT=…` |
| `bundle not found`, `questions file missing` | sai cây thư mục | đặt đúng như §2.0; chạy `data import` |
| `requested patient IDs are not in dataset` (exit 2) | ID sai dataset/split | sửa danh sách; kiểm tra `--split` |
| Retrieval rỗng / `n_missing_inputs` > 0 | xem `status` và `detail` trong `rankings/*.jsonl` | chạy stage còn thiếu (`q2d`, `concepts`, `policies`) |
| `embeddings for nv_embed missing` | chưa nhúng | `index embed --encoder nv_embed` |
| `AdapterMismatchError … pid/snapshot/teacher` (exit 2) | adapter của bệnh nhân khác hoặc dữ liệu đã đổi | `lora verify`; train lại `--force` |
| `no verified adapter at …` | chưa train xong (có `training_progress.json`) | submit lại `lora train` (resume) |
| Huấn luyện bị ngắt | `training_progress.json`, `_checkpoints/` | submit lại; checkpoint hỏng thì xóa `checkpoint-*` mới nhất |
| Policy không hợp lệ nhiều | `policies_<arm>.jsonl → valid`, `n_keywords_dropped`; `leap decide` báo tỉ lệ fallback | kiểm tra teacher summary và adapter; không sửa tay output |
| Query2doc fallback cao | `q2d` stdout `fallback_rate`; `class` trong `expansions.jsonl` | đây là vấn đề mở (cả V1 lẫn V3 đều từ chối); đổi `query2doc.variant` bằng `--set` với `--run` mới |
| Lỗi phân tích ngày | `mask_info.resolutions[].how` trong ranking; `leap check date-parsing` | báo lại case (không có văn bản bệnh nhân) |
| `StaleCacheError` (exit 2) | đầu vào đã đổi so với cache | `--force` cho bước đó hoặc dùng `--run` mới |
| Bảng hiện `MISSING` | `leap plan --run <RUN>` | chạy các lệnh được liệt kê |
| Slurm `TIMEOUT` | `sacct` State `TIMEOUT` | submit lại (resume); chia nhỏ bằng array |

---

## 14. Tutorials

### A. Smoke test một bệnh nhân Forge, đầu-cuối
Trên dữ liệu thật: chọn một bệnh nhân Forge dev nhỏ từ `$DATA_ROOT/manifests/forge_split.json`. Lượt kiểm chứng đã dùng một bệnh nhân có 11 example LoRA.
```bash
PID=REPLACE_WITH_FORGE_DEV_PID
slurm/submit.sh cpu -- data validate --dataset forge --pids $PID
leap teacher status --dataset forge --pids $PID
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids $PID
leap lora verify --dataset forge --split dev --pid $PID
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- concepts --run smoke --dataset forge --pids $PID
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- policies --run smoke --dataset forge --pids $PID --arm patient_lora
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run smoke --dataset forge --pids $PID --system trace_cap --retriever hybrid --temporal both --verify-direct --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read --run smoke --dataset forge --pids $PID --reader reader_7b --cond retrieved --system trace_cap --state off
leap judge --run smoke --dataset forge --pids $PID --reader reader_7b --tag trace_cap__hybrid__off --export
leap tables --run smoke
```
- **Kiểm tra:**
  - `lora verify` in `"ok": true`;
  - `retrieve` có `direct_equal_replay.n_equal = n`;
  - `scores/trace_cap__hybrid__{off,on}.jsonl` tồn tại;
  - `tables.md` có giá trị ở hàng LEAP + Hybrid cột Forge, các hàng khác `MISSING`.
- Judge cần export/import (§9.4); cho tới lúc đó Correct % là `MISSING`.
- **Bản synthetic không cần GPU** (đã kiểm chứng từ archive sạch):
```bash
leap synthetic make
leap synthetic adapters
leap concepts --run tutA --dataset forge --pids 900001 --synthetic
leap policies --run tutA --dataset forge --pids 900001 --arm patient_lora --synthetic
leap retrieve --run tutA --dataset forge --pids 900001 --system trace_cap --retriever hybrid --temporal both --verify-direct --score --synthetic
leap read --run tutA --dataset forge --pids 900001 --reader reader_7b --cond retrieved --system trace_cap --state off --synthetic
leap judge --run tutA --dataset forge --pids 900001 --reader reader_7b --tag trace_cap__hybrid__off --synthetic
leap tables --run tutA
```

### B. Nghiên cứu Forge dev đã thống nhất
**Quy tắc:**
- Hybrid OFF là chính; ON là replay.
- Loại các bệnh nhân prompt-selection (`--exclude-prompt-selection`, còn 94 bệnh nhân).
- Các arm: Original, Query2doc, Concept-only, Base Policy, Shared LoRA (cross-fit, nếu hợp lệ), Patient LoRA.

**Thứ tự (mọi lệnh thêm `--split dev --exclude-prompt-selection`):**
```bash
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- q2d --run devstudy --dataset forge --split dev --exclude-prompt-selection
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- concepts --run devstudy --dataset forge --split dev --exclude-prompt-selection
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- policies --run devstudy --dataset forge --split dev --exclude-prompt-selection --arm base_policy
N=8; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=$N -- lora train --dataset forge --split dev --exclude-prompt-selection
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- policies --run devstudy --dataset forge --split dev --exclude-prompt-selection --arm patient_lora
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run devstudy --dataset forge --split dev --exclude-prompt-selection --system original --retriever hybrid --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run devstudy --dataset forge --split dev --exclude-prompt-selection --system query2doc --retriever hybrid --temporal both --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run devstudy --dataset forge --split dev --exclude-prompt-selection --system concept_only --retriever hybrid --temporal off --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run devstudy --dataset forge --split dev --exclude-prompt-selection --system base_policy --retriever hybrid --temporal off --score
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run devstudy --dataset forge --split dev --exclude-prompt-selection --system trace_cap --retriever hybrid --temporal both --score
leap stats --run devstudy
leap decide --run devstudy
```
- Shared LoRA: §5.4 trên các bệnh nhân dev đã lọc, rồi `retrieve --system shared_lora`.
- **Quy tắc GO/REVIEW/STOP** (`leap decide`, ngưỡng trong `evaluation.decision`):
  - **GO** khi đủ ba điều kiện: (1) **cả hai** so sánh chính (LEAP so với Original và so với Query2doc, Forge Hybrid OFF Recall@5) đạt ≥ +2,0 điểm phần trăm và có ý nghĩa sau hiệu chỉnh Holm; (2) tỉ lệ fallback Query2doc ≤ 20 %; (3) tỉ lệ fallback policy của patient LoRA ≤ 10 %.
  - **STOP** khi không so sánh chính nào dương.
  - **REVIEW** cho mọi trường hợp còn lại.
  - **MISSING** khi thiếu input; không bao giờ coi là đạt.
  - GO là quy tắc đã thống nhất; cách tách STOP/REVIEW là định nghĩa của gói (xem `CHANGELOG.md`).
- Với cấu hình hiện tại, Query2doc từ chối trên các câu đã kiểm tra. Hãy quyết định `query2doc.variant` (và cap 64/192) trước khi chạy nghiên cứu này.

### C. Tái lập đầy đủ mọi bảng
1. Thiết lập (§1).
2. Dữ liệu cả 3 dataset và embedding phụ (§2).
3. Đóng băng cài đặt mở: cập nhật `configs/research_manifest.yaml`, xóa khỏi `open_settings`, đặt `status: frozen`, rồi chạy `leap config validate`.
4. Teacher còn thiếu, qua export/import (§4).
5. Theo từng lô bệnh nhân: `lora train` → `concepts` → `policies --arm patient_lora` → chuyển adapter của lô ra kho khác (§5.3).
6. `q2d`; `retrieve` cho 12 hệ × 3 dataset với `--temporal both`; `published` × 2 × 3 (§7).
7. Reader 7B tại chỗ; reader 32B và judge qua export/import (§9).
8. `score`, `qa-score`, `tables`, `stats` (§10–11). Dùng `leap plan --run <RUN>` để thấy phần còn MISSING.

**Lưu trữ:** policy, ranking, cache và câu trả lời đều nhỏ, nên giữ lại. Adapter là phần lớn nhất. Cache điểm (`cache/`) chỉ cần nếu muốn replay lại ON/OFF.
