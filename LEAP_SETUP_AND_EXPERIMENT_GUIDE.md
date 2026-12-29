# LEAP — Hướng dẫn cài đặt trên UIT và chạy toàn bộ thí nghiệm (v0.5.0)

*LEAP Portable Package v0.5.0 (rename + UIT setup guide).* LEAP = **Learning Entity-Aware Policies** (tên cũ: TRACE-CAP).
Bài báo: *LEAP: Learning Entity-Aware Policies for Patient-Specific Retrieval from Clinical Records* (mục tiêu ACL 2027).

Tài liệu này hướng dẫn **từng bước**, từ lúc clone mã nguồn trên UIT tới lúc có đủ Bảng 1, 2, 3. Thuật ngữ kỹ thuật, lệnh,
tên file và khóa cấu hình giữ nguyên tiếng Anh. Tài liệu không chứa dữ liệu bệnh nhân hay ID thật: mọi chỗ cần ID đều
dùng `<PID>`, kèm lệnh để bạn tự liệt kê ID.

## Mục lục
- [0. Cách đọc tài liệu](#0-cách-đọc-tài-liệu)
- [1. Tổng quan: giai đoạn nào tạo ra bảng nào](#1-tổng-quan-giai-đoạn-nào-tạo-ra-bảng-nào)
- [2. Những file cần có trước khi bắt đầu](#2-những-file-cần-có-trước-khi-bắt-đầu)
- [3. Cây thư mục trên UIT (lấy từ mã nguồn)](#3-cây-thư-mục-trên-uit-lấy-từ-mã-nguồn)
- [4. Ngân sách dung lượng (HOME 20 GB, DATA 100 GB, DATA2)](#4-ngân-sách-dung-lượng-home-20-gb-data-100-gb-data2)
- [5. Quy tắc chung: profile, Slurm, chờ job, tiếp tục khi bị dừng](#5-quy-tắc-chung-profile-slurm-chờ-job-tiếp-tục-khi-bị-dừng)
- [Giai đoạn 1. Clone mã nguồn và cấu hình đường dẫn](#giai-đoạn-1-clone-mã-nguồn-và-cấu-hình-đường-dẫn)
- [Giai đoạn 2. Cài môi trường và kiểm tra GPU](#giai-đoạn-2-cài-môi-trường-và-kiểm-tra-gpu)
- [Giai đoạn 3. Chuyển file, kiểm tra và cài 4 archive riêng tư](#giai-đoạn-3-chuyển-file-kiểm-tra-và-cài-4-archive-riêng-tư)
- [Ví dụ hoàn chỉnh đầu tiên: một bệnh nhân Forge dev](#ví-dụ-hoàn-chỉnh-đầu-tiên-một-bệnh-nhân-forge-dev)
- [Giai đoạn 4. Kiểm tra dataset, câu hỏi, gold evidence, split](#giai-đoạn-4-kiểm-tra-dataset-câu-hỏi-gold-evidence-split)
- [Giai đoạn 5. Xây và kiểm tra index, embedding](#giai-đoạn-5-xây-và-kiểm-tra-index-embedding)
- [Giai đoạn 6. Teacher outputs: dùng lại hoặc sinh mới](#giai-đoạn-6-teacher-outputs-dùng-lại-hoặc-sinh-mới)
- [Giai đoạn 7. Huấn luyện và kiểm tra patient LoRA](#giai-đoạn-7-huấn-luyện-và-kiểm-tra-patient-lora)
- [Giai đoạn 8. Concepts, policies, Query2doc](#giai-đoạn-8-concepts-policies-query2doc)
- [Giai đoạn 9. Retrieval cho mọi hệ thống](#giai-đoạn-9-retrieval-cho-mọi-hệ-thống)
- [Giai đoạn 10. Reader và judge](#giai-đoạn-10-reader-và-judge)
- [Giai đoạn 11. Score, thống kê, Bảng 1–3](#giai-đoạn-11-score-thống-kê-bảng-13)
- [6. Danh sách kiểm tra mức độ sẵn sàng](#6-danh-sách-kiểm-tra-mức-độ-sẵn-sàng)
- [7. Xử lý sự cố](#7-xử-lý-sự-cố)

---

## 0. Cách đọc tài liệu

**Nhãn nơi chạy** — mỗi khối lệnh có một nhãn ngay phía trên:

| Nhãn | Ý nghĩa |
|---|---|
| [Windows local] | máy Windows của bạn (PowerShell, hoặc Git Bash / WSL cho `rsync`) |
| [UIT login node] | node đăng nhập UIT: 1 CPU / 2 GB RAM. Chỉ dùng cho lệnh nhẹ và để **gửi** job (`slurm/submit.sh`, `sbatch`) |
| [UIT Slurm job] | bên trong job Slurm (`srun ... --pty bash` hoặc nội dung một script `sbatch`) |
| [External GPU machine] | máy GPU lớn ngoài UIT (1 × 80 GB, 2 × 80 GB hoặc 141 GB) cho teacher, reader-32B, judge |

**Mức kiểm chứng** — mỗi khối lệnh có một dòng *Trạng thái*:

| Dấu | Ý nghĩa |
|---|---|
| **TESTED** | đã chạy thật với CLI `leap` v0.5.0 trên dữ liệu thật; bằng chứng ở `VERIFICATION_REPORT.md` (mục v0.5.0) hoặc ở các số đo v0.4.0 trên cùng mã nguồn (`GPU_FEASIBILITY.md`) |
| **DRY-RUN** | đã kiểm tra bằng argparse (doc linter `tests/test_docs.py` phân tích MỌI lệnh `leap` trong tài liệu này) và/hoặc chạy trên dữ liệu synthetic; chưa chạy trên dữ liệu thật ở quy mô này |
| **EXTERNAL-HARDWARE** | cần GPU lớn ngoài UIT; đã đo từng lệnh mẫu ở v0.4.0 (`GPU_FEASIBILITY.md`) nhưng chưa chạy toàn bộ |

Chưa có lệnh nào chạy trên chính UIT (GPU RTX PRO 6000 Blackwell, sm_120). Mức "TESTED" nghĩa là đã chạy trên GPU
Modal (A100) với **đúng ngân sách bộ nhớ** của profile `machine_uit_24gb` (22.0 GiB).

**Ba quy tắc an toàn**
1. Không bao giờ đưa dữ liệu bệnh nhân, ID bệnh nhân/câu hỏi, output sinh từ dữ liệu bệnh nhân hay adapter lên GitHub
   hoặc vào cây mã nguồn `~/LEAP`. Mọi thứ đó nằm trong `$LEAP_DATA_ROOT` (đã có trong `.gitignore`).
2. Gói không bao giờ tự xóa file của bạn. Mọi lệnh `rm` trong tài liệu này là do **bạn** quyết định chạy.
3. Không đổi khóa khoa học trong `configs/research_manifest.yaml` khi đang chạy một run; mọi thay đổi làm đổi science
   hash và lệnh sẽ từ chối ghi vào run cũ.

**Tên cũ vẫn chạy:** `trace-cap` = `leap`; `TRACECAP_DATA_ROOT` … = `LEAP_DATA_ROOT` … (nếu đặt cả hai mà khác nhau,
`LEAP_*` được dùng và có cảnh báo); `--system leap` = `--system trace_cap` (tên file vẫn là `trace_cap__*`, đây là
định danh cũ được giữ để các artifact đã có vẫn dùng được).

---

## 1. Tổng quan: giai đoạn nào tạo ra bảng nào

| Giai đoạn | Việc | Ở đâu | Cần cho |
|---|---|---|---|
| 1–3 | Cài đặt, chuyển và cài dữ liệu | UIT | mọi thứ |
| Ví dụ | 1 bệnh nhân Forge dev từ đầu tới cuối | UIT, 1 shard | làm quen, kiểm tra hệ thống |
| 4 | Kiểm tra dữ liệu | UIT CPU | mọi thứ |
| 5 | Index Chat theo section, embedding NV-Embed / DR.EHR / Qwen3 | UIT, 1 shard | Bảng 1 (Chat; hàng NV-Embed, DR.EHR, Hybrid RAG) |
| 6 | Teacher outputs | dùng lại (Forge dev) / máy GPU ngoài (phần còn lại) | LEAP, Bảng 3 |
| 7 | Patient LoRA, shared LoRA | UIT, 1–2 shard | LEAP, Bảng 3 |
| 8 | Concepts, policies, Query2doc | UIT, 1 shard | Bảng 1, 2, 3 |
| 9 | Retrieval (+ temporal OFF/ON) | UIT, 1 shard / CPU | Bảng 1, 3; đầu vào Bảng 2 |
| 10 | Reader-7B (UIT), reader-32B + judge (ngoài UIT), qa-score | UIT + máy ngoài | Bảng 2 |
| 11 | score, stats, tables | UIT CPU | Bảng 1, 2, 3 |

Số điều kiện: Bảng 1 = 78, Bảng 2 = 48, Bảng 3 = 5 hàng Forge. Lệnh `leap plan --run <RUN> --full --format commands`
in ra lệnh và trạng thái (present/MISSING) của từng điều kiện; `COMMAND_GUIDE.md` là bản sinh sẵn của danh sách đó.

---

## 2. Những file cần có trước khi bắt đầu

Bảng đầy đủ (byte, SHA256, nơi lưu): `TRANSFER_LIST.md` §0. Tóm tắt:

| File | Kích thước | SHA256 (đầu) | Ghi chú |
|---|---|---|---|
| mã nguồn LEAP (git clone, hoặc `leap_public_v0.5.0.tar.gz` + `.sha256`) | ≈0.6 MB | trong file `.sha256` | công khai |
| `forge_core.tar.gz` + `.MANIFEST.json` + `.sha256` | 375.2 MB | `49a4237d…` | riêng tư |
| `forge_teacher_dev124.tar.gz` + `.MANIFEST.json` + `.sha256` | 5.6 MB | `bff1437c…` | riêng tư |
| `chat_core.tar.gz` + `.MANIFEST.json` + `.sha256` | 90.0 MB | `fbd35de0…` | riêng tư, MIMIC (DUA) |
| `ds_core.tar.gz` + `.MANIFEST.json` + `.sha256` | 8.4 MB | `00e0a76a…` | riêng tư, MIMIC (DUA) |

- Vị trí hiện tại của 4 archive: volume lưu trữ riêng tư của người giữ dữ liệu (bản gốc; đường dẫn cụ thể trong ghi
  chú riêng tư, không có trong repo công khai) và một bản
  sao byte-giống-hệt trong thư mục export riêng tư của dự án (đã kiểm tra SHA256 cả 4).
- Mô hình tải bằng `leap models download --only …` (bảng kích thước và GPU ở `TRANSFER_LIST.md` §0.3). **Luôn dùng
  `--only`**: không có nó, lệnh tải cả 11 mô hình (≈311 GB).
- Đã có sẵn trong archive (đừng tạo lại): bundle của 829 + 967 + 70 bệnh nhân, MedCPT `emb.npy` + `bm25_index/` cho
  Forge và DS, câu hỏi, đáp án tham chiếu, gold evidence, `splits.json`, teacher outputs của 124 bệnh nhân Forge dev,
  file nguồn `legacy/`, manifest riêng tư.
- Sẽ được sinh ra: index Chat theo section + MedCPT, embedding NV-Embed / DR.EHR / Qwen3, adapter, concepts, policies,
  Query2doc, cache, ranking, score, câu trả lời reader, judge, bảng.
- Còn thiếu: teacher outputs của **705 bệnh nhân Forge test + 967 Chat + 70 DS** (cần GPU 1 × 80 GB / 2 × 80 GB ngoài
  UIT); split dev/test của Chat và DS đang **OPEN**.

**4 archive có đủ cho toàn bộ pipeline không? KHÔNG.** Đủ cho: chuẩn bị dữ liệu, mọi index, toàn bộ Bảng 1 (kể cả
DR.EHR-large và Hybrid RAG), reader-7B, thống kê, và pipeline LEAP đầy đủ (LoRA → policies → retrieval → reader-7B)
trên **124 bệnh nhân Forge dev**. Không đủ cho: hàng LEAP / LoRA trên Forge test, Chat, DS (thiếu teacher), cột
reader-32B và judge (cần GPU ngoài), và kết luận held-out trên Chat/DS (split OPEN).

---

## 3. Cây thư mục trên UIT (lấy từ mã nguồn)

Đường dẫn UIT đã xác nhận: `HOME=/local/home/huytq` (20 GB), `DATA=/data/users/huytq` (100 GB),
`DATA2=/datastore2/users/huytq` (**chưa xác nhận** quota và việc được phép dùng); `~/data` và `~/data2` là symlink ghi
được. Mã nguồn ở `~/LEAP`; `LEAP_DATA_ROOT=~/data/leap`.

Mọi đường dẫn dưới đây được tính từ machine profile (`paths.*` trong `configs/machine_uit_24gb.yaml`) và từ mã nguồn
(`src/leap/archives.py`, `indexing.py`, `teacher.py`, `teacher_gen.py`, `lora.py`, `pipeline.py`, `qa.py`,
`exchange.py`, `runs.py`).

```text
~/LEAP/                                   mã nguồn (git clone; HOME). Không chứa dữ liệu.
~/data/leap/                              = $LEAP_DATA_ROOT  (profile paths.data_root)
├── incoming/                             CHỈ NGƯỜI DÙNG: nơi thả archive + .MANIFEST.json + .sha256 (mã nguồn không đọc/ghi)
├── datasets/                             paths.datasets      (data setup / install-archive)
│   ├── forge/
│   │   ├── questions.jsonl  splits.json  IMPORT.json
│   │   └── bundle/<pid>/                 chunks.jsonl  timeline.jsonl  emb.npy (MedCPT)  bm25_index/  links.parquet
│   │                                     + emb_nv_embed.npy/.json  emb_dr_ehr.npy/.json  emb_qwen3.npy/.json  (index embed)
│   ├── chat/
│   │   ├── questions.jsonl  splits.json  IMPORT.json
│   │   ├── bundle/<pid>/                 kho ghi chú gốc (22.046 chunk) — chỉ là NGUỒN cho index chat-sections, không dùng để chấm
│   │   └── bundle_sections/<pid>/        chunks.jsonl  timeline.jsonl  emb.npy  bm25_index/  links.parquet  units.json  store_meta.json
│   │                                     + emb_<enc>.npy/.json   (index chat-sections, index embed; Chat retrieval đọc ở ĐÂY)
│   └── ds/
│       ├── questions.jsonl  splits.json  IMPORT.json
│       └── bundle/<pid>/                 như Forge
├── manifests/                            paths.manifests: manifest RIÊNG TƯ (split, prompt-selection, checksum) + INSTALLED_<archive>.json
├── legacy/                               file nguồn trong archive (benchmark.csv, questions.csv, …) cho `data import`
├── teacher/                              paths.teacher
│   └── <ds>/<pid>/                       summary.json  entities.jsonl  policies.jsonl  expressions.jsonl  done.json
│                                         + TEACHER_META.json (sau `teacher import`)
├── adapters/                             paths.adapters
│   └── <ds>/
│       ├── <split>/<pid>/                adapter_model.safetensors  adapter_config.json  tracecap_adapter.json
│       │                                 _checkpoints/checkpoint-<step>/ + RESUME_META.json, training_progress.json (chỉ khi đang huấn luyện/bị dừng)
│       └── shared/<name>/                shared adapter (ví dụ shared_fold0, shared_fold1), cùng bộ file
├── runs/                                 paths.runs
│   ├── gencache/<model>.jsonl            cache sinh văn bản dùng chung cho MỌI run (vLLM + offload import + teacher)
│   └── <run>/
│       ├── tables/                       tables.md  table1.csv  table2.csv  table3.csv  stats.json   (tables, stats)
│       └── <ds>/
│           ├── RUN_META.json             1 run = 1 split + 1 science hash (khóa)
│           ├── EXEC_LOCK.json            khóa execution fingerprint theo từng stage sinh văn bản
│           ├── resolved_config.<stage>.json   cấu hình đã phân giải + phiên bản + hash đầu vào (mỗi lệnh)
│           ├── q2d/expansions.jsonl
│           ├── policy/concepts.jsonl  policy/policies_{base_policy,patient_lora,shared_lora}.jsonl
│           ├── cache/<system>__<retriever>/<qid>.npz (+ .npz.done.json)
│           ├── rankings/<system>__<retriever>__{off,on}.jsonl     rankings/{dr_ehr_large,hybrid_rag}__native__native.jsonl
│           ├── scores/   (cùng tên file với rankings)
│           └── qa/<reader>/<tag>.{prompts_meta,answers,judge,scored}.jsonl
│                                         <tag> = none | gold | <system>__hybrid__{off,on}
├── exchange/                             paths.exchange: bundle export/offload
│   ├── read_<ds>_<reader>_<tag>/  judge_<ds>_<reader>_<tag>/  teacher_<ds>_gen_<group>/
│   │                                     EXPORT.json  jobs.jsonl  results.jsonl (từ máy ngoài)  IMPORTED.json
│   └── teacher_generated/<ds>/<pid>/     output của `teacher generate` (+ teacher_raw/, done.json, EXEC_LOCK.json ở cấp <ds>)
├── hf/                                   paths.hf_home (HF_HOME); mô hình ở hf/hub/models--<org>--<name>/   (ghi đè: LEAP_HF_HOME)
├── envs/                                 core/  infer/  train/  embed442/  python/   (scripts/setup_uit.sh)
├── cache/                                uv/  pip/   (paths.uv_cache, paths.pip_cache)
├── tmp/                                  paths.tmp (TMPDIR; synthetic smoke)
└── slurm_logs/                           leap-gpu-<jobid>.out/.err, leap-cpu-…, leap-array-<jobid>_<task>.out (slurm/submit.sh)
```

**Từng thư mục: lệnh nào tạo, có phải tự tạo không**

| Thư mục | Lệnh tạo | Tự tạo/tự cung cấp? |
|---|---|---|
| `incoming/` | không (mã nguồn không dùng) | **có** — bạn tạo và chép archive vào |
| `datasets/`, `legacy/`, `manifests/` | `leap data setup` / `data install-archive` | không |
| `datasets/chat/bundle_sections/` | `leap index chat-sections` | không |
| `emb_<enc>.npy/.json` trong bundle | `leap index embed --encoder nv_embed\|dr_ehr\|qwen3` | không |
| `teacher/<ds>/<pid>/` | archive (Forge dev) hoặc `leap teacher import` | không |
| `adapters/` | `leap lora train`, `lora train-shared` | không |
| `runs/<run>/<ds>/…` | `concepts`, `policies`, `q2d`, `retrieve`, `published`, `read`, `judge`, `qa-score`, `score` | không |
| `runs/<run>/tables/` | `leap tables`, `leap stats` | không |
| `runs/gencache/` | mọi stage sinh văn bản, `offload import` | không |
| `exchange/` | `read/judge --export`, `teacher generate --export`, `teacher export` | không |
| `hf/` | `leap models download` (và `apply_environment`) | không |
| `envs/`, `cache/uv`, `cache/pip` | `scripts/setup_uit.sh` | không |
| `tmp/` | `apply_environment`, `slurm/common.sh` | nên tạo sẵn (`mkdir -p`) |
| `slurm_logs/` | `slurm/submit.sh`, `scripts/setup_uit.sh` | nên tạo sẵn (sbatch không tự tạo thư mục log) |

**Khác biệt so với đề xuất ban đầu** `~/data/leap/{incoming, datasets, teacher, adapters, runs, hf, envs, cache, exchange, tmp, slurm_logs}`:
- mã nguồn cần thêm `manifests/` (manifest riêng tư; thiếu thì mọi lệnh trên dữ liệu thật dừng với exit 2) và
  `legacy/` (file nguồn trong archive);
- `cache/` gồm `cache/uv/` và `cache/pip/`;
- `incoming/` chỉ là chỗ để archive, mã nguồn không đọc;
- Chat có HAI thư mục bundle: `bundle/` (nguồn) và `bundle_sections/` (dùng để chấm);
- cache sinh văn bản nằm ở `runs/gencache/` (dùng chung giữa các run), không nằm trong từng run;
- output `teacher generate` mặc định nằm trong `exchange/teacher_generated/<ds>/`, chỉ vào `teacher/` sau
  `teacher import`;
- file `folds.json` của shared LoRA: `lora folds --out` mặc định ghi vào **thư mục hiện tại**; tài liệu này luôn truyền
  `--out $LEAP_DATA_ROOT/adapters/forge/shared/folds_dev.json`.

---

## 4. Ngân sách dung lượng (HOME 20 GB, DATA 100 GB, DATA2)

| Hạng mục | Dung lượng | Ghi chú |
|---|---|---|
| Mã nguồn `~/LEAP` | < 10 MB | HOME |
| Archive trong `incoming/` | 0.48 GB | bạn có thể tự xóa sau khi `data setup` thành công |
| Dataset đã cài (3 dataset) | ≈ 0.96 GB | + Chat sections ≈ 0.3 GB |
| Embedding thêm (float16, 4096 chiều) | ≈ 2 GB mỗi encoder (Forge 1.3 + Chat 0.64 + DS 0.02) | 3 encoder ≈ 6 GB |
| Môi trường | đo (cùng lockfile): `infer` 10.3 GB, `train` 7.6 GB, `core` ≈ 0.4 GB; `embed442` ≈ 6–7 GB (ước tính, cùng bản torch với `train`) → **≈ 25 GB** | uv cache cùng ổ dùng hard link; sau khi cài xong có thể `uv cache clean`; đo bằng `du -sh $LEAP_DATA_ROOT/envs/* $LEAP_DATA_ROOT/cache/*` |
| Mô hình chạy được trên UIT | Qwen2.5-3B 6.18 · MedCPT 2 × 0.88 · NV-Embed-v2 15.70 · DR.EHR-large 31.41 · Qwen3-Embedding-8B 15.15 · ColBERT 1.20 · Qwen2.5-7B 15.24 = **≈ 86.6 GB** | lớn hơn ước tính 70 GB; không vừa cùng mọi thứ khác trong 100 GB |
| Adapter | **119.7 MB mỗi bệnh nhân (fp32)**: Forge dev 124 ≈ 14.8 GB; Forge test 705 ≈ 84 GB; tất cả 1.866 ≈ 223 GB | KHÔNG vừa |
| Cache/ranking/score/QA | vài GB cho toàn bộ (cache `.npz` là lớn nhất) | đo bằng `du -sh $LEAP_DATA_ROOT/runs/*` |

**Tổng trên DATA nếu giữ hết:** môi trường ≈ 25 + mô hình ≈ 86.6 + dataset ≈ 1.3 + embedding ≈ 6 + archive 0.5 ≈
**119 GB > 100 GB**, chưa tính adapter (Forge dev ≈ 14.8 GB) và cache/kết quả. HOME (20 GB) chỉ chứa `~/LEAP`.

**Kết luận:** 100 GB của DATA không chứa nổi "tất cả mô hình + môi trường + adapter". Chọn một trong hai cách:

1. **Đặt `hf/` trên DATA2 (nếu được phép).** Chỉ cần MỘT biến môi trường, không sửa mã và không sửa profile:
   `export LEAP_HF_HOME=~/data2/leap/hf`. Biến này chỉ đổi đường dẫn (không vào science hash, không vào execution
   fingerprint). Trước đó phải hỏi quản trị UIT về quota và quyền dùng DATA2.
2. **Nếu không có DATA2:** chỉ giữ mô hình của khối đang chạy. Ví dụ cho Bảng 1: tải NV-Embed-v2 → chạy
   `index embed --encoder nv_embed` cho cả 3 dataset → chạy mọi retrieval `--retriever nv_embed` → (bạn) xóa thư mục
   `hf/hub/models--nvidia--NV-Embed-v2` → tải DR.EHR-large → … Mô hình luôn được ghim revision nên tải lại cho ra đúng
   file cũ.

**Chu trình adapter (không bao giờ tự xóa):** huấn luyện một nhóm bệnh nhân → sinh `policies --arm patient_lora` cho
nhóm đó → kiểm tra (`lora verify`, đếm dòng policies) → sao lưu adapter nếu cần (`TRANSFER_LIST.md` §5) → **bạn** tự xóa
thư mục adapter của nhóm đó → nhóm tiếp theo. Policies đã sinh nằm trong `runs/<run>/<ds>/policy/` và generation cache,
nên các bước sau (retrieval, reader) không cần adapter nữa. Nếu sau này cần sinh lại policies cho bệnh nhân đó, phải
huấn luyện lại adapter (kết quả không giống bit-by-bit do bf16).

[UIT login node]
```bash
quota -s
du -sh $LEAP_DATA_ROOT/* 2>/dev/null | sort -h
leap lora storage --dataset forge
```
Trạng thái: DRY-RUN (`lora storage` chạy trên synthetic; `quota`/`du` là lệnh hệ thống).

---

## 5. Quy tắc chung: profile, Slurm, chờ job, tiếp tục khi bị dừng

**Profile (machine profile) — chỉ phần cứng, không bao giờ là khoa học:**

| Profile | Khi nào | Slurm | CPU / RAM |
|---|---|---|---|
| `configs/machine_uit_24gb.yaml` | mặc định: embedding, Hybrid RAG, concepts/policies/Query2doc, reader-7B, LoRA | `--gres=shard:1` | 8 CPU / 16G |
| `configs/machine_uit_48gb.yaml` | tiếp tục LoRA bị hết bộ nhớ (exit 3); shared LoRA | `--gres=shard:2` | 8 CPU / 16G |
| `configs/machine_large_gpu.yaml` | reader-32B, teacher (1 × 80 GB) | máy ngoài | — |
| `configs/machine_2x80gb.yaml` / `configs/machine_141gb.yaml` | judge, teacher engine đóng băng | máy ngoài | — |

**Quy tắc execution fingerprint (một bảng/một stage = một profile):** mỗi stage sinh văn bản (concepts, policies,
q2d, read, judge, teacher) ghi `EXEC_LOCK.json` trong `runs/<run>/<ds>/` lần đầu chạy. Tiếp tục (resume) hay dùng lại
cache dưới GPU / phiên bản vLLM / tensor parallel / `max_num_seqs` khác sẽ bị **từ chối** (exit 2). Vì vậy:
- chạy toàn bộ một stage của một bảng bằng MỘT profile (ví dụ reader-7B của Bảng 2 luôn `machine_uit_24gb`);
- không trộn output của hai profile trong một run; muốn đổi profile thì dùng `--run` mới;
- `--accept-exec-change` chỉ dùng cho ngoại lệ có ghi chép (giao thức của bài báo: không dùng);
- riêng LoRA: tiếp tục dưới `machine_uit_48gb` sau khi bị dừng ở 24 GB là được phép (cùng công thức; kiểm tra
  identity khi resume).

**Gửi job.** `slurm/submit.sh gpu|cpu|array [tùy chọn sbatch] -- <lệnh leap>` dùng các mẫu trong `slurm/`:
`gpu_stage.sbatch` (`--gres=shard:1 --cpus-per-task=8 --mem=16G --time=72:00:00`), `cpu_stage.sbatch` (4 CPU, 8G, 24 h),
`gpu_array.sbatch` (mảng job theo bệnh nhân). Nó in **job id**, log ở `$LEAP_DATA_ROOT/slurm_logs/`. Môi trường Python
chọn bằng `--export=ALL,LEAP_ENV=infer|train|embed442` (mặc định `core`).

**Chờ job và nối tiếp job:**

[UIT login node]
```bash
JID=$(slurm/submit.sh cpu -- data validate --dataset forge --strict)
JID=${JID%%;*}
squeue -u $USER
sacct -j $JID --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode
seff $JID
tail -f $LEAP_DATA_ROOT/slurm_logs/leap-cpu-$JID.out
JID2=$(slurm/submit.sh gpu --dependency=afterok:$JID --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --split dev --system original --retriever hybrid --temporal both --score)
```
Trạng thái: DRY-RUN (lệnh `leap` được argparse kiểm tra; Slurm chưa chạy trên UIT). `DRY=1 slurm/submit.sh …` chạy
`sbatch --test-only` để kiểm tra yêu cầu tài nguyên mà không xếp hàng.

**RAM của job vLLM (quan trọng).** Giới hạn UIT là 16 GB mỗi job. Đo trên A100 (v0.4.0 và v0.5.0): cây tiến trình
reader-7B / Qwen2.5-3B ổn định ≈ 10–11 GiB, nhưng trong ≈5 giây khởi động, tổng RSS cộng dồn lên ≈ 20.7 GiB (tính
trùng bộ nhớ chia sẻ của 2 tiến trình con sống ngắn). Chưa biết cgroup của UIT tính theo cách nào. **Sau job vLLM đầu
tiên, chạy `sacct -j <JOBID> -o JobID,MaxRSS,State` và kiểm tra `MaxRSS`**; nếu job bị kill vì OOM (State
`OUT_OF_MEMORY`), báo lại trước khi chạy tiếp.

**Tiếp tục khi bị dừng.** Mọi stage bỏ qua output đã xác minh (hash đầu vào + hash output). Job bị hủy / hết giờ:
gửi lại **đúng lệnh cũ**. Output bị sửa tay hoặc đầu vào thay đổi → `StaleCacheError` (không bao giờ dùng lại âm thầm).

**Chia nhỏ theo bệnh nhân (sharding).** `--shard I/N` hoặc `--shard auto` trong mảng job (`LEAP_NUM_SHARDS=N`). Mỗi
shard chỉ ghi file phần riêng `<tên>.shard<I>of<N>.jsonl`; lệnh đọc luôn gộp file gốc + mọi file phần (không cần bước
gộp riêng). Giới hạn đồng thời bằng `%K` vì shard dùng chung với người khác.

---

## Giai đoạn 1. Clone mã nguồn và cấu hình đường dẫn

- **Mục đích:** có mã nguồn trong HOME, khai báo nơi để dữ liệu (DATA) cho mọi lệnh và mọi job.
- **Đầu vào:** địa chỉ repo GitHub công khai.
- **Thư mục làm việc:** `~`. **Môi trường:** chưa cần. **Profile:** `machine_uit_24gb`.
- **Bỏ qua khi:** đã có `~/LEAP` và các biến trong `~/.bashrc`.

[UIT login node]
```bash
cd ~
git clone <REPO_URL> ~/LEAP
cat >> ~/.bashrc <<'EOF'
# LEAP (Learning Entity-Aware Policies)
export LEAP_PROJECT_ROOT=$HOME/LEAP
export LEAP_DATA_ROOT=$HOME/data/leap
export LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit_24gb.yaml
export VLLM_RPC_BASE_PATH=/tmp
# export LEAP_HF_HOME=$HOME/data2/leap/hf      # chỉ khi DATA2 được phép (mục 4)
EOF
source ~/.bashrc
mkdir -p $LEAP_DATA_ROOT/incoming $LEAP_DATA_ROOT/slurm_logs $LEAP_DATA_ROOT/tmp
ls -ld ~/data/ $LEAP_DATA_ROOT
df -h $LEAP_DATA_ROOT
```
Trạng thái: DRY-RUN (lệnh shell; đường dẫn khớp với profile).

- `VLLM_RPC_BASE_PATH=/tmp`: vLLM đặt socket IPC ở đây. Nếu để mặc định (`$LEAP_DATA_ROOT/tmp` trên ổ mạng `/data`),
  vLLM có thể dừng với `ZMQError: Operation not supported` (đã gặp thật trong lần chạy kiểm chứng v0.5.0). Từ v0.5.0,
  `leap` và `slurm/common.sh` tự đặt giá trị này nếu bạn chưa đặt; dòng trong `~/.bashrc` chỉ để chắc chắn.
- Nếu bạn còn biến `TRACECAP_*` cũ trong `~/.bashrc`: có thể giữ, nhưng nếu khác giá trị `LEAP_*` thì `LEAP_*` thắng
  và có cảnh báo. Tốt nhất xóa các dòng cũ.

**Kiểm tra thành công:** `echo $LEAP_DATA_ROOT` in `/local/home/huytq/data/leap` (hoặc đường dẫn tương đương qua
symlink); `ls ~/LEAP/configs` có `machine_uit_24gb.yaml`.

---

## Giai đoạn 2. Cài môi trường và kiểm tra GPU

- **Mục đích:** tạo 4 môi trường Python riêng (từ `uv.lock`, không đụng môi trường chung), rồi kiểm tra GPU UIT với
  từng môi trường.
- **Đầu vào:** `~/LEAP` (có `uv.lock`), lệnh `uv` (`pip install --user uv` nếu chưa có).
- **Thư mục làm việc:** `$LEAP_PROJECT_ROOT`. **Profile:** `machine_uit_24gb`.

| Môi trường | Dùng cho |
|---|---|
| `core` | CPU: kiểm tra dữ liệu, replay ON, score, tables, stats, test |
| `infer` | vLLM 0.33.0 + torch 2.14 (CUDA 13.0): concepts, policies, Query2doc, reader, MedCPT, index chat-sections |
| `train` | torch 2.8.0+cu128, transformers 4.56.2, peft 0.21.2: LoRA, Qwen3-Embedding + ColBERT (Hybrid RAG) |
| `embed442` | torch 2.8.0+cu128, transformers 4.42.4: NV-Embed-v2, DR.EHR-large |

**Bước 2.1 — kiểm tra driver TRƯỚC khi cài `infer`.** Bản torch của `infer` dùng CUDA 13.0 và cần driver NVIDIA ≥ 580.

[UIT Slurm job]
```bash
srun --gres=shard:1 --cpus-per-task=2 --mem=4G --time=00:10:00 --pty bash
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
exit
```
Trạng thái: DRY-RUN. Nếu `driver_version` < 580: **dừng**, báo quản trị UIT; vẫn cài được `core`, `train`, `embed442`
(CUDA 12.8), nhưng `infer` không chạy được.

**Bước 2.2 — cài môi trường.** `core` nhẹ, cài trên login node; các môi trường GPU tải vài GB nên cài trong job CPU:

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
scripts/setup_uit.sh core
scripts/validate.sh
sbatch --cpus-per-task=4 --mem=8G --time=02:00:00 --output=$LEAP_DATA_ROOT/slurm_logs/setup-infer-%j.out --wrap "cd $LEAP_PROJECT_ROOT && scripts/setup_uit.sh infer"
sbatch --cpus-per-task=4 --mem=8G --time=02:00:00 --output=$LEAP_DATA_ROOT/slurm_logs/setup-train-%j.out --wrap "cd $LEAP_PROJECT_ROOT && scripts/setup_uit.sh train"
sbatch --cpus-per-task=4 --mem=8G --time=02:00:00 --output=$LEAP_DATA_ROOT/slurm_logs/setup-embed442-%j.out --wrap "cd $LEAP_PROJECT_ROOT && scripts/setup_uit.sh embed442"
```
Trạng thái: TESTED cho `core` + `validate.sh` (fresh clone, mạng bị chặn sau khi cài: `VERIFICATION_REPORT.md` mục
v0.5.0) và cho `uv sync --frozen --extra infer|train` (cùng lockfile, dùng trong lần chạy GPU kiểm chứng); `embed442`:
TESTED ở v0.4.0 (cùng lockfile về phụ thuộc).

**Kiểm tra thành công:** `scripts/validate.sh` in `ALL VALIDATION STEPS PASSED`; mỗi log `setup-*.out` kết thúc bằng
`leap 0.5.0` và `trace-cap 0.5.0`; `ls $LEAP_DATA_ROOT/envs` có `core infer train embed442 python`.
**Tiếp tục:** chạy lại đúng lệnh (uv chỉ cài phần thiếu).

**Bước 2.3 — kiểm tra GPU từng môi trường** (bên trong `srun`, profile 24 GB). Lệnh tải mô hình nhỏ để so dấu vân tay;
nếu chưa tải mô hình (Giai đoạn 3), thêm `--no-models` để chỉ kiểm tra kernel.

[UIT Slurm job]
```bash
srun --gres=shard:1 --cpus-per-task=8 --mem=16G --time=02:00:00 --pty bash
cd $LEAP_PROJECT_ROOT
$LEAP_DATA_ROOT/envs/embed442/bin/leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env embed > $LEAP_DATA_ROOT/doctor_embed.json
$LEAP_DATA_ROOT/envs/train/bin/leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env train > $LEAP_DATA_ROOT/doctor_train.json
$LEAP_DATA_ROOT/envs/infer/bin/leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env infer > $LEAP_DATA_ROOT/doctor_infer.json
exit
```
Trạng thái: TESTED trên A10G, B200 (sm_100) ở v0.4.0 (`GPU_COMPATIBILITY.md`); **sm_120 (RTX PRO 6000) chưa từng được
thử trên phần cứng thật** vì không có GPU sm_120 để thuê. Các môi trường đã được kiểm tra là có kernel sm_120 (danh sách
arch của torch), nhưng chạy thật thì chưa. Đây là bước quan trọng nhất trên UIT.

**Kiểm tra thành công:** cả 3 file có `"ok": true`; nếu có lỗi, file ghi rõ bước nào (arch, kernel, fingerprint, bộ nhớ
trống). Gửi lại 3 file JSON này (không chứa dữ liệu bệnh nhân).

---

## Giai đoạn 3. Chuyển file, kiểm tra và cài 4 archive riêng tư

- **Mục đích:** đưa 4 archive (+ `.MANIFEST.json`, `.sha256`) lên UIT, kiểm tra toàn vẹn, cài vào `$LEAP_DATA_ROOT`,
  tải mô hình cần cho Forge dev.
- **Đầu vào:** 12 file của 4 archive (mục 2), lấy từ kho riêng tư về máy Windows của bạn.
- **Thư mục làm việc:** Windows: thư mục chứa archive; UIT: `$LEAP_PROJECT_ROOT`.
- **Môi trường:** `core` (cài archive), `infer` (tải mô hình, cần `huggingface_hub`).
- **Điều kiện pháp lý:** `chat_core` và `ds_core` là dữ liệu MIMIC (PhysioNet DUA). Chỉ chuyển khi UIT là môi trường
  được phép theo DUA của bạn.

**Bước 3.1 — lấy archive từ kho riêng tư** về máy Windows, theo ghi chú riêng tư của người giữ dữ liệu (đường dẫn kho
không được ghi trong repo công khai). Kiểm tra ngay sau khi tải:

[Windows local]
```bash
cd leap_private
sha256sum -c *.sha256
```
Trạng thái: DRY-RUN (SHA256 của cả 4 archive đã được tính lại trực tiếp trên kho). Chạy trong Git Bash/WSL; PowerShell
kiểm tra từng file bằng `Get-FileHash forge_core.tar.gz -Algorithm SHA256`.

**Bước 3.2 — chuyển sang UIT.** Chọn một cách:

[Windows local]
```bash
scp forge_core.tar.gz* forge_teacher_dev124.tar.gz* chat_core.tar.gz* ds_core.tar.gz* huytq@<uit-login-host>:~/data/leap/incoming/
rsync -av --partial --progress ./*.tar.gz* huytq@<uit-login-host>:~/data/leap/incoming/
```
Trạng thái: DRY-RUN. WinSCP: kết nối SFTP tới `<uit-login-host>` với user `huytq`, mở thư mục từ xa
`/data/users/huytq/leap/incoming/`, kéo thả 12 file, chế độ truyền **Binary**. `rsync` (Git Bash/WSL) tiếp tục được khi
mạng đứt (`--partial`).

**Bước 3.3 — kiểm tra trên UIT:**

[UIT login node]
```bash
cd $LEAP_DATA_ROOT/incoming && sha256sum -c *.sha256 && ls -l
```
Trạng thái: DRY-RUN. **Thành công:** 4 dòng `OK`; kích thước 375201703 / 5587740 / 89954243 / 8372852 byte.

**Bước 3.4 — cài bằng `leap data setup`** (kiểm tra archive + từng file theo MANIFEST → giải nén → `validate --strict`
→ `check-ready`). Chạy trong job CPU (login node quá nhỏ):

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
J1=$(slurm/submit.sh cpu -- data setup --dataset forge --archive $LEAP_DATA_ROOT/incoming/forge_core.tar.gz)
J2=$(slurm/submit.sh cpu --dependency=afterok:${J1%%;*} -- data setup --dataset forge --archive $LEAP_DATA_ROOT/incoming/forge_teacher_dev124.tar.gz --strict)
J3=$(slurm/submit.sh cpu -- data setup --dataset chat --archive $LEAP_DATA_ROOT/incoming/chat_core.tar.gz)
J4=$(slurm/submit.sh cpu -- data setup --dataset ds --archive $LEAP_DATA_ROOT/incoming/ds_core.tar.gz --strict)
squeue -u $USER
```
Trạng thái: TESTED (cùng hai lệnh Forge với `--pids <PID>`, trên archive thật: `VERIFICATION_REPORT.md` mục v0.5.0);
Chat/DS: DRY-RUN trên archive thật (đã kiểm tra trong fresh clone với archive synthetic).

- Kết quả: `$LEAP_DATA_ROOT/datasets/{forge,chat,ds}/…`, `$LEAP_DATA_ROOT/legacy/`, `$LEAP_DATA_ROOT/manifests/`
  (kèm `INSTALLED_<archive>.json`), `$LEAP_DATA_ROOT/teacher/forge/<124 pid>/`.
- **Thành công:** log `slurm_logs/leap-cpu-<jobid>.out` có `"ok": true`; với `forge_teacher_dev124 --strict` có
  `"ready": true`. Chat in thêm `deferred` (index theo section được xây ở Giai đoạn 5) — bình thường.
- **Tiếp tục:** chạy lại; file đã đúng nội dung được bỏ qua, file khác nội dung bị từ chối (trừ khi `--force`).
- Sau khi cả 4 thành công, **bạn** có thể xóa archive trong `incoming/` để lấy lại 0.48 GB (nên giữ bản gốc ở nơi khác).

**Bước 3.5 — tải mô hình cho Forge dev** (cần Internet; login node có Internet, chạy với `nohup` để không mất khi đóng
SSH):

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
$LEAP_DATA_ROOT/envs/infer/bin/leap models download --only policy_base,query_encoder,article_encoder,reader_7b --dry-run
nohup $LEAP_DATA_ROOT/envs/infer/bin/leap models download --only policy_base,query_encoder,article_encoder,reader_7b > $LEAP_DATA_ROOT/slurm_logs/models_forge_dev.json 2>&1 &
```
Trạng thái: TESTED (cùng lệnh trong lần chạy GPU kiểm chứng v0.5.0). Dung lượng ≈ 23.2 GB. Mô hình cho các bảng khác
tải ở giai đoạn tương ứng (luôn dùng `--only`).

- `--dry-run` in `hf_home`, dung lượng trống và danh sách mô hình; lệnh thật dừng nếu trống dưới 23.3 GiB.
- MedCPT có `revision: null` trong manifest: lần tải đầu ghi revision thật vào output (`resolved`); hãy lưu file JSON
  output để ghi revision vào manifest khi đóng băng.

---

## Ví dụ hoàn chỉnh đầu tiên: một bệnh nhân Forge dev

Làm ví dụ này **trước** khi chạy quy mô lớn. Nó đi qua toàn bộ pipeline LEAP với một bệnh nhân Forge dev đã có
teacher outputs: LoRA → concepts → policies → Query2doc → retrieval (Original, Query2doc, LEAP; Hybrid; temporal
OFF/ON) → reader-7B (không bằng chứng / gold / retrieved) → score → bảng.

Trạng thái: **TESTED** — toàn bộ ví dụ đã chạy thật với CLI `leap` v0.5.0, profile `machine_uit_24gb` (ngân sách
22.0 GiB được ép), 1 × A100-40GB trên Modal, một bệnh nhân Forge dev thật (12 chunk, 5 câu hỏi dev, 22 policy teacher).
Số đo ở cuối mục này và trong `VERIFICATION_REPORT.md` (mục v0.5.0). Không chạy: teacher, reader-32B, judge.

**Điều kiện:** Giai đoạn 1–3 xong (`forge_core` + `forge_teacher_dev124` đã cài; môi trường `infer`, `train`; mô hình
`policy_base,query_encoder,article_encoder,reader_7b` đã tải).

### Bước E1 — chọn bệnh nhân

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
source $LEAP_DATA_ROOT/envs/core/bin/activate
jq -r 'select(.split=="dev") | .pid' $LEAP_DATA_ROOT/datasets/forge/questions.jsonl | sort | uniq -c | sort -n | head -20
ls $LEAP_DATA_ROOT/teacher/forge | wc -l
PID=<PID>
echo $PID > $LEAP_DATA_ROOT/example_pid.txt
```
Trạng thái: DRY-RUN (lệnh shell). Dòng đầu liệt kê các PID dev và số câu hỏi của mỗi PID (ít câu hỏi = chạy nhanh);
chọn một PID có 4–6 câu hỏi và có thư mục trong `teacher/forge/`. Nên tránh 30 bệnh nhân prompt-selection (danh sách
trong `$LEAP_DATA_ROOT/manifests/prompt_selection_patients.json`). PID dùng khi kiểm chứng chỉ nằm trong bản ghi chú
riêng tư (không có trong repo công khai).

### Bước E2 — kiểm tra bundle và teacher

[UIT login node]
```bash
ls $LEAP_DATA_ROOT/datasets/forge/bundle/$PID/
ls $LEAP_DATA_ROOT/teacher/forge/$PID/
leap data check-ready --dataset forge --pids $PID --strict
leap teacher status --dataset forge --pids $PID
```
Trạng thái: TESTED. **Thành công:** bundle có `chunks.jsonl timeline.jsonl emb.npy bm25_index links.parquet`; teacher
có `summary.json entities.jsonl policies.jsonl expressions.jsonl done.json`; `check-ready` in `"ready": true`;
`teacher status` báo `n_missing: 0` (trạng thái `present_unverified` là bình thường: file có đủ nhưng chưa qua
`teacher import`).

### Bước E3 — huấn luyện và kiểm tra patient LoRA (môi trường `train`)

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
JL=$(slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids $PID)
JV=$(slurm/submit.sh cpu --dependency=afterok:${JL%%;*} --export=ALL,LEAP_ENV=train -- lora verify --dataset forge --split dev --pid $PID)
```
Trạng thái: TESTED (84 s, 13.2 GiB GPU, RSS ≈ 8.6 GiB). Công thức cố định: r 16, alpha 32, batch 4 × grad_accum 2,
3 epoch, lr 2e-4 (không bao giờ giảm để vừa bộ nhớ).

- Output: `$LEAP_DATA_ROOT/adapters/forge/dev/$PID/{adapter_model.safetensors, adapter_config.json, tracecap_adapter.json}`
  (tên `tracecap_adapter.json` là định danh cũ được giữ).
- **Thành công:** log của `lora verify` in `"ok": true`.
- Chạy lại `lora train` khi adapter đã xác minh → `skipped_verified` (đã kiểm chứng).

[UIT login node]
```bash
jq '.training | {n_train_examples, optimizer_updates, completed_epochs, peak_gpu_mem_allocated_gib, val_loss_before, val_loss_after}' $LEAP_DATA_ROOT/adapters/forge/dev/$PID/tracecap_adapter.json
```
Trạng thái: TESTED.

### Bước E4 — concepts, policies, Query2doc (môi trường `infer`)

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
SEL="--run example1 --dataset forge --split dev --pids $PID"
JC=$(slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- concepts $SEL)
JB=$(slurm/submit.sh gpu --dependency=afterok:${JC%%;*} --export=ALL,LEAP_ENV=infer -- policies $SEL --arm base_policy)
JP=$(slurm/submit.sh gpu --dependency=afterok:${JB%%;*} --export=ALL,LEAP_ENV=infer -- policies $SEL --arm patient_lora)
JQ=$(slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- q2d $SEL)
```
Trạng thái: TESTED (mỗi lệnh 1.5–2.5 phút, phần lớn là khởi động vLLM; GPU 22.5–22.8 GiB trong shard 23.9 GiB; RSS cộng
dồn lúc khởi động ≈ 20.3–20.7 GiB — xem lưu ý RAM ở mục 5).

- `policies --arm patient_lora` cần concepts và adapter đã xác minh; `--arm base_policy` cần concepts.
- Output: `runs/example1/forge/policy/concepts.jsonl`, `policy/policies_base_policy.jsonl`,
  `policy/policies_patient_lora.jsonl`, `q2d/expansions.jsonl`, `EXEC_LOCK.json`, `resolved_config.<stage>.json`.

[UIT login node]
```bash
R=$LEAP_DATA_ROOT/runs/example1/forge
wc -l $R/policy/concepts.jsonl $R/policy/policies_*.jsonl $R/q2d/expansions.jsonl
head -c 600 $R/policy/policies_patient_lora.jsonl; echo
jq -c '{qid, fallback: .fallback, reason: .fallback_reason}' $R/q2d/expansions.jsonl | head
jq 'keys' $R/EXEC_LOCK.json
```
Trạng thái: TESTED. **Thành công:** mỗi file có 5 dòng (một dòng mỗi câu hỏi).

### Bước E5 — retrieval Original / Query2doc / LEAP, Hybrid, temporal OFF + ON, chấm điểm ngay

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
SEL="--run example1 --dataset forge --split dev --pids $PID"
for S in original query2doc leap; do slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve $SEL --system $S --retriever hybrid --temporal both --score; done
```
Trạng thái: TESTED. `--system leap` là bí danh của `trace_cap`; file vẫn mang tên `trace_cap__*`. `--temporal both`
chấm điểm một lần (cache) rồi xếp hạng OFF (×1.0) và ON (×1.5, phát lại trên CPU).

- Output: `runs/example1/forge/cache/<system>__hybrid/<qid>.npz`,
  `rankings/{original,query2doc,trace_cap}__hybrid__{off,on}.jsonl`, `scores/` cùng tên.

[UIT login node]
```bash
R=$LEAP_DATA_ROOT/runs/example1/forge
ls $R/rankings $R/scores
jq -c '{qid, status, recall5: ."recall@5", complete5: ."complete@5", mrr}' $R/scores/trace_cap__hybrid__off.jsonl
grep -c '"status": "ok"' $R/scores/trace_cap__hybrid__on.jsonl
```
Trạng thái: TESTED. **Thành công:** 6 file ranking + 6 file score; mỗi file score có 5 dòng `status: ok`.

### Bước E6 — reader-7B: không bằng chứng, gold, retrieved (OFF/ON)

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
SEL="--run example1 --dataset forge --split dev --pids $PID"
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_7b --cond none
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_7b --cond gold
for S in original query2doc leap; do for T in off on; do slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_7b --cond retrieved --system $S --state $T; done; done
```
Trạng thái: TESTED. Mỗi lệnh là một job (khởi động vLLM riêng ≈ 1.5 phút); với nhiều bệnh nhân hãy gom bệnh nhân vào
cùng lệnh (mục "Mở rộng" bên dưới), không gom điều kiện.

- Output: `runs/example1/forge/qa/reader_7b/<tag>.{prompts_meta,answers}.jsonl` với `<tag>` = `none`, `gold`,
  `original__hybrid__off`, …, `trace_cap__hybrid__on`.

### Bước E7 — score, qa-score, bảng

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu -- score --run example1 --dataset forge
slurm/submit.sh cpu -- qa-score --run example1 --dataset forge --split dev --pids $PID --reader reader_7b --tag leap__hybrid__off
slurm/submit.sh cpu -- tables --run example1
R=$LEAP_DATA_ROOT/runs/example1
jq -c '{qid, status, token_f1, extraction_branch}' $R/forge/qa/reader_7b/trace_cap__hybrid__off.scored.jsonl
cat $R/tables/tables.md | head -40
```
Trạng thái: TESTED.

- `score` (không có `--pids`) chấm lại mọi file ranking trên **cả split** của run: với ví dụ 1 bệnh nhân, mỗi file score có
  1.420 dòng = 5 `ok` + 1.415 `MISSING` (các bệnh nhân dev chưa chạy). Đó là đúng; `tables` hiện `*` (thiếu một phần câu).
- `qa-score` của Forge: 5 dòng `MISSING_JUDGE` (có `token_f1`), đúng như mong đợi khi chưa có judge.

**Chỉ số có được trên UIT khi chưa có judge:** Forge là QA mở, cột "đúng/sai" của Bảng 2 cần Prometheus judge (GPU ngoài,
Giai đoạn 10). Trên UIT bạn có: mọi chỉ số retrieval (Recall@5, Complete@5, MRR; DS: Hit@1, MRR), câu trả lời reader-7B,
`token_f1` so với đáp án tham chiếu và nhánh trích xuất câu trả lời (`extraction_branch`). `qa-score` ghi
`status: MISSING_JUDGE` cho tới khi có judge — đó là trạng thái đúng. Chat là trắc nghiệm nên `read` tự chấm đúng/sai
không cần judge.

### Số đo của ví dụ (A100-40GB, ngân sách `machine_uit_24gb` = 22.0 GiB)

Bảng số đo đầy đủ cho từng lệnh ở `VERIFICATION_REPORT.md`, mục v0.5.0. Tóm tắt (33 lệnh, tất cả rc 0, tổng 21.9 phút):

| Lệnh | Thời gian | GPU đỉnh (toàn thiết bị) | RSS đỉnh cây tiến trình |
|---|---|---|---|
| `data setup` forge_core / teacher (1 bệnh nhân) | 10.3 s / 1.9 s | — | 0.4 GiB |
| `lora train` (85 ví dụ, 33 update, 3 epoch) | 83.8 s | 13.2 GiB (torch: 11.4 cấp phát / 12.35 dự trữ) | 8.6 GiB |
| `concepts` | 147 s | 22.54 GiB | 20.71 GiB |
| `policies` base_policy / patient_lora | 84 s / 158 s | 22.53 / 22.75 GiB | 20.3 GiB |
| `q2d` | 90 s | 22.52 GiB | 20.3 GiB |
| `retrieve` Hybrid ×4 hệ thống | 12–13 s mỗi lệnh | 0.93 GiB | 4.3 GiB |
| `read` reader-7B ×8 điều kiện | 74–113 s mỗi lệnh | 22.0–22.9 GiB | 20.25 GiB |
| `qa-score`, `score`, `tables`, `plan` | ≤ 1 s | — | ≤ 0.2 GiB |

Shard UIT cung cấp 23.9 GiB; ngân sách 22.0 GiB được ép (torch memory fraction / vLLM `gpu_memory_utilization`); con
số GPU ở trên là toàn thiết bị (gồm CUDA context ngoài ngân sách). Kiểm tra tiếp tục: chạy lại `retrieve` → 5/5 cache dùng
lại, 0 tính lại; chạy lại `lora train` → `skipped_verified`; `read --system trace_cap` sau khi đã chạy `--system leap` →
không lỗi (cùng file).

### Mở rộng từ một bệnh nhân lên cả dataset

| Phạm vi | Cách chọn | Ví dụ |
|---|---|---|
| vài bệnh nhân | `--pids a,b,c` | `--pids <PID1>,<PID2>` |
| danh sách trong file | `--pids-file FILE` (mỗi dòng một PID, cho phép `#` chú thích) | `--pids-file $LEAP_DATA_ROOT/pids_batch01.txt` |
| cả split dev | `--split dev` (bỏ `--pids`) | Forge dev = 124 bệnh nhân / 1.420 câu |
| bỏ 30 bệnh nhân prompt-selection | `--exclude-prompt-selection` | nhóm ra quyết định trên dev |
| mẫu ngẫu nhiên có seed | `--sample-patients N --seed 42` | thử nghiệm nhanh |
| chia cho mảng job | `--shard I/N`, hoặc `slurm/submit.sh array` (tự thêm `--shard auto`) | xem dưới |

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
jq -r 'select(.split=="dev") | .pid' $LEAP_DATA_ROOT/datasets/forge/questions.jsonl | sort -u > $LEAP_DATA_ROOT/pids_forge_dev.txt
split -l 20 -d $LEAP_DATA_ROOT/pids_forge_dev.txt $LEAP_DATA_ROOT/pids_batch
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids-file $LEAP_DATA_ROOT/pids_batch00
N=8; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=$N -- lora train --dataset forge --split dev
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --split dev --system leap --retriever hybrid --temporal both --score --shard 0/2
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --split dev --system leap --retriever hybrid --temporal both --score --shard 1/2
slurm/submit.sh cpu -- score --run dev1 --dataset forge
```
Trạng thái: DRY-RUN (sharding + gộp: TESTED trên synthetic với hai shard chạy đồng thời, `tests/test_v040_cli_isolation.py`).

- **Gộp shard:** không có bước gộp riêng. Mỗi shard ghi `…__on.shard0of2.jsonl`, `…shard1of2.jsonl`; mọi lệnh đọc
  (`score`, `read`, `tables`, `stats`) tự gộp file gốc + các file phần theo `qid`. Chạy lại một nhóm `--pids` cũng không
  làm mất kết quả của bệnh nhân khác.
- Mảng job: `%2` giới hạn 2 task chạy cùng lúc (shard dùng chung với người khác). Task lỗi: gửi lại cả mảng, output đã
  xác minh được bỏ qua.

---

## Giai đoạn 4. Kiểm tra dataset, câu hỏi, gold evidence, split

- **Mục đích:** xác nhận số bệnh nhân, chunk, câu hỏi, ánh xạ gold và split đúng với bản đã kiểm chứng.
- **Đầu vào:** `datasets/`, `manifests/`, `legacy/` (Giai đoạn 3). **Môi trường:** `core`. **Profile:**
  `machine_uit_24gb` (chỉ CPU). **Tài nguyên:** job CPU 4 CPU / 8G.
- **Bỏ qua khi:** `data setup` vừa báo `ok` cho cả 4 archive và bạn không đổi gì.

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu -- data validate --dataset forge --strict
slurm/submit.sh cpu -- data validate --dataset ds --strict
slurm/submit.sh cpu -- data validate --dataset chat
leap data manifest
```
Trạng thái: TESTED cho Forge (1 bệnh nhân, qua `data setup`); toàn bộ dataset: DRY-RUN trên UIT (các con số dưới đây
đã được kiểm tra ở v0.3.0/v0.4.0 trên cùng archive).

**Số mong đợi** (cũng có trong `src/leap/resources/expected_counts.json` và `datasets/<ds>/IMPORT.json`):

| Dataset | Mong đợi |
|---|---|
| Forge | 829 bệnh nhân, 158.989 chunk, 10.742 câu hỏi (dev 1.420 / test 9.322), split đóng băng dev 124 / test 705 bệnh nhân |
| Chat | 967 bệnh nhân, 22.046 chunk gốc, 8.036 câu content; gold 5.678 single / 2.136 multi / 214 partially mapped / 8 unresolved; split `all` (OPEN) |
| DS | 70 bệnh nhân, 2.320 chunk, 478 câu QA, 332 câu (47 bệnh nhân) đủ điều kiện xếp hạng; split `all` (OPEN) |

[UIT login node]
```bash
for D in forge chat ds; do echo "== $D"; jq -r '.split' $LEAP_DATA_ROOT/datasets/$D/questions.jsonl | sort | uniq -c; done
jq -r 'select(.split=="dev") | .pid' $LEAP_DATA_ROOT/datasets/forge/questions.jsonl | sort -u | wc -l
jq -c '{counts: .counts, hash_mismatch: .hash_mismatch}' $LEAP_DATA_ROOT/datasets/forge/IMPORT.json
```
Trạng thái: DRY-RUN. **Thành công:** Forge `dev 1420`, `test 9322`, 124 PID dev; Chat/DS chỉ có `all`; không có
`hash_mismatch`.

- **Gold evidence:** Forge `gold_units` = visit; Chat `gold_status` + `gold_units` = section (chỉ hợp lệ sau
  `index chat-sections` + import lại, Giai đoạn 5); DS `source_unit` + `eligible_units`.
- **Split Chat/DS là OPEN** (`splits.chat`, `splits.ds`): mọi câu có split `all`. Chưa được báo cáo kết quả "held-out"
  cho Chat/DS cho tới khi split được đóng băng trên dev (mục 6).
- Chỉ chạy lại `data import` khi nghi ngờ file: `slurm/submit.sh cpu -- data import --dataset forge --legacy $LEAP_DATA_ROOT/legacy`.

---

## Giai đoạn 5. Xây và kiểm tra index, embedding

- **Mục đích:** (a) kiểm tra BM25 / MedCPT có sẵn của Forge và DS; (b) xây index Chat theo section + MedCPT; (c) tính
  embedding NV-Embed-v2, DR.EHR-large, Qwen3-Embedding-8B cho các hàng Bảng 1 dùng chúng.
- **Đầu vào:** bundle (Giai đoạn 3); mô hình theo từng khối.
- **Profile:** `machine_uit_24gb`, `--gres=shard:1`, 8 CPU / 16G.
- **Bỏ qua khi:** chỉ nghiên cứu Forge dev với Hybrid (không cần 5b, 5c).

**5a — kiểm tra index có sẵn (Forge, DS).** `index build` dựng lại từ `chunks.jsonl` có sẵn và so sánh; giống hệt thì
không ghi gì; khác thì từ chối (exit 2).

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu -- index build --dataset forge --retriever bm25
slurm/submit.sh cpu -- index build --dataset ds --retriever bm25
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- index build --dataset ds --retriever medcpt
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- index build --dataset forge --retriever medcpt --pids <PID>
```
Trạng thái: DRY-RUN (TESTED trên synthetic + fresh clone). **Thành công:** `"n_refused": 0` và `n_identical = n`.
Không tạo lại MedCPT `emb.npy` của các bundle đã kiểm chứng.

**5b — index Chat theo section** (78.224 chunk; chia làm 4 task, tối đa 2 chạy cùng lúc), rồi import lại câu hỏi Chat để
gold được ánh xạ lên đúng section:

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
N=4; JS=$(slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=infer,LEAP_NUM_SHARDS=$N -- index chat-sections)
JI=$(slurm/submit.sh cpu --dependency=afterok:${JS%%;*} -- data import --dataset chat --legacy $LEAP_DATA_ROOT/legacy)
JV=$(slurm/submit.sh cpu --dependency=afterok:${JI%%;*} -- data validate --dataset chat --strict)
```
Trạng thái: DRY-RUN (từng bệnh nhân: TESTED ở v0.4.0 trên dữ liệu thật). Ước tính 15–25 phút GPU tổng, < 4 GB VRAM.
**Thành công:** `ls $LEAP_DATA_ROOT/datasets/chat/bundle_sections | wc -l` = 967; `data validate --dataset chat --strict`
`"ok": true`; gold 5.678 / 2.136 / 214 / 8 như bảng Giai đoạn 4. Tiếp tục: gửi lại mảng (bệnh nhân đã có
`store_meta.json` được bỏ qua).

**5c — embedding thêm** (mỗi encoder cho cả 3 dataset; NV-Embed-v2 và DR.EHR dùng môi trường `embed442`, Qwen3 dùng
`train`). Tải mô hình của khối, thử 1 bệnh nhân, rồi chạy cả dataset bằng mảng:

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
nohup $LEAP_DATA_ROOT/envs/infer/bin/leap models download --only nv_embed > $LEAP_DATA_ROOT/slurm_logs/models_nv_embed.json 2>&1 &
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset forge --encoder nv_embed --pids <PID>
N=8; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=embed442,LEAP_NUM_SHARDS=$N -- index embed --dataset forge --encoder nv_embed
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset chat --encoder nv_embed
slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- index embed --dataset ds --encoder nv_embed
```
Trạng thái: DRY-RUN trên UIT; 1 bệnh nhân mỗi dataset: TESTED ở v0.4.0 (A10G, ≈16–17 GiB; equivalence 27/27 file ranking
giống hệt). Ước tính Forge 1.5–3 giờ cho mỗi encoder.

Lặp lại cùng mẫu cho DR.EHR-large (`--only dr_ehr`, `--encoder dr_ehr`, env `embed442`) và Qwen3 (`--only
qwen3_embedding,colbert`, `--encoder qwen3`, env `train`; Qwen3-8B có thể vượt 24 GB — nếu exit 3 thì chạy lại cùng lệnh
với `--gres=shard:2` và `LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit_48gb.yaml`, nhưng giữ một profile cho cả
khối Qwen3 của bảng).

[UIT login node]
```bash
for E in nv_embed dr_ehr qwen3; do echo "$E forge=$(ls $LEAP_DATA_ROOT/datasets/forge/bundle/*/emb_$E.npy 2>/dev/null | wc -l) chat=$(ls $LEAP_DATA_ROOT/datasets/chat/bundle_sections/*/emb_$E.npy 2>/dev/null | wc -l) ds=$(ls $LEAP_DATA_ROOT/datasets/ds/bundle/*/emb_$E.npy 2>/dev/null | wc -l)"; done
jq '{encoder, dtype, max_length, n_truncated, exec: .exec.gpu_name}' $LEAP_DATA_ROOT/datasets/ds/bundle/*/emb_dr_ehr.json | head -20
```
Trạng thái: DRY-RUN. **Thành công:** 829 / 967 / 70 cho mỗi encoder. Embedding đã có và khớp (hash chunk + revision) tự
được bỏ qua khi chạy lại.

- Embedding document và query phải tính trong **cùng môi trường** (cùng torch/CUDA/GPU). Tính embedding ở máy khác thì
  phải tính luôn mọi query ở đó (`GPU_COMPATIBILITY.md` §4); `--accept-cross-env FILE` chỉ dùng với bản ghi tương đương.
- DR.EHR-large dùng `max_length` 1024 (điều chỉnh; model card là 512) — một quyết định cần đóng băng trên dev (mục 6).
- Thiếu DATA: sau khi xong toàn bộ retrieval của một encoder (Giai đoạn 9), bạn có thể xóa mô hình đó khỏi `hf/` (mục 4).

---

## Giai đoạn 6. Teacher outputs: dùng lại hoặc sinh mới

- **Mục đích:** mỗi bệnh nhân cần teacher outputs (summary, entities, policies, expressions) trước khi huấn luyện
  LoRA và sinh concepts/policies.
- **Có sẵn:** 124 bệnh nhân Forge dev (`forge_teacher_dev124`). **Thiếu:** 705 Forge test, 967 Chat, 70 DS.
- **Phần cứng:** teacher DeepSeek-R1-Distill-Qwen-32B cần ≥ 74 GiB: **không chạy được trên shard UIT**. Hai cấu hình:
  `machine_large_gpu` (1 × 80 GB, tensor parallel 1, mỗi request ≤ 43.008 token) và `machine_2x80gb` (engine đóng băng,
  tensor parallel 2, 131.072 token).
- **Không bao giờ cắt ngắn (truncation):** trước mỗi request, gói tính số token chính xác (tokenizer + chat template +
  phần think + trả lời). Request lớn hơn giới hạn của profile được **chuyển** (routing) sang profile lớn hơn
  (`resources.teacher_route_to`), không bị cắt.

**6a — dùng lại Forge dev:**

[UIT login node]
```bash
leap teacher status --dataset forge --split dev
slurm/submit.sh cpu -- check teacher-overlap --dataset forge
```
Trạng thái: TESTED (status, trên bệnh nhân của ví dụ); `check teacher-overlap`: TESTED ở v0.3.0. **Thành công:**
`n_missing: 0` (124 bệnh nhân); bộ lọc trùng lặp: 74 / 135.744 ví dụ bị loại, 318 mục target bị bỏ.

**6b — sinh teacher cho phần còn lại.** Cách A (khuyên dùng): export trên UIT → chạy trên máy ngoài → import. Dữ liệu
gửi đi chỉ là các prompt đã băm (vẫn chứa văn bản bệnh nhân → chỉ gửi qua kênh riêng tư, tới máy được phép theo DUA).

Bước 6.1 — trên UIT cần **tokenizer** của teacher (không cần 65 GB trọng số). Tải riêng các file tokenizer/config đúng
revision vào cùng HF cache:

[UIT login node]
```bash
HFH=${LEAP_HF_HOME:-$LEAP_DATA_ROOT/hf}
$LEAP_DATA_ROOT/envs/infer/bin/python -c "from huggingface_hub import snapshot_download as s; s('deepseek-ai/DeepSeek-R1-Distill-Qwen-32B', revision='711ad2ea6aa40cfca18895e8aca02ab92df1a746', cache_dir='$HFH/hub', allow_patterns=['*.json','*.txt','*.model'])"
```
Trạng thái: DRY-RUN. Cùng cách cho tokenizer của reader-32B và judge (Giai đoạn 10).

Bước 6.2 — xem độ dài request và routing (CPU), rồi export lượt đầu:

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer,LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_large_gpu.yaml -- teacher context --dataset forge --split test --out $LEAP_DATA_ROOT/exchange/teacher_context_forge_test.json
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer,LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_large_gpu.yaml -- teacher generate --dataset forge --split test --export
```
Trạng thái: DRY-RUN (export path: TESTED trên synthetic, `tests/test_v040_teacher.py`; `teacher context`: TESTED trên CPU
cho mọi bệnh nhân ở v0.4.0, request lớn nhất 20.716 token). `LEAP_PROFILE=…/machine_large_gpu.yaml` cho job này để
export tính đúng engine của máy sẽ chạy (luôn dùng đường dẫn tuyệt đối: `slurm/submit.sh` gửi job từ `slurm_logs/`).

- Output: các thư mục `$LEAP_DATA_ROOT/exchange/teacher_forge_gen_<group>/` (EXPORT.json, jobs.jsonl); trường `next`
  trong log nói đúng `--tensor-parallel` và `--max-model-len` cần dùng.

Bước 6.3 — trên máy GPU ngoài (cùng phiên bản LEAP, `uv sync --frozen --extra infer`, đã tải `--only teacher`):

[External GPU machine]
```bash
cd ~/LEAP
export LEAP_PROJECT_ROOT=$PWD LEAP_DATA_ROOT=/path/to/private
leap models download --only teacher
leap --profile configs/machine_large_gpu.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_<GROUP> --tensor-parallel 1 --max-model-len 43008
leap --profile configs/machine_2x80gb.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_<GROUP> --tensor-parallel 2 --max-model-len 131072
leap offload verify --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_<GROUP>
```
Trạng thái: EXTERNAL-HARDWARE (đã đo v0.4.0: 1 bệnh nhân Forge dev, tensor parallel 1, A100-80: 541 s, 74.06 GiB; engine
2 × A100-80: 288 s). Chỉ chạy dòng `machine_2x80gb` cho batch mà `next` yêu cầu tensor parallel 2. Bệnh nhân lớn mất
> 1.5 giờ ở tensor parallel 1.

Bước 6.4 — mang thư mục batch (có `results.jsonl`) về UIT, import vào generation cache, chạy lại lệnh export cho lượt
tiếp theo (MAP → REDUCE → MENTION → MERGE → POLICY); lặp đến khi `n_pending: 0`, rồi import vào `teacher/`:

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_<GROUP>
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer,LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_large_gpu.yaml -- teacher generate --dataset forge --split test --export
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer -- teacher import --dataset forge --src $LEAP_DATA_ROOT/exchange/teacher_generated/forge
leap teacher status --dataset forge --split test
```
Trạng thái: DRY-RUN (import + hash check TESTED trên synthetic và trên output v0.4.0).

Cách B: chép dữ liệu bệnh nhân cần thiết sang máy ngoài và chạy thẳng
`leap --profile configs/machine_large_gpu.yaml teacher generate --dataset chat --pids-file FILE --import` ở đó, rồi chép
`teacher/<ds>/<pid>/` về UIT và chạy `teacher import`. Chat và DS dùng `--split all` (mặc định).

[External GPU machine]
```bash
leap --profile configs/machine_large_gpu.yaml teacher generate --dataset chat --pids-file /path/to/pids_chat_batch01.txt --import
```
Trạng thái: EXTERNAL-HARDWARE.

**Thành công:** `teacher status` báo `n_missing: 0`; mỗi `teacher/<ds>/<pid>/` có `TEACHER_META.json`. Chạy
`check teacher-overlap --dataset <ds>` cho dataset mới. **Tiếp tục:** bệnh nhân có `done.json` được bỏ qua; batch đã
import được dùng lại từ cache.

---

## Giai đoạn 7. Huấn luyện và kiểm tra patient LoRA

- **Mục đích:** một adapter LoRA cho mỗi bệnh nhân (hàng LEAP), và 2 shared adapter (hàng Shared LoRA của Bảng 3).
- **Đầu vào:** bundle + teacher của bệnh nhân; `policy_base` đã tải. **Môi trường:** `train`. **Profile:** bắt đầu
  `machine_uit_24gb` (1 shard); nếu exit 3 thì tiếp tục **cùng lệnh** với `machine_uit_48gb` (2 shard).
- **Công thức cố định:** r 16, alpha 32, dropout 0.05, 7 module, lr 2e-4, batch 4 × grad_accum 2, 3 epoch, max_length
  2048, seed 42 — không bao giờ giảm để vừa bộ nhớ.

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- lora train --dataset forge --split dev --pids-file $LEAP_DATA_ROOT/pids_batch00
N=8; slurm/submit.sh array --array=0-$((N-1))%2 --export=ALL,LEAP_ENV=train,LEAP_NUM_SHARDS=$N -- lora train --dataset forge --split dev
slurm/submit.sh gpu --gres=shard:2 --export=ALL,LEAP_ENV=train,LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit_48gb.yaml -- lora train --dataset forge --split dev --pids <PID>
```
Trạng thái: TESTED cho 1 bệnh nhân (ví dụ); v0.4.0: bệnh nhân 491 ví dụ 14.5–14.8 GiB dưới 24 GB, không OOM; dừng ở bước
75 dưới 24 GB rồi tiếp tục dưới 48 GB: 186 update, lr giống từng bước. Dòng 3 = tiếp tục sau exit 3.

- Output: `adapters/forge/dev/<pid>/` (+ `_checkpoints/`, `training_progress.json` khi đang chạy; checkpoint mỗi 50 bước
  ở ranh giới epoch chính xác).
- Exit 3 = không vừa bộ nhớ trước khi nạp (hoặc OOM) và log nêu profile cần dùng; gửi dòng 3 với PID đó.

[UIT login node]
```bash
ls $LEAP_DATA_ROOT/adapters/forge/dev | wc -l
for P in $(cat $LEAP_DATA_ROOT/pids_forge_dev.txt); do leap lora verify --dataset forge --split dev --pid $P > /dev/null || echo "FAILED $P"; done
leap lora storage --dataset forge --n 124
```
Trạng thái: TESTED (`lora verify`); vòng lặp: DRY-RUN. **Thành công:** 124 thư mục, không có dòng `FAILED`.

**Shared LoRA (Bảng 3, 2 fold):**

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
mkdir -p $LEAP_DATA_ROOT/adapters/forge/shared
leap lora folds --dataset forge --split dev --out $LEAP_DATA_ROOT/adapters/forge/shared/folds_dev.json
for F in 0 1; do slurm/submit.sh gpu --gres=shard:2 --export=ALL,LEAP_ENV=train,LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit_48gb.yaml -- lora train-shared --dataset forge --split dev --folds $LEAP_DATA_ROOT/adapters/forge/shared/folds_dev.json --fold $F; done
```
Trạng thái: DRY-RUN (v0.4.0: 10 bước fold 0 dưới 48 GB: 19.7 GiB; chưa thử dưới 24 GB). Output:
`adapters/forge/shared/shared_fold0/`, `shared_fold1/`. Hàng này có điều kiện (`tables.table3_include_shared_lora`).

Chat / DS: cùng lệnh với `--dataset chat` / `--dataset ds` (split `all`), **sau khi** có teacher (Giai đoạn 6). Nhớ chu
trình adapter ở mục 4 (huấn luyện nhóm → policies → kiểm tra → bạn tự xóa).

---

## Giai đoạn 8. Concepts, policies, Query2doc

- **Mục đích:** concepts (mô hình gốc, 1 lần mỗi câu), policies cho từng arm, pseudo-document Query2doc.
- **Môi trường:** `infer`. **Profile:** `machine_uit_24gb`. **Thứ tự:** concepts → policies; q2d độc lập.
- Concepts và policies cần teacher summary của bệnh nhân (Chat/DS: sau Giai đoạn 6). Query2doc không cần teacher.

| Arm | Lệnh | Cần |
|---|---|---|
| `base_policy` | `policies --arm base_policy` | concepts |
| `patient_lora` (LEAP) | `policies --arm patient_lora` | concepts + adapter của từng bệnh nhân |
| `shared_lora` (Bảng 3) | `policies --arm shared_lora --folds FILE` | concepts + 2 shared adapter |

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
SEL="--run dev1 --dataset forge --split dev"
JC=$(slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- concepts $SEL)
slurm/submit.sh gpu --dependency=afterok:${JC%%;*} --export=ALL,LEAP_ENV=infer -- policies $SEL --arm base_policy
slurm/submit.sh gpu --dependency=afterok:${JC%%;*} --export=ALL,LEAP_ENV=infer -- policies $SEL --arm patient_lora
slurm/submit.sh gpu --dependency=afterok:${JC%%;*} --export=ALL,LEAP_ENV=infer -- policies $SEL --arm shared_lora --folds $LEAP_DATA_ROOT/adapters/forge/shared/folds_dev.json
for D in forge chat ds; do slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- q2d --run dev1 --dataset $D; done
```
Trạng thái: TESTED cho concepts, `base_policy`, `patient_lora`, q2d (1 bệnh nhân, ví dụ); `shared_lora`: DRY-RUN.
Với `--dataset forge` không có `--split` = mọi câu Forge (dev+test): chỉ dùng khi teacher/adapter của test đã có; mỗi run
chỉ một split (`RUN_META.json`), nên Chat/DS dùng run riêng hoặc cùng tên run với dataset khác.

[UIT login node]
```bash
R=$LEAP_DATA_ROOT/runs/dev1/forge
wc -l $R/policy/concepts.jsonl $R/policy/policies_*.jsonl $R/q2d/expansions.jsonl
jq -r '.fallback' $R/q2d/expansions.jsonl | sort | uniq -c
```
Trạng thái: DRY-RUN. **Thành công:** 1.420 dòng mỗi file (Forge dev). Tỉ lệ Query2doc fallback ≤ 0.20 và policy fallback
của patient LoRA ≤ 0.10 là ngưỡng của quy tắc quyết định (`leap decide`). **Tiếp tục:** gửi lại cùng lệnh; prompt đã có
trong generation cache không được sinh lại.

---

## Giai đoạn 9. Retrieval cho mọi hệ thống

- **Mục đích:** xếp hạng đầy đủ trong từng bệnh nhân cho mọi điều kiện Bảng 1 và Bảng 3, chấm điểm ngay.
- **Hệ thống:** `original`, `query2doc`, `leap` (= `trace_cap`), và cho Bảng 3: `concept_only`, `base_policy`,
  `shared_lora`. **Retriever:** `bm25` (CPU), `medcpt`, `hybrid` (env `infer`), `nv_embed` (env `embed442`).
  **Hệ thống công bố:** `published --system dr_ehr_large` (env `embed442`), `published --system hybrid_rag` (env
  `train`: Qwen3-Embedding-8B + Reason-ModernColBERT); hai hệ thống này chỉ có cấu hình gốc (không nhân temporal).
- **Temporal:** `--temporal off|on|both`. `both` = chấm một lần rồi xếp hạng OFF (×1.0) và ON (×1.5); file
  `<system>__<retriever>__off.jsonl` và `…__on.jsonl`. Hệ số chỉ lấy từ ngày trong câu hỏi hiện tại.
- **Đầu vào:** bundle + embedding (Giai đoạn 5); Query2doc (q2d), policies (Giai đoạn 8) cho hệ thống tương ứng.
- **Profile:** `machine_uit_24gb`. Mỗi retrieval thường < 1 GiB GPU (đo: 0.93 GiB, 12 s cho 1 bệnh nhân Hybrid).

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
for D in forge chat ds; do
  if [ $D = forge ]; then SEL="--run dev1 --dataset forge --split dev"; else SEL="--run dev1 --dataset $D"; fi
  for S in original query2doc leap; do
    slurm/submit.sh cpu -- retrieve $SEL --system $S --retriever bm25 --temporal both --score
    slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve $SEL --system $S --retriever medcpt --temporal both --score
    slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve $SEL --system $S --retriever hybrid --temporal both --score
    slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- retrieve $SEL --system $S --retriever nv_embed --temporal both --score
  done
  slurm/submit.sh gpu --export=ALL,LEAP_ENV=embed442 -- published $SEL --system dr_ehr_large --score
  slurm/submit.sh gpu --export=ALL,LEAP_ENV=train -- published $SEL --system hybrid_rag --score
done
```
Trạng thái: Hybrid cho original/query2doc/leap/base_policy: TESTED (ví dụ). BM25, MedCPT, NV-Embed, DR.EHR-large,
Hybrid RAG: TESTED ở v0.4.0 trên 1 bệnh nhân thật mỗi dataset (`GPU_FEASIBILITY.md`); quy mô đầy đủ: DRY-RUN. Hệ thống
`leap` trên Chat/DS chỉ chạy được sau khi có teacher + adapter (nếu không, câu hỏi được ghi `MISSING_INPUT`, không bao giờ
thay bằng mô hình gốc).

**Bảng 3 (Forge, Hybrid, OFF):**

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
SEL="--run dev1 --dataset forge --split dev"
for S in concept_only base_policy shared_lora; do slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve $SEL --system $S --retriever hybrid --temporal off --score; done
```
Trạng thái: `base_policy`: TESTED (ví dụ); `concept_only`, `shared_lora`: DRY-RUN.

[UIT login node]
```bash
R=$LEAP_DATA_ROOT/runs/dev1
ls $R/forge/rankings | wc -l
for f in $R/forge/scores/*.jsonl; do echo "$(basename $f) $(grep -c '"status": "ok"' $f)"; done
leap plan --run dev1 --tables table1,table3
```
Trạng thái: DRY-RUN. **Thành công:** Forge dev: 1.420 dòng `ok` mỗi file score; `plan` không còn điều kiện MISSING của
Bảng 1/3 (ngoài các hàng chờ teacher). **Tiếp tục:** cache `.npz` đã xác minh được dùng lại (`n_cached_reused`), không
tính lại.

---

## Giai đoạn 10. Reader và judge

- **Mục đích:** câu trả lời cho 8 điều kiện mỗi dataset mỗi reader: `none`, `gold`, `retrieved` × {original, query2doc,
  leap} × {off, on}; judge Prometheus cho Forge và DS (Chat là trắc nghiệm, tự chấm).
- **Reader-7B:** trên UIT, env `infer`, `machine_uit_24gb` (đo: 22.1–23.1 GiB GPU).
- **Reader-32B, judge:** không vừa shard UIT → export trên UIT, chạy `offload run` ở máy ngoài, import về.
- **Đầu vào:** rankings Hybrid (`retrieved`), gold evidence (`gold`). Mọi điều kiện của một reader dùng cùng bằng chứng.

**10a — reader-7B (UIT):**

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
for D in forge chat ds; do
  if [ $D = forge ]; then SEL="--run dev1 --dataset forge --split dev"; else SEL="--run dev1 --dataset $D"; fi
  slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_7b --cond none
  slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_7b --cond gold
  for S in original query2doc leap; do for T in off on; do
    slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_7b --cond retrieved --system $S --state $T
  done; done
done
```
Trạng thái: TESTED cho Forge (ví dụ, cả 8 điều kiện); Chat/DS: TESTED ở v0.4.0 (1 bệnh nhân); quy mô đầy đủ: DRY-RUN.
**Sau job đầu tiên:** `sacct -j <JOBID> -o JobID,MaxRSS,State` (mục 5).

**10b — reader-32B (export → máy ngoài → import).** Trên UIT cần tokenizer của reader-32B (như Bước 6.1 ở Giai đoạn 6,
model `Qwen/Qwen2.5-32B-Instruct`, revision `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`):

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
SEL="--run dev1 --dataset forge --split dev"
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer -- read $SEL --reader reader_32b --cond gold --export
ls $LEAP_DATA_ROOT/exchange/
```
Trạng thái: DRY-RUN (export path TESTED trên synthetic). Tạo `exchange/read_forge_reader_32b_gold/`. Lặp cho mọi điều
kiện (như vòng lặp 10a, thêm `--export`).

[External GPU machine]
```bash
leap models download --only reader_32b
leap --profile configs/machine_large_gpu.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_gold --tensor-parallel 1 --max-model-len 8192
leap offload verify --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_gold
```
Trạng thái: EXTERNAL-HARDWARE (v0.4.0: reader-32B bf16 tensor parallel 1 trên A100-80: 74.2–74.5 GiB, rc 0).

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/read_forge_reader_32b_gold
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer -- read --run dev1 --dataset forge --split dev --reader reader_32b --cond gold --export
```
Trạng thái: DRY-RUN. Chạy lại `read … --export` sau khi import: câu trả lời lấy từ cache và được ghi vào
`qa/reader_32b/gold.answers.jsonl` (`exported: 0` nghĩa là không còn câu thiếu).

**10c — judge Prometheus (Forge, DS).** Trên UIT cần tokenizer của judge (`prometheus-eval/prometheus-8x7b-v2.0`, revision
`2db013b60e3e91f7a06113e436410899768e8228`, như Bước 6.1):

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer -- judge --run dev1 --dataset forge --split dev --reader reader_7b --tag leap__hybrid__off --export
```
Trạng thái: DRY-RUN. Tạo `exchange/judge_forge_reader_7b_trace_cap__hybrid__off/`.

[External GPU machine]
```bash
leap models download --only judge
leap --profile configs/machine_2x80gb.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/judge_forge_reader_7b_trace_cap__hybrid__off --tensor-parallel 2 --max-model-len 4096
leap --profile configs/machine_141gb.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/judge_forge_reader_7b_trace_cap__hybrid__off --tensor-parallel 1 --max-model-len 4096
```
Trạng thái: EXTERNAL-HARDWARE (v0.4.0: H200 `machine_141gb`, 130.5 GiB, rc 0). Chỉ chạy MỘT trong hai dòng, và giữ cùng
một loại máy cho mọi batch judge (khóa execution fingerprint).

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/judge_forge_reader_7b_trace_cap__hybrid__off
slurm/submit.sh cpu --export=ALL,LEAP_ENV=infer -- judge --run dev1 --dataset forge --split dev --reader reader_7b --tag leap__hybrid__off --export
slurm/submit.sh cpu -- qa-score --run dev1 --dataset forge --split dev --reader reader_7b --tag leap__hybrid__off
jq -r '.status' $LEAP_DATA_ROOT/runs/dev1/forge/qa/reader_7b/trace_cap__hybrid__off.scored.jsonl | sort | uniq -c
```
Trạng thái: DRY-RUN. **Thành công:** mọi dòng `ok` (không còn `MISSING_JUDGE`). Chat: `read` tự ghi `scored` (trắc
nghiệm), không cần judge.

---

## Giai đoạn 11. Score, thống kê, Bảng 1–3

- **Mục đích:** chỉ số từng câu cho mọi file ranking, bootstrap theo bệnh nhân + kiểm định sign-flip + Holm, bảng
  Markdown/CSV.
- **Môi trường:** `core` (CPU). **Đầu vào:** rankings, QA scored.

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
for D in forge chat ds; do slurm/submit.sh cpu -- score --run dev1 --dataset $D; done
slurm/submit.sh cpu -- stats --run dev1
slurm/submit.sh cpu -- tables --run dev1
slurm/submit.sh cpu -- decide --run dev1
leap plan --run dev1 --full --format commands > $LEAP_DATA_ROOT/plan_dev1_commands.txt
```
Trạng thái: `score`, `tables`: TESTED (ví dụ); `stats`, `decide`: TESTED trên synthetic (fresh clone); dữ liệu đầy đủ:
DRY-RUN.

- Output: `runs/dev1/tables/tables.md`, `table1.csv`, `table2.csv`, `table3.csv`, `stats.json`. Ô chưa chạy hiện
  `MISSING`; `*` = thiếu một phần câu hỏi. Hàng LEAP hiện là "LEAP + <retriever>".
- `leap decide` áp dụng quy tắc nghiên cứu Forge dev (GO / REVIEW / STOP) từ `evaluation.decision`.

---

## 6. Danh sách kiểm tra mức độ sẵn sàng

| Hạng mục | Trạng thái |
|---|---|
| **Sẵn sàng ngay** | mã nguồn + test (118 passed + guide checks), 4 archive (đã kiểm tra SHA256), dữ liệu Forge/Chat/DS, teacher Forge dev 124, MedCPT + BM25 Forge/DS, pipeline LEAP 1 bệnh nhân đã chạy thật dưới ngân sách 24 GB |
| **Cần tải** | mô hình (`leap models download --only …`, ≈86.6 GB cho các mô hình chạy trên UIT); môi trường `infer`/`train`/`embed442` |
| **Cần tiền xử lý** | index Chat theo section + import lại Chat; embedding NV-Embed-v2 / DR.EHR-large / Qwen3 cho 3 dataset |
| **Cần sinh teacher** | 705 Forge test, 967 Chat, 70 DS (GPU 1 × 80 GB / 2 × 80 GB ngoài UIT) |
| **GPU 24 GB (1 shard)** | embedding, Hybrid RAG (Qwen3 có thể cần 48 GB), concepts/policies/Query2doc, reader-7B, patient LoRA |
| **GPU 48 GB (2 shard)** | tiếp tục LoRA sau exit 3, shared LoRA, Qwen3 nếu vượt 24 GB |
| **GPU lớn hơn (ngoài UIT)** | teacher (≥ 74 GiB), reader-32B (≈ 74.5 GiB), judge (≈ 130 GiB hoặc 2 × 80 GB) |
| **Chưa kiểm tra** | mọi thứ trên sm_120 thật; RAM cgroup của UIT với vLLM (`sacct MaxRSS`); DATA2 |

**Thiết lập nghiên cứu còn OPEN — phải đóng băng trên dev TRƯỚC mọi lần chạy held-out** (không được đổi trong gói này;
khi đóng băng: sửa manifest, xóa khỏi `open_settings`, đặt `status: frozen`, chạy `leap config validate-strict`, dùng
`--run` mới):

| Khóa | Giá trị hiện tại (dev) | Quyết định cần làm |
|---|---|---|
| `retrieval.query_encoder_max_tokens` | 64 | một trong 64/128/192/256/512 (so 64 với 192 trên dev) |
| `retrieval.query_field_budget` | null | ngân sách token theo trường (question/history/expansion) hay không |
| `retrieval.single_component_normalization` | minmax | minmax hay shift_min |
| `temporal.boundary_rules` | explicit_v1 | explicit_v1 hay legacy_preflight |
| `query2doc.variant` | v1_chat_fewshot | v1_chat_fewshot hay v3_no_default_system (xem tỉ lệ fallback) |
| `lora.budget.rule` | epochs (3) | epochs / tokens / legacy_step_cap |
| `lora.adapter_save_dtype` | float32 | float32 hay bfloat16 (giảm nửa dung lượng) |
| `teacher_overlap.threshold` | 0.8 | ngưỡng loại biểu thức trùng câu hỏi benchmark |
| `splits.chat` | chưa có | split dev/test cho Chat |
| `splits.ds` | chưa có | split dev/test cho DS |
| `readers.answer_line_patterns` | ["final answer"] | mẫu dòng trả lời |
| `judge.seed_rule` | input_hash | input_hash hay shuffled_index |
| `tables.table3_include_shared_lora` | conditional | conditional / yes / no |
| `published_systems.dr_ehr_large.max_length` (khuyến nghị) | 1024 (điều chỉnh; model card 512) | giữ 1024 hay về 512; ghim revision tokenizer NV-Embed-v2 mà mã DR.EHR tải |

**Mọi thí nghiệm có chạy được bằng lệnh `leap` theo từng giai đoạn mà không sửa Python không? Có** — mọi điều kiện của
Bảng 1 (78), Bảng 2 (48) và Bảng 3 (5 hàng) có lệnh CLI (`leap plan --full`). Điều kiện: GPU ngoài cho teacher /
reader-32B / judge, và các thiết lập OPEN được đóng băng bằng cách sửa manifest (không sửa mã).

---

## 7. Xử lý sự cố

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `ZMQError: Operation not supported` khi vLLM khởi động | socket IPC của vLLM trên ổ mạng | `export VLLM_RPC_BASE_PATH=/tmp` (v0.5.0 tự đặt nếu chưa có) |
| exit 3, "resource error" | không vừa ngân sách GPU của profile | dùng profile được nêu trong thông báo (LoRA: cùng lệnh với `machine_uit_48gb`, `--gres=shard:2`) |
| exit 2, `StaleCacheError` | đầu vào đổi hoặc output bị sửa | xóa đúng file được nêu hoặc dùng `--force`; không bao giờ dùng lại âm thầm |
| exit 2, `ExecMismatchError` | resume dưới GPU/profile/phiên bản khác | resume bằng profile cũ, hoặc `--run` mới |
| exit 2, "run directory … was created with split=…" | một run = một split + một science hash | dùng `--run` mới |
| exit 2, `private manifest '…' not found` | chưa cài archive hoặc `LEAP_MANIFESTS` sai | chạy `data setup`, kiểm tra `$LEAP_DATA_ROOT/manifests` |
| "leap: warning: both LEAP_X and TRACECAP_X …" | biến cũ trong `~/.bashrc` khác biến mới | xóa dòng `TRACECAP_*` cũ |
| job bị kill, State `OUT_OF_MEMORY` | RAM > 16 GB (vLLM khởi động) | gửi `sacct -o JobID,MaxRSS,State`; không tự tăng `--mem` quá 16G |
| `models download` dừng: thiếu dung lượng | < 23.3 GiB trống ở `hf_home` | dọn `hf/`, dùng `--only`, hoặc `LEAP_HF_HOME` trên DATA2 (nếu được phép) |
| `environment …/envs/<env> missing` | chưa cài môi trường | `scripts/setup_uit.sh <env>` |

Lệnh trợ giúp: `leap --help`, `leap <lệnh> --help`, `docs/CLI_REFERENCE.md`; `trace-cap` cho cùng kết quả.
