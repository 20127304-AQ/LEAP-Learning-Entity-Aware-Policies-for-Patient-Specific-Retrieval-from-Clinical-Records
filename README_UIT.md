# LEAP Portable UIT Package — Bắt đầu nhanh trên UIT (v0.5.0)

> **Tài liệu chính cho UIT là [`LEAP_SETUP_AND_EXPERIMENT_GUIDE.md`](LEAP_SETUP_AND_EXPERIMENT_GUIDE.md)** (cây thư mục, dung lượng, chuyển file, ví dụ hoàn chỉnh 1 bệnh nhân, từng giai đoạn thí nghiệm). Tra cứu chi tiết: [`EXPERIMENT_RUNBOOK.md`](EXPERIMENT_RUNBOOK.md). Danh sách file cần có: [`TRANSFER_LIST.md`](TRANSFER_LIST.md) §0. Tham số: `docs/CLI_REFERENCE.md`.
>
> LEAP = Learning Entity-Aware Policies (tên cũ TRACE-CAP). Lệnh `trace-cap`, biến `TRACECAP_*` và `import tracecap` vẫn chạy (bí danh); khi cả `LEAP_*` và `TRACECAP_*` cùng được đặt, `LEAP_*` được dùng.

## Bắt đầu nhanh (1 trang)

[UIT login node]
```bash
git clone <REPO_URL> ~/LEAP
export LEAP_PROJECT_ROOT=~/LEAP
export LEAP_DATA_ROOT=~/data/leap                  # vùng DATA 100 GB (không phải HOME 20 GB)
export LEAP_PROFILE=$LEAP_PROJECT_ROOT/configs/machine_uit_24gb.yaml
mkdir -p "$LEAP_DATA_ROOT"/{incoming,slurm_logs,tmp}
cd $LEAP_PROJECT_ROOT
scripts/setup_uit.sh core
scripts/validate.sh                                # kết thúc bằng: ALL VALIDATION STEPS PASSED
```

Kiểm tra GPU bên trong Slurm (driver phải >= 580 cho môi trường `infer`):

[UIT Slurm job]
```bash
srun --gres=shard:1 --cpus-per-task=4 --mem=8G --time=02:00:00 --pty bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
source $LEAP_DATA_ROOT/envs/core/bin/activate
leap doctor --synthetic-test > $LEAP_DATA_ROOT/doctor.json
exit
```

### Ví dụ copy-paste: dữ liệu Forge dev → kết quả Hybrid OFF/ON đã chấm điểm

Điều kiện: đã cài archive (`DATASET_SETUP.md`), đã tạo môi trường `infer`, đã tải MedCPT.

[UIT login node]
```bash
cd $LEAP_PROJECT_ROOT
slurm/submit.sh cpu -- data validate --dataset forge --strict
slurm/submit.sh gpu --export=ALL,LEAP_ENV=infer -- retrieve --run dev1 --dataset forge --split dev --system original --retriever hybrid --temporal both --score
slurm/submit.sh cpu -- tables --run dev1 --tables table1
```
Kết quả: `$LEAP_DATA_ROOT/runs/dev1/forge/rankings/original__hybrid__off.jsonl`, `.../scores/original__hybrid__off.jsonl` (và `__on`), `runs/dev1/tables/tables.md`. Kiểm tra: `grep -c '"status": "ok"' $LEAP_DATA_ROOT/runs/dev1/forge/scores/original__hybrid__off.jsonl` cho ra **1420**.

### GPU trên UIT: profile
- `configs/machine_uit_24gb.yaml` (1 shard, ngân sách 22.0 GiB): embedding, Hybrid RAG, concepts/policies/Query2doc, reader-7B, LoRA.
- `configs/machine_uit_48gb.yaml` (2 shard, 45.0 GiB): tiếp tục LoRA khi hết bộ nhớ (cùng lệnh, cùng công thức).
- `configs/machine_large_gpu.yaml`, `configs/machine_2x80gb.yaml`, `configs/machine_141gb.yaml`: reader-32B, teacher, judge — chạy ngoài UIT qua export/offload (`TRANSFER_LIST.md` §5).
- Không đủ bộ nhớ: lệnh dừng TRƯỚC khi nạp mô hình, mã thoát 3, và nêu profile cần dùng. Chi tiết: `GPU_COMPATIBILITY.md`, `GPU_FEASIBILITY.md`.
