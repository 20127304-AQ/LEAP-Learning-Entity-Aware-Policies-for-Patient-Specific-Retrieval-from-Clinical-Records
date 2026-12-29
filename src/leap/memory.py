"""GPU / RAM resource profiles, pre-load memory checks and memory measurement (v0.4.0 Part C).

ONE unit system: every budget and every measurement is in GiB (2^30 bytes); keys end in `_gib`.
1 GB (10^9 bytes) = 0.931 GiB. The UIT RTX PRO 6000 Blackwell exposes 97,887 MiB = 95.59 GiB; a quarter (one Slurm
`shard`) is ~23.90 GiB and a half ~47.80 GiB.

Hardware settings live in the machine profile (`configs/machine_*.yaml`, section `resources:`); they are NOT part of
the science hash and can never change a scientific setting (recipe, max_tokens, context, precision). If a workload
does not fit the active profile the command stops BEFORE loading the model with exit code 3 and names the profile to
use (`ResourceError`); it never shrinks a batch recipe, a context or a generation budget to make something fit.

Budget enforcement (same number everywhere):
  * torch workloads (embedding, ColBERT, LoRA): torch.cuda.set_per_process_memory_fraction(budget_gib / total_gib)
    (the CUDA context, ~0.5-1 GiB, lives OUTSIDE the allocator cap; the profiles leave headroom for it);
  * vLLM workloads: gpu_memory_utilization = budget_gib / total_gib (unless resources.vllm_gpu_memory_utilization).
Measurement (`GpuMonitor`): torch peak allocated / reserved, device memory used from nvidia-smi / NVML (includes the
CUDA context and vLLM worker processes) sampled by a background thread, and the peak RSS of the process tree.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

from .common import TraceCapError

GIB = 2 ** 30
GB_TO_GIB = 1e9 / GIB            # 0.9313
RTX_PRO_6000_MIB = 97887         # nvidia-smi memory.total of the UIT RTX PRO 6000 Blackwell (96 GB card)
RTX_PRO_6000_GIB = RTX_PRO_6000_MIB / 1024.0          # 95.59 GiB
SHARD_GIB = RTX_PRO_6000_GIB / 4.0                     # 23.90 GiB (one --gres=shard:1 if the card is split in 4)
EXIT_RESOURCE = 3

# Shipped profiles in increasing size (name -> file); used to name the profile that fits a workload.
PROFILE_ORDER = (("uit_24gb", "configs/machine_uit_24gb.yaml"), ("uit_48gb", "configs/machine_uit_48gb.yaml"),
                 ("large_gpu", "configs/machine_large_gpu.yaml"), ("2x80gb", "configs/machine_2x80gb.yaml"),
                 ("141gb", "configs/machine_141gb.yaml"))
PROFILE_BUDGET_GIB = {"uit_24gb": (22.0, 1), "uit_48gb": (45.0, 1), "large_gpu": (74.0, 1), "2x80gb": (74.0, 2),
                      "141gb": (130.0, 1)}

# Minimum per-GPU allocator budget (GiB) each workload needs with the SHIPPED recipe and settings, at tensor parallel 1
# (vLLM entries: weights + activations + the KV cache for one max-length request). 'source' = measured on Modal in
# v0.4.0 (Part B/C, evidence/) or estimated from parameter counts (bf16 = 2 bytes / parameter).
WORKLOAD_GIB: Dict[str, Tuple[float, str]] = {
    "embed:medcpt": (1.0, "estimated: 2 x 110M parameters"),
    "embed:nv_embed": (18.0, "measured C1: peak 17.01 GiB allocated at batch 4, torch 2.8.0+cu128 (15.94 GiB with torch 2.2.0)"),
    "embed:dr_ehr": (18.0, "measured C1: peak 17.01 GiB allocated at batch 4, torch 2.8.0+cu128 (NV-Embed-v2 architecture)"),
    "embed:qwen3": (17.0, "measured B3: Qwen3-Embedding-8B bf16 (15.3 GiB weights) + batch 8"),
    "hybrid_rag": (18.0, "measured B3: Qwen3-Embedding-8B + Reason-ModernColBERT loaded together"),
    "train:lora": (20.0, "measured C3: device peak 14.8 GiB (491-example patient), 19.7 GiB (shared LoRA smoke), recipe 4 x 2"),
    "vllm:policy": (10.0, "estimated minimum (5.8 GiB weights + KV for 4096 tokens); measured C2: runs under the 22 GiB budget (22.5 GiB device)"),
    "vllm:reader_7b": (18.0, "estimated minimum (14.2 GiB weights + KV for 8192 tokens); measured C2: runs under the 22 GiB budget (22.1-23.1 GiB device)"),
    "vllm:reader_32b": (66.0, "estimated minimum (61.0 GiB weights + KV for 8192 tokens); measured C5: runs at the 74 GiB budget on 1 x A100-80"),
    "vllm:teacher": (66.0, "estimated minimum (61.07 GiB weights measured C4 + KV); 74 GiB on 1 x A100-80 = 43,856 KV tokens (C4)"),
    "vllm:judge": (90.0, "estimated minimum (87 GiB weights + KV for 4096 tokens); measured C5: runs at the 130 GiB budget on 1 x H200"),
}
VLLM_MODEL_WORKLOAD = {"policy_base": "vllm:policy", "q2d": "vllm:policy", "reader_7b": "vllm:reader_7b",
                       "reader_32b": "vllm:reader_32b", "teacher": "vllm:teacher", "judge": "vllm:judge"}
WEIGHTS_GIB = {"vllm:policy": 5.8, "vllm:reader_7b": 14.2, "vllm:reader_32b": 61.0, "vllm:teacher": 61.0,
               "vllm:judge": 87.0}


class ResourceError(TraceCapError):
    """Workload does not fit the active machine profile / the visible GPU (CLI exit code 3)."""
    exit_code = EXIT_RESOURCE


# ------------------------------------------------------------------ profile access
def _r(S, key: str, default=None):
    return S.p(f"resources.{key}", default) if hasattr(S, "p") else default


def profile_name(S) -> str:
    return str(S.p("profile", "unknown")) if hasattr(S, "p") else "unknown"


def budget_gib(S) -> Optional[float]:
    v = _r(S, "gpu_budget_gib")
    return float(v) if v else None


def tensor_parallel(S, default: int = 1) -> int:
    return int(_r(S, "tensor_parallel") or default)


def required_gib(workload: str, tp: int = 1) -> float:
    need, _ = WORKLOAD_GIB.get(workload, (0.0, ""))
    w = WEIGHTS_GIB.get(workload)
    if w and tp > 1:                                    # weights are split across GPUs; activations/KV are not halved
        return round(need - w + w / tp, 1)
    return need


def fitting_profile(workload: str) -> Optional[str]:
    for name, path in PROFILE_ORDER:
        b, tp = PROFILE_BUDGET_GIB[name]
        if b >= required_gib(workload, tp):
            return f"{path} (resources.gpu_budget_gib {b}, tensor_parallel {tp})"
    return None


def _torch_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            return torch
    except Exception:  # noqa: BLE001
        pass
    return None


def device_memory_gib(device: int = 0) -> Optional[Tuple[float, float]]:
    """(free_gib, total_gib) of a CUDA device via torch.cuda.mem_get_info, or None without CUDA."""
    t = _torch_cuda()
    if t is None:
        return None
    free, total = t.cuda.mem_get_info(device)
    return free / GIB, total / GIB


def vllm_utilization(S, total_gib: Optional[float] = None) -> Optional[float]:
    """vLLM gpu_memory_utilization derived from the SAME budget (or the explicit profile override)."""
    v = _r(S, "vllm_gpu_memory_utilization")
    if v:
        return float(v)
    b = budget_gib(S)
    if not b:
        return None
    if total_gib is None:
        dm = device_memory_gib()
        if dm is None:
            return None
        total_gib = dm[1]
    return round(min(0.95, b / total_gib), 4)


# ------------------------------------------------------------------ the pre-load check
def preflight(S, workload: str, *, tp: Optional[int] = None, enforce: bool = True, device: int = 0,
              extra_need_gib: float = 0.0) -> dict:
    """Check BEFORE loading a model: (1) the workload's known requirement fits the profile budget, (2) the visible free
    GPU memory covers the budget. Raises ResourceError (exit 3) naming the profile to use. With `enforce`, torch
    workloads are capped at budget/total via set_per_process_memory_fraction. Without CUDA (CPU / synthetic) it only
    records the profile. Returns a dict for the stage metadata."""
    tp = int(tp or tensor_parallel(S))
    b = budget_gib(S)
    need = round(required_gib(workload, tp) + extra_need_gib, 1)
    info = {"workload": workload, "profile": profile_name(S), "budget_gib": b, "tensor_parallel": tp,
            "required_gib": need, "requirement_source": WORKLOAD_GIB.get(workload, (0, "unknown"))[1]}
    if enforce and _r(S, "enforce_memory_fraction") is False:
        enforce = False
    if b is not None and need > b:
        hint = fitting_profile(workload) if not extra_need_gib else None
        raise ResourceError(
            f"{workload} needs >= {need} GiB per GPU (tensor_parallel {tp}) but profile '{profile_name(S)}' allows "
            f"resources.gpu_budget_gib = {b} GiB. Use " + (hint or "a profile with a larger budget / more GPUs") +
            " (LEAP_PROFILE=...). Scientific settings are never reduced to fit.")
    dm = device_memory_gib(device)
    if dm is None:
        info["device"] = None
        return info
    free, total = dm
    info.update(device_free_gib=round(free, 2), device_total_gib=round(total, 2))
    if b is not None and free + 1e-6 < b:
        raise ResourceError(
            f"visible free GPU memory {free:.2f} GiB (of {total:.2f} GiB) < profile '{profile_name(S)}' budget {b} GiB "
            f"for {workload}. Wait for a free device, request the GPU size of a smaller-budget profile only if the "
            f"workload fits it (needs {need} GiB), or use " + (fitting_profile(workload) or "a larger profile") + ".")
    t = _torch_cuda()
    if enforce and b is not None and t is not None and not workload.startswith("vllm:"):
        frac = min(1.0, b / total)
        t.cuda.set_per_process_memory_fraction(frac, device)
        info["memory_fraction"] = round(frac, 4)
    if workload.startswith("vllm:"):
        info["vllm_gpu_memory_utilization"] = vllm_utilization(S, total)
    try:
        info["device_name"] = t.cuda.get_device_name(device) if t else None
    except Exception:  # noqa: BLE001
        pass
    LAST[workload] = info
    return info


LAST: Dict[str, dict] = {}      # last preflight result per workload (recorded in stage metadata)


# ------------------------------------------------------------------ measurement
def _tree_rss_gib(root_pid: int, field: str = "VmRSS:") -> float:
    """Sum of a /proc status field (VmRSS = total resident; RssAnon = anonymous, i.e. not reclaimable file pages such as
    mmap'd safetensors) over the process and all its descendants (vLLM runs engine workers as child processes)."""
    kids: Dict[int, List[int]] = {}
    rss: Dict[int, int] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            with open(f"/proc/{d}/status") as f:
                for line in f:
                    if line.startswith(field):
                        rss[int(d)] = int(line.split()[1]) * 1024
                        break
            if field == "RssAnon:" and int(d) not in rss:      # sandboxes without RssAnon: resident - shared (statm)
                with open(f"/proc/{d}/statm") as f:
                    v = f.read().split()
                rss[int(d)] = max(0, int(v[1]) - int(v[2])) * os.sysconf("SC_PAGE_SIZE")
            kids.setdefault(ppid, []).append(int(d))
        except Exception:  # noqa: BLE001
            continue
    tot, todo = 0, [root_pid]
    while todo:
        p = todo.pop()
        tot += rss.get(p, 0)
        todo += kids.get(p, [])
    return tot / GIB


def nvml_used_gib() -> List[float]:
    """Device memory used per visible GPU from nvidia-smi (includes CUDA contexts of every process on the device)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        vals = [float(x) / 1024.0 for x in out.split()]
        if vis and all(v.strip().isdigit() for v in vis.split(",")):
            idx = [int(v) for v in vis.split(",")]
            vals = [vals[i] for i in idx if i < len(vals)]
        return vals
    except Exception:  # noqa: BLE001
        return []


class GpuMonitor:
    """Context manager: samples nvidia-smi device memory and process-tree RSS every `interval` s.
    report() -> {peak_allocated_gib, peak_reserved_gib, peak_device_used_gib (NVML, includes the CUDA context and child
    processes), baseline_device_used_gib, peak_process_device_gib (= peak - baseline), peak_rss_gib, budget_gib,
    gpu_slice_gib, within_gpu_slice, ram_budget_gib, within_ram_budget}."""

    def __init__(self, S=None, interval: float = 0.5, reset_torch_peaks: bool = True, root_pid: Optional[int] = None):
        self.S, self.interval, self.reset = S, interval, reset_torch_peaks
        self.root_pid = root_pid            # process tree measured for RSS (default: this process); may be set later
        self.peak_dev: List[float] = []
        self.peak_rss = 0.0
        self.peak_anon = 0.0
        self._stop = threading.Event()
        self.base = nvml_used_gib()

    def _loop(self):
        while not self._stop.is_set():
            u = nvml_used_gib()
            if u:
                self.peak_dev = [max(a, b) for a, b in zip(self.peak_dev, u)] if self.peak_dev else u
            rp = self.root_pid or os.getpid()
            self.peak_rss = max(self.peak_rss, _tree_rss_gib(rp))
            self.peak_anon = max(self.peak_anon, _tree_rss_gib(rp, "RssAnon:"))
            self._stop.wait(self.interval)

    def __enter__(self):
        t = _torch_cuda()
        if t is not None and self.reset:
            t.cuda.reset_peak_memory_stats()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=5)
        self.seconds = time.time() - self.t0
        return False

    def report(self) -> dict:
        t = _torch_cuda()
        rep = {"peak_allocated_gib": None, "peak_reserved_gib": None}
        if t is not None:
            rep["peak_allocated_gib"] = round(t.cuda.max_memory_allocated() / GIB, 2)
            rep["peak_reserved_gib"] = round(t.cuda.max_memory_reserved() / GIB, 2)
        rep["peak_device_used_gib"] = [round(x, 2) for x in self.peak_dev]
        rep["baseline_device_used_gib"] = [round(x, 2) for x in self.base]
        rep["peak_rss_gib"] = round(self.peak_rss, 2)
        rep["peak_rss_anon_gib"] = round(self.peak_anon, 2)          # what a cgroup cannot reclaim
        rep["seconds"] = round(getattr(self, "seconds", 0.0), 1)
        if self.S is not None:
            b = budget_gib(self.S)
            ram = _r(self.S, "ram_budget_gib")
            rep["budget_gib"], rep["ram_budget_gib"] = b, ram
            sl = _r(self.S, "gpu_slice_gib")
            rep["gpu_slice_gib"] = sl
            if sl and self.peak_dev:
                # process share of the device = peak used - used before the workload started (other tenants)
                used = max(p - (self.base[i] if i < len(self.base) else 0.0) for i, p in enumerate(self.peak_dev))
                rep["peak_process_device_gib"] = round(used, 2)
                rep["within_gpu_slice"] = used <= float(sl)
            if ram:
                rep["within_ram_budget"] = self.peak_rss <= float(ram)
                rep["within_ram_budget_anon"] = self.peak_anon <= float(ram)
        return rep


def apply_resource_environment(S) -> Dict[str, str]:
    """Environment derived from the profile; must run before CUDA is initialised (config.apply_environment calls it)."""
    env = {}
    if _r(S, "expandable_segments"):
        cur = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments" not in cur:
            env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(x for x in (cur, "expandable_segments:True") if x)
    th = _r(S, "cpu_threads")
    if th:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env.setdefault(v, str(int(th)))
    os.environ.update(env)
    return env


def vllm_kernel_kwargs(S) -> dict:
    """Hardware-only vLLM engine kwargs from the profile (resources.vllm_flashinfer_autotune; null = vLLM default).
    Measured v0.4.0 C2: with autotune on, vLLM 0.33.0 start-up warm-up transiently used ~2x the budget
    (reader-7B: 47.7 GiB device peak for a 22 GiB budget; steady state 22.8 GiB)."""
    v = _r(S, "vllm_flashinfer_autotune")
    return {} if v is None else {"enable_flashinfer_autotune": bool(v)}


def vllm_spawn_environment() -> Optional[str]:
    """Remove expandable_segments from PYTORCH_CUDA_ALLOC_CONF before a vLLM engine is spawned (the engine process
    inherits the environment). Measured v0.4.0 C2: with expandable_segments:True, vLLM 0.33.0 start-up transiently used
    46.9 GiB for a 22 GiB budget (reader-7B on A100-80; 22.1 GiB without it). expandable_segments therefore applies to
    torch workloads (embeddings, ColBERT, LoRA) only. Returns the removed setting (None if nothing changed)."""
    cur = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" not in cur:
        return None
    keep = [x for x in cur.split(",") if x and not x.startswith("expandable_segments")]
    if keep:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(keep)
    else:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    return cur
