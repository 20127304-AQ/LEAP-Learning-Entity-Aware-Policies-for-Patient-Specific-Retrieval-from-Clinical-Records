#!/usr/bin/env python3
"""LEAP Portable Package v0.4.0 — generate PARAMETER_MATRIX.md and COMMAND_GUIDE.md from the code.

PARAMETER_MATRIX.md: every parameter (CLI flags per subcommand, research-manifest keys, machine-profile keys, hard-coded
constants, known gaps) with its class (CLI | manifest | profile | hardcoded | missing | ignored | untested), the file:line
where it is defined / read, and the tests that reference it. Lines are located by scanning the sources, so the matrix is
regenerated (and checked by `scripts/gen_reference.py --check`) whenever the code moves.
COMMAND_GUIDE.md: copy-paste commands for every Table 1/2/3 condition on all three datasets, produced by the same
`runs.plan()` that `leap plan --full` prints (setup, teacher, LoRA, generation, export/offload for reader_32b and the
judge, tables).
"""
from __future__ import annotations

import ast
import copy
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
SRC = os.path.join(ROOT, "src", "leap")


def _src_lines():
    out = {}
    for f in sorted(os.listdir(SRC)):
        if f.endswith(".py"):
            out[f"src/leap/{f}"] = open(os.path.join(SRC, f), encoding="utf-8").read().splitlines()
    return out


def _tests():
    d = os.path.join(ROOT, "tests")
    return {f: open(os.path.join(d, f), encoding="utf-8").read() for f in sorted(os.listdir(d)) if f.endswith(".py")}


def _tested(token: str, tests: dict) -> str:
    hits = [f.replace("test_", "").replace(".py", "") for f, t in tests.items() if token in t]
    return ", ".join(hits)


def _key_regex(key: str):
    parts = key.split(".")
    return re.compile(r"[\"']" + r"\.".join(re.escape(p) if i in (0, len(parts) - 1) else r"(?:" + re.escape(p) + r"|\{[^}]+\})"
                                            for i, p in enumerate(parts)) + r"[\"']")


INDIRECT = {   # keys read through a computed prefix / whole mapping: key -> snippet locating the read
    "published_systems.nv_embed.max_length": 'cfg = settings.m("published_systems." + ("nv_embed" if kind == "nv_embed" else "dr_ehr_large"))',
    "published_systems.nv_embed.query_prefix": 'cfg = settings.m("published_systems." + ("nv_embed" if kind == "nv_embed" else "dr_ehr_large"))',
    "published_systems.dr_ehr_large.query_prefix": 'cfg = settings.m("published_systems." + ("nv_embed" if kind == "nv_embed" else "dr_ehr_large"))',
    "published_systems.dr_ehr_large.max_length": 'cfg = settings.m("published_systems." + ("nv_embed" if kind == "nv_embed" else "dr_ehr_large"))',
    "evaluation.families.temporal_secondary": 'fam = families or S.m("evaluation.families")',
    "evaluation.families.primary": 'fam = families or S.m("evaluation.families")',
}


def _read_sites(key: str, lines: dict, max_n: int = 4):
    if key in INDIRECT:
        hits = [f"{f.split('/')[-1]}:{i}" for f, ls in lines.items() for i, l in enumerate(ls, 1) if INDIRECT[key] in l]
        if not hits:
            raise SystemExit(f"INDIRECT snippet for {key} not found (update scripts/gen_matrix_guide.py)")
        return hits[:max_n]
    rx = _key_regex(key)
    parts = key.split(".")
    hits = []
    for f, ls in lines.items():
        if f.endswith("config.py") and key in ("label", "status", "open_settings", "manifest_version"):
            pass
        for i, l in enumerate(ls, 1):
            if rx.search(l) or f'"{key}"' in l:
                hits.append(f"{f.split('/')[-1]}:{i}")
    if not hits and len(parts) > 1:                       # parent mapping read, child accessed by name
        for f, ls in lines.items():
            txt = "\n".join(ls)
            for j in range(len(parts) - 1, 0, -1):
                parent = ".".join(parts[:j])
                if f'"{parent}"' in txt and all(f'"{r}"' in txt or f"'{r}'" in txt for r in parts[j:]):
                    for i, l in enumerate(ls, 1):
                        if f'"{parent}"' in l:
                            hits.append(f"{f.split('/')[-1]}:{i}")
                            break
                    break
    return hits[:max_n]


# ------------------------------------------------------------------------------------------------ CLI flags
def _cli_def_lines():
    """flag -> {subcommand: line} from build_parser; helpers (_sel, _pidargs) -> line."""
    ls = open(os.path.join(SRC, "cli.py"), encoding="utf-8").read().splitlines()
    helper, cur, per, in_helper = {}, None, {}, None
    for i, l in enumerate(ls, 1):
        m = re.match(r"def (_sel|_pidargs)\(", l)
        if m:
            in_helper = m.group(1)
            continue
        if re.match(r"def ", l):
            in_helper = None
        m = re.search(r"sp\.add_parser\(\"([\w-]+)\"", l)
        if m:
            cur = [m.group(1)]
        m = re.search(r"for name, fn, hlp in \(\(\"([\w-]+)\".*\(\"([\w-]+)\"", l)
        if m:
            cur = [m.group(1), m.group(2)]
        m = re.search(r"for name, fn, hlp in \(\(\"([\w-]+)\"", l)
        if m and not re.search(r"\(\"([\w-]+)\".*\(\"([\w-]+)\"", l):
            nxt = re.search(r"\(\"([\w-]+)\"", ls[i]) if i < len(ls) else None
            cur = [m.group(1)] + ([nxt.group(1)] if nxt else [])
        for fl in re.findall(r"add_argument\(\"(--[\w-]+|[a-z_]+)\"", l):
            if in_helper:
                helper.setdefault(fl, f"cli.py:{i} ({in_helper})")
            elif cur:
                for c in cur:
                    per.setdefault(c, {}).setdefault(fl, f"cli.py:{i}")
            else:
                per.setdefault("(global)", {}).setdefault(fl, f"cli.py:{i}")
        for h in ("_sel", "_pidargs"):
            if re.search(rf"\b{h}\(p\b", l) and cur and not in_helper:
                for c in cur:
                    per.setdefault(c, {}).setdefault(f"__{h}", f"cli.py:{i}")
    return per, helper


def cli_rows(tests):
    from leap.cli import build_parser
    P = build_parser()
    per, helper = _cli_def_lines()
    sub = [a for a in P._actions if a.__class__.__name__ == "_SubParsersAction"][0]
    rows = []
    for name, sp in [("(global)", P)] + list(sub.choices.items()):
        for a in sp._actions:
            if a.__class__.__name__ in ("_HelpAction", "_SubParsersAction", "_VersionAction"):
                continue
            fl = a.option_strings[0] if a.option_strings else a.dest
            where = per.get(name, {}).get(fl) or helper.get(fl) or "?"
            if where == "?":
                raise SystemExit(f"cannot locate the definition of {name} {fl} in cli.py")
            dflt = "" if a.default in (None, False, argparse_suppress()) else repr(a.default)
            ch = ", ".join(str(c) for c in a.choices if c is not None) if a.choices else ""
            t = _tested(fl if fl.startswith("--") else f'"{fl}"', tests) if fl.startswith("--") else _tested(name, tests)
            cls = "CLI" if t else "CLI (untested)"
            rows.append((f"`{name}`", f"`{fl}`", cls, dflt.replace("|", "\\|"), ch.replace("|", "\\|"), where, t or "—"))
    return rows


def argparse_suppress():
    import argparse
    return argparse.SUPPRESS


# ------------------------------------------------------------------------------------------------ constants
CURATED = [   # (name, snippet that must exist in the file, file, class, note)
    ("reader decoding temperature/seed", 'return {"temperature": 0.0, "max_tokens": int(S.m("readers.max_new_tokens")), "stop": None, "seed": 0}',
     "qa.py", "hardcoded", "greedy reader decoding (manifest readers.decoding = greedy documents it)"),
    ("Query2doc decoding temperature/seed", 'dec = {"temperature": 0.0, "max_tokens": int(S.m("query2doc.max_new_tokens"))',
     "pipeline.py", "hardcoded", "greedy (manifest query2doc.decoding = greedy)"),
    ("concept/policy stop tokens", '"stop": ["<|im_end|>", "<|endoftext|>"]', "pipeline.py", "hardcoded", "Qwen2.5 end tokens"),
    ("MedCPT article max_length", 'max_length=512).to(self.model.device)', "encoders.py", "hardcoded", "index build (MedCPT card)"),
    ("judge max_model_len", 'gen = _gen(S, a, "judge", max_model_len=4096,', "cli.py", "hardcoded", "local judge engine only (normally exported)"),
    ("policy/q2d vLLM max_model_len", 'def _gen(S, a, model_key: str, enable_lora: bool = False, max_model_len: int = 4096,',
     "cli.py", "hardcoded", "Qwen2.5-3B engine context"),
    ("LoRA serving rank/slots", 'max_lora_rank: int = 16, max_loras: int = 2', "generation.py", "hardcoded", "vLLM LoRA engine; rank = lora.recipe.r"),
    ("vLLM memory utilisation", 'return round(min(0.95, b / total_gib), 4)', "memory.py", "profile",
     "derived from resources.gpu_budget_gib / device GiB (or resources.vllm_gpu_memory_utilization)"),
    ("workload memory requirements", "WORKLOAD_GIB: Dict[str, Tuple[float, str]] = {", "memory.py", "hardcoded",
     "per-workload minimum GiB used by the pre-load check (measured on Modal or estimated from parameter counts)"),
    ("shipped profile budgets", "PROFILE_BUDGET_GIB = {", "memory.py", "hardcoded",
     "mirror of the shipped profiles (tested equal) used to name the profile that fits"),
    ("GPU test tolerance", "GPU_TEST_MIN_COSINE = 0.999", "doctor.py", "hardcoded",
     "doctor --gpu-test: projected-cosine tolerance vs the shipped reference fingerprints"),
    ("generative execution lock fields", "GEN_LOCK_FIELDS = (", "execfp.py", "hardcoded",
     "output-affecting execution settings locked per run + stage (C6)"),
    ("Qwen3 max_length default", "QWEN3_MAX_LENGTH_DEFAULT = 8192", "encoders.py", "hardcoded",
     "optional manifest key published_systems.hybrid_rag.qwen3_max_length (absent; validator allows only 8192)"),
    ("encoder batch sizes", "device: Optional[str] = None, batch_size: int = 4):", "encoders.py", "hardcoded",
     "hardware only (NV-Embed/DR.EHR 4, Qwen3 8, MedCPT article 32); embeddings are batch-independent up to fp noise"),
    ("synthetic query encoder max_length", 'enc = E.SyntheticHashEncoder(max_length=512)', "cli.py", "hardcoded", "synthetic tests only"),
    ("DR.EHR adaptation label", "(card 512)", "published.py", "hardcoded", "label text; value from published_systems.dr_ehr_large.max_length"),
    ("teacher engine", "ENGINE = {", "teacher_gen.py", "hardcoded",
     "frozen engine: bf16, prefix caching; TP / max_model_len / max_num_seqs from the profile (teacher_*; frozen 2 / 131072 / 128), "
     "gpu_memory_utilization from gpu_budget_gib (frozen 0.92 without a budget)"),
    ("teacher decoding", "TEMPERATURE, TOP_P = 0.6, 0.95", "teacher_gen.py", "hardcoded", "frozen teacher decoding (+ CAPS, SEED)"),
    ("offload run defaults", 'p.add_argument("--max-model-len", type=int, default=8192)', "cli.py", "CLI", "set per batch (teacher: 131072, judge: 4096)"),
]
MISSING = [
    ("splits.chat / splits.ds split files", "no Chat/DS dev/test split exists (open settings); every question has split 'all'",
     "importers.py"),
    ("human review of ~100 answers", "planned manual audit; not an automated step", "—"),
    ("Query2doc final variant", "query2doc.variant is OPEN (v1_chat_fewshot default); decision needs a dev comparison", "pipeline.py"),
    ("query encoder cap", "retrieval.query_encoder_max_tokens is OPEN (64 default; MedCPT only)", "encoders.py"),
]


def _canon(v):
    """Deterministic representation (sets sorted, recursively)."""
    if isinstance(v, (set, frozenset)):
        return sorted((_canon(x) for x in v), key=repr)
    if isinstance(v, dict):
        return {k: _canon(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_canon(x) for x in v)
    return v


def const_rows(lines):
    rows = []
    for f, ls in lines.items():
        if "/vendored/" in f:
            continue
        t = ast.parse("\n".join(ls))
        for n in t.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                nm = n.targets[0].id
                if not nm.isupper() or nm in ("LABEL", "__all__") or nm.startswith("_"):
                    continue
                try:
                    val = repr(_canon(ast.literal_eval(n.value)))
                except Exception:
                    continue
                if len(val) > 90:
                    val = val[:87] + "..."
                rows.append((f"`{nm}`", "hardcoded", f"`{val}`".replace("|", "\\|"), f"{f.split('/')[-1]}:{n.lineno}", ""))
    for name, snip, f, cls, note in CURATED:
        ls = lines[f"src/leap/{f}"]
        ln = next((i for i, l in enumerate(ls, 1) if snip in l), None)
        if ln is None:
            raise SystemExit(f"curated constant not found (update scripts/gen_matrix_guide.py): {name} in {f}")
        rows.append((name, cls, "", f"{f}:{ln}", note.replace("|", "\\|")))
    return rows


def parameter_matrix() -> str:
    import yaml
    from leap import __version__, config as C
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import gen_reference as G
    lines, tests = _src_lines(), _tests()
    man = yaml.safe_load(open(os.path.join(ROOT, "configs", "research_manifest.yaml")))
    prof = yaml.safe_load(open(os.path.join(ROOT, "configs", "machine_uit.yaml")))
    fixed = {"temporal.factor_on", "temporal.factor_off", "retrieval.rrf_k", "retrieval.hybrid.bm25_weight",
             "retrieval.hybrid.dense_weight", "published_systems.hybrid_rag.qwen3_query_format",
             "published_systems.hybrid_rag.rrf_k", "published_systems.hybrid_rag.first_stage_k"}
    out = [f"# PARAMETER_MATRIX — LEAP Portable Package v{__version__} (LEAP rename + UIT setup guide)", "",
           "Generated by `scripts/gen_matrix_guide.py` (checked by `scripts/gen_reference.py --check` and `tests/test_docs.py`). "
           "Do not edit by hand.", "",
           "Classes: **CLI** (command-line flag) · **manifest** (research manifest key read by the code) · **profile** (machine "
           "profile key) · **hardcoded** (constant in the code; if the manifest also lists it, the manifest key is a validator-"
           "locked description) · **missing** (planned but not configurable / not implemented) · **ignored** (present but not "
           "read by any code) · **untested** (no test references it). `file:line` = definition (CLI, constants) or read sites "
           "(manifest/profile; first 4). *Tests* = test modules that mention the flag/key.", ""]
    # ---- manifest
    out += ["## 1. Research manifest (`configs/research_manifest.yaml`)", "",
            "| Key | Value | Class | Guard | Read at (file:line) | Tests |", "|---|---|---|---|---|---|"]
    n = {"manifest": 0, "hardcoded": 0, "ignored": 0, "missing": 0, "untested": 0}
    for k, v in G._leaves(man):
        if k.startswith("models."):
            sites = [f"{f.split('/')[-1]}:{i}" for f, ls in lines.items() for i, l in enumerate(ls, 1)
                     if f'model("{k.split(".")[1]}")' in l][:4]
            cls, guard = "manifest", "revision pinned"
        else:
            sites = _read_sites(k, lines)
            al = C.ALLOWED.get(k)
            guard = ("FIXED " + ", ".join(map(str, al)) if al and len(al) == 1 else
                     ("allowed: " + ", ".join(sorted(map(str, al))) if al else ("FIXED (validator)" if k in fixed else "")))
            if k in C.DECLARATIVE:
                cls, guard = "hardcoded", "declarative, validator-locked"
            elif k in ("splits.chat.file", "splits.ds.file"):
                cls = "missing"
            elif sites or k in ("label", "status", "open_settings", "manifest_version"):
                cls = "manifest"
                sites = sites or ["config.py (validate / science_sha)"]
            else:
                cls = "ignored"
        if k in (man.get("open_settings") or []):
            guard = (guard + "; " if guard else "") + "OPEN"
        t = _tested(k.split(".")[-1] if k.startswith("models.") else k, tests)
        if not t and cls == "manifest":
            cls = "manifest (untested)"; n["untested"] += 1
        n[cls.split(" ")[0]] = n.get(cls.split(" ")[0], 0) + 1
        val = repr(v).replace("|", "\\|").replace("\n", "\\n")
        val = val if len(val) <= 60 else val[:57] + "..."
        out.append(f"| `{k}` | `{val}` | {cls} | {guard} | {', '.join(sites) or '—'} | {t or '—'} |")
    # ---- profile
    out += ["", "## 2. Machine profile (`configs/machine_uit_24gb.yaml`; every shipped profile has the same keys, GiB units)", "",
            "| Key | Value | Class | Read at (file:line) | Tests |", "|---|---|---|---|---|"]
    for k, v in G._leaves(prof):
        sites = _read_sites(k, lines)
        if not sites and k.startswith("paths."):
            sites = [f"{f.split('/')[-1]}:{i}" for f, ls in lines.items() for i, l in enumerate(ls, 1)
                     if f'path("{k.split(".", 1)[1]}")' in l][:4]
        cls = "profile" if sites else "ignored"
        if k.startswith("slurm.") or k.startswith("resources.") and not sites:
            cls, sites = "profile", sites or ["slurm/common.sh"]
        out.append(f"| `{k}` | `{v!r}` | {cls} | {', '.join(sites) or '—'} | {_tested(k, tests) or '—'} |")
    # ---- CLI
    rows = cli_rows(tests)
    out += ["", f"## 3. CLI flags ({len(rows)} options over all subcommands)", "",
            "| Subcommand | Flag | Class | Default | Choices | Defined at | Tests |", "|---|---|---|---|---|---|---|"]
    out += [f"| {' | '.join(r)} |" for r in rows]
    # ---- constants
    cr = const_rows(lines)
    out += ["", "## 4. Hard-coded constants and inline settings", "",
            "| Name | Class | Value | Defined at | Note |", "|---|---|---|---|---|"]
    out += [f"| {' | '.join(r)} |" for r in cr]
    out += ["", "## 5. Missing (planned, not configurable or not implemented)", "", "| Item | Status | Where |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in MISSING]
    n_cli_untested = sum(1 for r in rows if "untested" in r[2])
    out += ["", "## Summary", "",
            f"- manifest keys: {sum(1 for k, _ in G._leaves(man))} (read: {n.get('manifest', 0)}, declarative/hardcoded: "
            f"{n.get('hardcoded', 0)}, missing: {n.get('missing', 0)}, ignored: {n.get('ignored', 0)}, read but untested: {n['untested']})",
            f"- CLI options: {len(rows)} (untested: {n_cli_untested})",
            f"- hard-coded constants listed: {len(cr)}", ""]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ command guide
def command_guide() -> str:
    import yaml
    from leap import __version__, config as C
    from leap.runs import plan
    man = yaml.safe_load(open(os.path.join(ROOT, "configs", "research_manifest.yaml")))
    prof = yaml.safe_load(open(os.path.join(ROOT, "configs", "machine_uit.yaml")))
    base = "/__LEAP_DATA_ROOT__"
    prof = copy.deepcopy(prof)
    for k in ("data_root", "datasets", "manifests", "teacher", "adapters", "runs", "exchange"):
        prof["paths"][k] = f"{base}/{k}" if k != "data_root" else base
    S = C.Settings(man, prof, "configs/research_manifest.yaml", "configs/machine_uit.yaml")
    run = "dev1"
    P = plan(S, run, ["forge", "chat", "ds"], ["table1", "table2", "table3"])
    sub = lambda s: s.replace(base, "$LEAP_DATA_ROOT")
    out = [f"# COMMAND_GUIDE — LEAP Portable Package v{__version__} (LEAP rename + UIT setup guide)", "",
           "Generated by `scripts/gen_matrix_guide.py` from `leap.runs.plan()` — the same code as "
           "`leap plan --run RUN --full --format commands`, which also shows present/MISSING status for your data. "
           "Do not edit by hand. Every command below is parsed by the documentation linter.", "",
           "Conventions: run name `dev1` (one run name = one split + one science configuration; use e.g. `test1` for the "
           "held-out split), `$ARCHIVES` = directory with the private archives, splits: Forge `dev`, Chat/DS `all` (no "
           "frozen split). Environments: `core` (CPU), `infer` (vLLM), `train` (LoRA, PyLate), `embed442` (NV-Embed-v2, "
           "DR.EHR-large). Add `--shard auto` to any per-question command inside a Slurm array (outputs go to per-shard part "
           "files that every reader merges).", "",
           "## 0. Data setup (each dataset)", "", "```bash"]
    for ds, arch in (("forge", "forge_core"), ("forge", "forge_teacher_dev124"), ("chat", "chat_core"), ("ds", "ds_core")):
        out.append(f"leap data setup --dataset {ds} --archive $ARCHIVES/{arch}.tar.gz")
    out += ["leap index chat-sections --dataset chat                  # section-bounded Chat bundles + MedCPT emb.npy",
            "leap index chat-sections --dataset chat --no-embed       # CPU variant (BM25 + links only)"]
    for ds in ("forge", "chat", "ds"):
        out += [f"leap index build --dataset {ds} --retriever bm25        # rebuild check vs the archive (never re-chunks)",
                f"leap index build --dataset {ds} --retriever medcpt"]
    for ds in ("forge", "chat", "ds"):
        for enc in ("nv_embed", "dr_ehr", "qwen3"):
            out.append(f"leap index embed --dataset {ds} --encoder {enc}")
    out += ["```", "", "## 1. Teacher outputs and LoRA adapters (LEAP, Table 3 arms)", "",
            "The 124 Forge development patients ship in `forge_teacher_dev124`. For other patients/datasets generate them "
            "(DeepSeek-R1-Distill-Qwen-32B, 2 x 80 GB) locally or through export rounds:", "", "```bash"]
    for ds, sp in (("forge", "dev"), ("forge", "test"), ("chat", "all"), ("ds", "all")):
        out.append(f"leap teacher generate --dataset {ds} --split {sp} --tensor-parallel 2 --import")
    out += ["# export rounds (no local GPU): repeat until n_pending is 0",
            "leap teacher generate --dataset forge --split test --export",
            "leap offload run --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_map_step1 --tensor-parallel 2 --max-model-len 131072",
            "leap offload import --batch-dir $LEAP_DATA_ROOT/exchange/teacher_forge_gen_map_step1",
            "leap teacher generate --dataset forge --split test --export --import",
            "leap teacher status --dataset forge --split dev"]
    for ds, sp in (("forge", "dev"), ("chat", "all"), ("ds", "all")):
        out += [f"leap lora train --dataset {ds} --split {sp}",
                f"leap lora folds --dataset {ds} --split {sp} --out $LEAP_DATA_ROOT/runs/folds_{ds}_{sp}.json"]
    out += ["leap lora train-shared --dataset forge --split dev --folds $LEAP_DATA_ROOT/runs/folds_forge_dev.json --fold 0",
            "leap lora train-shared --dataset forge --split dev --folds $LEAP_DATA_ROOT/runs/folds_forge_dev.json --fold 1",
            "```", "", "## 2. Generation stages (per dataset; env `infer`)", "", "```bash"]
    for ds, sp in (("forge", "dev"), ("chat", "all"), ("ds", "all")):
        sel = f"--run {run} --dataset {ds} --split {sp}"
        out += [f"leap q2d {sel}", f"leap concepts {sel}", f"leap policies {sel} --arm patient_lora",
                f"leap policies {sel} --arm base_policy"]
    out += [f"leap policies --run {run} --dataset forge --split dev --arm shared_lora --folds $LEAP_DATA_ROOT/runs/folds_forge_dev.json",
            "```", ""]
    rows = P["conditions"]
    for t, title in ((1, "Table 1 — retrieval (78 conditions)"), (2, "Table 2 — downstream QA (48 conditions)"),
                     (3, "Table 3 — policy and adaptation (Forge, Hybrid, OFF; 5 rows)")):
        out += [f"## {t + 2}. {title}", ""]
        for ds in ("forge", "chat", "ds"):
            rs = [r for r in rows if r["table"] == t and r["dataset"] == ds]
            if not rs:
                continue
            out += [f"### {ds}", "", "```bash"]
            seen = set()
            for r in rs:
                cmd = sub(r["commands"][-1] if t != 2 else r["commands"][0])
                if t == 1 and r["retriever"] != "native":
                    key = (r["system"], r["retriever"])
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(f"# {r['id'].rsplit('/', 1)[0]}/{{off,on}}  (one scoring pass; ON = CPU replay)")
                    out.append(cmd)
                elif t == 2:
                    out.append(f"# {r['id']}")
                    out += [sub(c) for c in r["commands"]]
                else:
                    out.append(f"# {r['id']}" + ("  (reuses Table 1)" if r.get("reuses_table1") else ""))
                    out.append(cmd)
            out += ["```", ""]
    out += ["## 6. Machine profiles per workload (GPU feasibility; measured values in GPU_FEASIBILITY.md)", "",
            "Profiles carry hardware settings only (GiB budgets; never part of the science hash). Every GPU command checks "
            "the workload's requirement and the visible free memory BEFORE loading a model and exits with code 3 naming "
            "the profile to use; recipes, contexts and generation budgets are never reduced. Use ONE profile for all "
            "generative conditions of a table (execution settings are locked per run + stage).", "",
            "| Workload | Required GiB (TP 1) | Smallest shipped profile |", "|---|---|---|"]
    from leap import memory as M
    for w, (g, src) in M.WORKLOAD_GIB.items():
        out.append(f"| `{w}` | {g} | {M.fitting_profile(w) or 'none (needs > 2 x 80 GB)'} |")
    out += ["", "```bash",
            "# compatibility + memory check inside each environment (UIT: run once per environment on the allocated GPU)",
            "leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env embed",
            "leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env train",
            "leap --profile configs/machine_uit_24gb.yaml doctor --gpu-test --env infer",
            "# teacher context requirements on CPU (every patient / phase) vs a profile's teacher_max_model_len",
            "leap --profile configs/machine_large_gpu.yaml teacher context --dataset forge",
            "leap --profile configs/machine_large_gpu.yaml teacher context --dataset chat",
            "leap --profile configs/machine_large_gpu.yaml teacher context --dataset ds",
            "# 24 GB shard: embeddings, Hybrid RAG, policies / Query2doc / concepts, reader-7B, patient LoRA",
            f"leap --profile configs/machine_uit_24gb.yaml index embed --dataset forge --encoder nv_embed",
            f"leap --profile configs/machine_uit_24gb.yaml policies --run {run} --dataset forge --split dev --arm patient_lora",
            f"leap --profile configs/machine_uit_24gb.yaml read --run {run} --dataset forge --split dev --reader reader_7b --cond gold",
            "leap --profile configs/machine_uit_24gb.yaml lora train --dataset forge --split dev",
            "# a LoRA job that runs out of memory under 24 GB exits 3; re-run the SAME command under 48 GB (resumes the same recipe)",
            "leap --profile configs/machine_uit_48gb.yaml lora train --dataset forge --split dev",
            "leap --profile configs/machine_uit_48gb.yaml lora train-shared --dataset forge --split dev --folds $LEAP_DATA_ROOT/runs/folds_forge_dev.json --fold 0",
            "# one 80 GB-class GPU (or the whole RTX PRO 6000): reader-32B, teacher at tensor parallel 1",
            f"leap --profile configs/machine_large_gpu.yaml read --run {run} --dataset forge --split dev --reader reader_32b --cond gold",
            "leap --profile configs/machine_large_gpu.yaml teacher generate --dataset forge --split test --import",
            "# requests above machine_large_gpu's teacher_max_model_len stop with exit 3 -> frozen 2 x 80 GB engine",
            "leap --profile configs/machine_2x80gb.yaml teacher generate --dataset forge --split test --import",
            "# Prometheus judge (87 GiB bf16 weights): export, run on >= 2 x 80 GB or one 141 GB GPU, import",
            f"leap judge --run {run} --dataset forge --split dev --reader reader_32b --tag gold --export",
            "leap --profile configs/machine_2x80gb.yaml offload run --batch-dir $LEAP_DATA_ROOT/exchange/judge_forge --tensor-parallel 2 --max-model-len 4096",
            "```", ""]
    out += ["## 7. Scores, tables, statistics, decision", "", "```bash"]
    for ds in ("forge", "chat", "ds"):
        out.append(f"leap score --run {run} --dataset {ds}")
    out += [f"leap tables --run {run}", f"leap stats --run {run}", f"leap decide --run {run}",
            f"leap plan --run {run} --full --format commands", "```", ""]
    return "\n".join(out) + "\n"


def main():
    for name, fn in (("PARAMETER_MATRIX.md", parameter_matrix), ("COMMAND_GUIDE.md", command_guide)):
        open(os.path.join(ROOT, name), "w").write(fn())
        print("wrote", name)


if __name__ == "__main__":
    main()
