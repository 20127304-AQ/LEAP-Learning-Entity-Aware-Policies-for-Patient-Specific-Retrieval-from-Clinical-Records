"""Documentation linter (LEAP Portable UIT Package): documents cannot drift from the code.
1. every package path referenced in backticks exists in the package;
2. every `leap ...` command (and legacy-alias `trace-cap ...` command) in fenced code blocks parses with the real
   argparse parser, incl. commands passed through slurm/submit.sh, slurm/run_local.sh and the sbatch templates;
5. the setup guide: every command block labelled with where it runs, UIT Slurm limits, no internal codes.
3. every config key referenced in backticks exists in the manifest or machine profile;
4. the generated references (docs/CLI_REFERENCE.md, CONFIG_REFERENCE.md, API_INDEX.md) are up to date."""
import os
import re
import shlex
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = ["README.md", "README_UIT.md", "DATASET_SETUP.md", "PUBLIC_RELEASE_AUDIT.md", "EXPERIMENT_RUNBOOK.md", "SOURCE_CODE_GUIDE.md", "TRANSFER_LIST.md",
        "VERIFICATION_REPORT.md", "PROTOCOL_MAP.md", "docs/CHECKS.md", "docs/FORMATS.md", "docs/TEMPORAL_RULES.md",
        "COMMAND_GUIDE.md", "PARAMETER_MATRIX.md", "GPU_COMPATIBILITY.md", "GPU_FEASIBILITY.md",
        "LEAP_SETUP_AND_EXPERIMENT_GUIDE.md"]
GUIDE = "LEAP_SETUP_AND_EXPERIMENT_GUIDE.md"
PATH_PREFIX = ("configs/", "scripts/", "slurm/", "src/", "docs/", "tests/", "fixtures/")


def _docs():
    for d in DOCS:
        p = os.path.join(ROOT, d)
        if os.path.exists(p):
            yield d, open(p, encoding="utf-8").read()


def _blocks(text):
    """Fenced blocks whose language is bash/sh/none (mermaid and others skipped); fences paired line by line."""
    out, cur, lang = [], None, None
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if cur is None:
                lang, cur = line.strip()[3:].strip(), []
            else:
                if lang in ("", "bash", "sh"):
                    out.append("\n".join(cur))
                cur = None
            continue
        if cur is not None:
            cur.append(line)
    return out


def _block_vars(b):
    """Shell variables assigned in the block (NAME="v" / NAME=v) and loop variables (first value of `for X in a b`)."""
    v = {}
    for m in re.finditer(r"(?:^|[\s;])([A-Z][A-Z0-9_]*)=\"([^\"$]*)\"", b, flags=re.M):
        v.setdefault(m.group(1), m.group(2))
    for m in re.finditer(r"\bfor\s+([A-Z][A-Z0-9_]*)\s+in\s+([^;$\n]+);", b):
        v.setdefault(m.group(1), m.group(2).split()[0])
    for m in re.finditer(r"\b(SEL)=\"([^\"]*)\"", b):        # SEL may contain $D: expand with the loop values
        v[m.group(1)] = m.group(2)
    return v


def _expand_vars(cmd, v):
    for _ in range(3):
        cmd = re.sub(r"\$\{?([A-Z][A-Z0-9_]*)\}?", lambda m: v.get(m.group(1), m.group(0)), cmd)
    return cmd


def _commands(text):
    """Yield CLI argument strings (normalised to start with 'leap ') found in fenced code blocks."""
    for b in _blocks(text):
        b = re.sub(r"\\\n\s*", " ", b)
        bv = _block_vars(b)
        for line in b.splitlines():
            line = re.sub(r"\s+#\s.*$", "", line).strip()
            if not line or line.startswith("#"):
                continue
            line = _expand_vars(line, bv)
            for m in re.finditer(r"(?:^|[\s\"'(;&|]|(?<=bin/))((?:trace-cap|leap)\s[^\"'&|;)>]*)", line):
                if re.search(r"(?:--[\w-]+|=)\s*$", line[:m.start(1)]):
                    continue                     # `leap` as an option VALUE (e.g. --system leap), not a command
                c = m.group(1).strip()
                yield "leap " + c.split(None, 1)[1] if " " in c else c
            m = re.search(r"slurm/(?:submit\.sh\s+\S+.*?\s--\s|run_local\.sh\s|(?:gpu_stage|cpu_stage|gpu_array)\.sbatch\s)(.*)$", line)
            if m:
                c = re.split(r"\s\d?>|;\s*(?:done|fi)\b", m.group(1))[0].strip()
                c = re.sub(r"\)\s*$", "", c) if c.count(")") > c.count("(") else c
                yield "leap " + c


def _subst(cmd):
    cmd = re.sub(r"\$\(\([^)]*\)\)", "1", cmd)
    cmd = re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", "X", cmd)
    cmd = re.sub(r"<[A-Za-z_]+>", "X", cmd)
    return cmd


def test_all_documented_commands_parse():
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from leap.cli import build_parser
    P = build_parser()
    bad, n = [], 0
    for d, t in _docs():
        for c in _commands(t):
            args = shlex.split(_subst(c))[1:]
            if not args or args[0] in ("--version",):
                continue
            n += 1
            try:
                P.parse_args(args)
            except SystemExit:
                bad.append((d, c))
    assert n > 50, n
    assert not bad, bad


def test_referenced_paths_exist():
    missing = []
    for d, t in _docs():
        for tok in re.findall(r"`([^`\s]+)`", t):
            tok = tok.rstrip(".,:;)")
            if any(ch in tok for ch in "<>$*{}|") or "…" in tok:
                continue
            if tok.startswith(PATH_PREFIX) or (tok.endswith(".md") and "/" not in tok and tok[:-3].isupper()):
                path = tok.split(":")[0]
                if not os.path.exists(os.path.join(ROOT, path)):
                    missing.append((d, tok))
    assert not missing, missing


def _keys(d, p=""):
    for k, v in d.items():
        yield p + k
        if isinstance(v, dict):
            yield from _keys(v, p + k + ".")


def test_referenced_config_keys_exist():
    man = yaml.safe_load(open(os.path.join(ROOT, "configs", "research_manifest.yaml")))
    prof = yaml.safe_load(open(os.path.join(ROOT, "configs", "machine_uit.yaml")))
    keys = set(_keys(man)) | set(_keys(prof))
    tops = set(man) | set(prof)
    bad = []
    for d, t in _docs():
        for tok in re.findall(r"`([a-z_0-9]+(?:\.[a-z_0-9]+)+)(?:\s*[=:][^`]*)?`", t):
            if tok.split(".")[0] in tops and tok not in keys and not tok.endswith((".json", ".jsonl", ".yaml", ".md", ".py", ".sh")):
                mod = os.path.join(ROOT, "src", "leap", tok.split(".")[0] + ".py")
                last = tok.split(".")[-1]
                if os.path.exists(mod) and re.search(rf"^(def|class) {re.escape(last)}\b|^    def {re.escape(last)}\b",
                                                     open(mod).read(), flags=re.M):
                    continue                     # module.function reference, not a config key
                bad.append((d, tok))
    assert not bad, bad


def test_generated_references_up_to_date():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gen_reference.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------- guide checker (v0.5.0, LEAP_SETUP_AND_EXPERIMENT_GUIDE.md)
LABELS = ("[Windows local]", "[UIT login node]", "[UIT Slurm job]", "[External GPU machine]")


def _guide():
    p = os.path.join(ROOT, GUIDE)
    if not os.path.exists(p):
        pytest.skip("guide not present")
    return open(p, encoding="utf-8").read()


def _labelled_blocks(text):
    """(label or None, block text, line) for every bash/sh/plain fenced block; the label must appear in the 3
    non-empty lines before the opening fence."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if lines[i].strip().startswith("```"):
            lang = lines[i].strip()[3:].strip()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            if lang in ("", "bash", "sh"):
                prev = [l for l in lines[max(0, i - 8):i] if l.strip()][-3:]
                lab = next((L for L in LABELS for l in prev if L in l), None)
                out.append((lab, "\n".join(lines[i + 1:j]), i + 1))
            i = j + 1
            continue
        i += 1
    return out


def test_guide_every_command_block_is_labelled():
    blocks = _labelled_blocks(_guide())
    assert len(blocks) > 40, len(blocks)
    bad = [(ln, b[:60]) for lab, b, ln in blocks if lab is None]
    assert not bad, bad


def test_guide_slurm_requests_respect_uit_limits():
    bad = []
    for lab, b, ln in _labelled_blocks(_guide()):
        if lab == "[External GPU machine]":
            continue
        for m in re.finditer(r"--cpus-per-task[= ](\d+)", b):
            if int(m.group(1)) > 8:
                bad.append((ln, m.group(0)))
        for m in re.finditer(r"--mem[= ](\d+)([GM])\b", b):
            if (int(m.group(1)) if m.group(2) == "G" else int(m.group(1)) / 1024) > 16:
                bad.append((ln, m.group(0)))
        for m in re.finditer(r"--time[= ](\d+):(\d+):(\d+)", b):
            if int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) > 72 * 3600:
                bad.append((ln, m.group(0)))
        for m in re.finditer(r"--gres[= ](\S+)", b):
            if not re.fullmatch(r"shard:[1-4]", m.group(1)):
                bad.append((ln, m.group(0)))
    assert not bad, bad


def test_guide_has_no_internal_codes():
    t = _guide()
    codes = sorted(set(re.findall(r"(?<![\w./+-])(?:[ABCG][0-9]{1,2}[a-z]?)(?![\w.+-])", t)))
    assert not codes, codes


def test_guide_marks_command_status():
    t = _guide()
    for tag in ("TESTED", "DRY-RUN", "EXTERNAL-HARDWARE"):
        assert tag in t, tag
