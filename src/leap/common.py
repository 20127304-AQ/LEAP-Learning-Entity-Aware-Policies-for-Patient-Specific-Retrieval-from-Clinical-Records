"""Small shared helpers: JSON/JSONL I/O, canonical hashing, atomic writes, completion markers, logging."""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import sys
import tempfile
from typing import Any, Iterable, Iterator, List, Optional

from . import LABEL, __version__, envcompat


class TraceCapError(RuntimeError):
    """Base class for user-facing errors (printed without a traceback by the CLI)."""


class StaleCacheError(TraceCapError):
    pass


class AdapterMismatchError(TraceCapError):
    pass


class MissingInputError(TraceCapError):
    pass


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str, *, stream=None) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", file=stream or sys.stderr, flush=True)


# ------------------------------------------------------------------ hashing
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def sha256_obj(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_dir(path: str) -> str:
    """Hash of (relative path, file sha256) pairs, sorted; ignores __pycache__ and *.tmp."""
    items = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if fn.endswith(".tmp"):
                continue
            p = os.path.join(root, fn)
            items.append((os.path.relpath(p, path), sha256_file(p)))
    return sha256_obj(items)


# ------------------------------------------------------------------ I/O
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


@contextlib.contextmanager
def atomic_open(path: str, mode: str = "w", encoding: Optional[str] = "utf-8"):
    """Write to a temp file in the same directory and rename on success (no partial files after a crash)."""
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    try:
        kw = {} if "b" in mode else {"encoding": encoding}
        with open(tmp, mode, **kw) as f:
            yield f
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_json(path: str, obj: Any, indent: int = 1) -> None:
    with atomic_open(path) as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=str)
        f.write("\n")


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def iter_jsonl(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    n = 0
    with atomic_open(path) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def append_jsonl(path: str, row: dict) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------ completion markers (resume / skip verified)
def done_marker(path: str) -> str:
    return path + ".done.json"


def mark_done(path: str, inputs_sha: str, extra: Optional[dict] = None) -> None:
    write_json(done_marker(path), {"label": LABEL, "version": __version__, "utc": utcnow(), "inputs_sha256": inputs_sha,
                                   "output_sha256": sha256_file(path) if os.path.isfile(path) else
                                   (sha256_dir(path) if os.path.isdir(path) else None), **(extra or {})})


def is_done(path: str, inputs_sha: str, verify_output: bool = True) -> bool:
    """True only if the output exists, the marker records the SAME inputs hash and (optionally) the output still has
    the recorded hash. A marker with a different inputs hash raises StaleCacheError (never silently reused)."""
    m = done_marker(path)
    if not os.path.exists(m) or not os.path.exists(path):
        return False
    rec = read_json(m)
    if rec.get("inputs_sha256") != inputs_sha:
        raise StaleCacheError(f"stale output {path}: recorded inputs {str(rec.get('inputs_sha256'))[:12]} != current "
                              f"{inputs_sha[:12]}. Delete it or rerun with --force.")
    if verify_output:
        cur = sha256_file(path) if os.path.isfile(path) else sha256_dir(path)
        if cur != rec.get("output_sha256"):
            raise StaleCacheError(f"output {path} was modified after completion (hash mismatch); rerun with --force")
    return True


# ------------------------------------------------------------------ output isolation (v0.4.0)
# Every per-question output file <base>.jsonl may have sibling PART files <base>.shard<I>of<N>.jsonl written by
# patient-level shards (`--shard I/N` or `--shard auto` under a Slurm array). A shard only ever writes its own part
# file, so concurrent shards never write the same file. Readers always use `read_merged(base)`: base file + every part
# file, merged by key (qid); for a key present more than once the record with the largest write stamp `_w`
# (time.time_ns() at write) wins; ties (and v0.3.0 records without `_w`) are resolved by file order (base first, then
# part files sorted by name) and line order, i.e. the last record wins. The merge is deterministic for given contents.
import re as _re
import time as _time

PART_RE = _re.compile(r"\.shard(\d+)of(\d+)\.jsonl$")


def shard_part(spec: Optional[str]) -> Optional[str]:
    """'I/N' -> 'shard<I>of<N>'; 'auto' -> from SLURM_ARRAY_TASK_ID / LEAP_NUM_SHARDS (legacy TRACECAP_NUM_SHARDS)|SLURM_ARRAY_TASK_COUNT
    (None outside an array); None/'' -> None (no sharding: write the base file)."""
    if not spec:
        return None
    if spec == "auto":
        i, n = os.environ.get("SLURM_ARRAY_TASK_ID"), envcompat.getenv("NUM_SHARDS") or os.environ.get("SLURM_ARRAY_TASK_COUNT")
        if i is None or n is None:
            return None
        i = int(i) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0"))
        n = int(n)
    else:
        try:
            i, n = (int(x) for x in str(spec).split("/"))
        except ValueError:
            raise TraceCapError(f"--shard must be I/N or auto, got {spec!r}")
    if not (0 <= i < n):
        raise TraceCapError(f"--shard {spec}: index must satisfy 0 <= I < N")
    return f"shard{i}of{n}"


def part_path(base: str, part: Optional[str]) -> str:
    """<dir>/<name>.jsonl -> <dir>/<name>.<part>.jsonl (part None -> base)."""
    if not part:
        return base
    if not base.endswith(".jsonl"):
        raise ValueError(base)
    return base[: -len(".jsonl")] + f".{part}.jsonl"


def part_files(base: str) -> List[str]:
    """Existing part files of <base> (sorted by name)."""
    d, name = os.path.split(os.path.abspath(base))
    stem = name[: -len(".jsonl")]
    if not os.path.isdir(d):
        return []
    out = []
    for f in os.listdir(d):
        if f.startswith(stem + ".shard") and PART_RE.search(f) and f[len(stem):].count(".") == 2:
            out.append(os.path.join(d, f))
    return sorted(out)


def output_exists(base: str) -> bool:
    return os.path.exists(base) or bool(part_files(base))


def read_merged(base: str, key: str = "qid") -> List[dict]:
    """Merged view of <base> + part files: one record per key (see module notes), in first-seen key order."""
    best: dict = {}
    order: List[Any] = []
    seq = 0
    for f in [base] + part_files(base):
        for r in read_jsonl(f):
            k = r.get(key)
            rank = (int(r.get("_w") or 0), seq)
            seq += 1
            if k not in best:
                order.append(k)
                best[k] = (rank, r)
            elif rank >= best[k][0]:
                best[k] = (rank, r)
    return [best[k][1] for k in order]


def read_merged_map(base: str, key: str = "qid") -> dict:
    return {r[key]: r for r in read_merged(base, key)}


def stamp(row: dict) -> dict:
    return {**row, "_w": _time.time_ns()}


def append_part(base: str, row: dict, part: Optional[str] = None) -> None:
    """Append one stamped record to the base file (unsharded) or to this shard's part file."""
    append_jsonl(part_path(base, part), stamp(row))


@contextlib.contextmanager
def _file_lock(path: str):
    """Advisory exclusive lock (fcntl) on <path>.lock; best effort where the file system lacks locking."""
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fh = open(path + ".lock", "a")
    try:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except Exception:  # noqa: BLE001
            pass
        yield
    finally:
        fh.close()


def merge_write_jsonl(base: str, rows: Iterable[dict], part: Optional[str] = None, key: str = "qid") -> int:
    """Merge `rows` (stamped) into this writer's file (base or shard part) by key: records for other keys are kept,
    records for the same key are replaced. A --pids / --qids subset re-run therefore never drops other results."""
    target = part_path(base, part)
    with _file_lock(target):
        cur = {r.get(key): r for r in read_jsonl(target)}
        for r in rows:
            cur[r.get(key)] = stamp(r)
        return write_jsonl(target, cur.values())
