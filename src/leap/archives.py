"""Private data archives: build (in an authorized environment), verify and install into DATA_ROOT.

An archive is a deterministic tar.gz whose members are paths RELATIVE TO DATA_ROOT, so installing it reproduces the
exact layout the package expects. Next to each archive:
  <name>.tar.gz.MANIFEST.json   every member: path, bytes, sha256; totals; package version
  <name>.tar.gz.sha256          sha256 of the archive file
Archive sets (only paths that exist in the source are included; an archive with no files is skipped):
  forge_core            datasets/forge/bundle/, datasets/forge/{questions.jsonl,splits.json,IMPORT.json},
                        legacy/forge/benchmark.csv, legacy/manifests/internal829_*, manifests/{forge_split.json,
                        prompt_selection_patients.json,patients_forge.csv}
  forge_teacher_dev124  teacher/forge/
  chat_core             datasets/chat/bundle/, datasets/chat/{questions.jsonl,splits.json,IMPORT.json},
                        legacy/chat/questions.csv, legacy/manifests/chatqa_questions_gold.json, manifests/patients_chat.csv
  chat_sections         datasets/chat/bundle_sections/     (section-bounded Chat index, when built)
  ds_core               datasets/ds/bundle/, datasets/ds/{...}, legacy/ds/ehr_ds_qa.jsonl,
                        legacy/manifests/dsqa_*, manifests/patients_ds.csv
  <ds>_emb_<encoder>    datasets/<ds>/bundle/*/emb_<encoder>.{npy,json}   (extra dense embeddings, when they exist)
MedCPT-Article embeddings (emb.npy) and BM25 indexes stay inside the core bundles (row-aligned with chunks.jsonl).
"""
from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import os
import tarfile
from typing import Dict, List, Optional, Sequence

from . import __version__
from .common import MissingInputError, TraceCapError, read_json, utcnow, write_json

CORE = {
    "forge_core": ["datasets/forge/bundle/", "datasets/forge/questions.jsonl", "datasets/forge/splits.json",
                   "datasets/forge/IMPORT.json", "legacy/forge/benchmark.csv", "legacy/manifests/internal829_gold_visits.json",
                   "legacy/manifests/internal829_questions.csv", "manifests/forge_split.json",
                   "manifests/prompt_selection_patients.json", "manifests/patients_forge.csv"],
    "forge_teacher_dev124": ["teacher/forge/"],
    "chat_core": ["datasets/chat/bundle/", "datasets/chat/questions.jsonl", "datasets/chat/splits.json",
                  "datasets/chat/IMPORT.json", "legacy/chat/questions.csv", "legacy/manifests/chatqa_questions_gold.json",
                  "manifests/patients_chat.csv"],
    "chat_sections": ["datasets/chat/bundle_sections/"],
    "ds_core": ["datasets/ds/bundle/", "datasets/ds/questions.jsonl", "datasets/ds/splits.json", "datasets/ds/IMPORT.json",
                "legacy/ds/ehr_ds_qa.jsonl", "legacy/manifests/dsqa_eval_primary_478_correct.json",
                "legacy/manifests/dsqa_notes.json", "manifests/patients_ds.csv"],
}
EMB_ENCODERS = ("nv_embed", "dr_ehr", "qwen3")
FIXED_MTIME = 1798675200          # 2027-01-01T00:00:00Z: deterministic archives


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _collect(src: str, specs: Sequence[str], exclude_emb_extra: bool = True) -> List[str]:
    out = []
    for s in specs:
        p = os.path.join(src, s)
        if s.endswith("/"):
            if os.path.isdir(p):
                for r, _, fs in os.walk(p):
                    for f in fs:
                        rel = os.path.relpath(os.path.join(r, f), src)
                        if exclude_emb_extra and fnmatch.fnmatch(os.path.basename(f), "emb_*.*"):
                            continue          # extra encoders go to their own <ds>_emb_<enc> archive
                        out.append(rel)
        elif os.path.isfile(p):
            out.append(s)
    return sorted(set(out))


def archive_sets(src: str) -> Dict[str, List[str]]:
    sets = {name: _collect(src, specs) for name, specs in CORE.items()}
    for ds in ("forge", "chat", "ds"):
        for bdir in ("bundle",):
            base = os.path.join(src, "datasets", ds, bdir)
            if not os.path.isdir(base):
                continue
            for enc in EMB_ENCODERS:
                files = sorted(os.path.relpath(os.path.join(r, f), src) for r, _, fs in os.walk(base) for f in fs
                               if f in (f"emb_{enc}.npy", f"emb_{enc}.json"))
                if files:
                    sets[f"{ds}_emb_{enc}"] = files
    return {k: v for k, v in sets.items() if v}


def export_archives(src: str, out: str, only: Optional[Sequence[str]] = None) -> dict:
    """Build archives from a source tree laid out like DATA_ROOT. Deterministic: sorted members, fixed mtime, uid 0."""
    os.makedirs(out, exist_ok=True)
    res = {}
    for name, files in archive_sets(src).items():
        if only and name not in only:
            continue
        ap = os.path.join(out, f"{name}.tar.gz")
        members, tot = [], 0
        with open(ap, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=FIXED_MTIME) as gz:
                with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                    for rel in files:
                        fp = os.path.join(src, rel)
                        st = os.stat(fp)
                        ti = tarfile.TarInfo(rel)
                        ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = st.st_size, FIXED_MTIME, 0o644, 0, 0, "", ""
                        h = hashlib.sha256()
                        with open(fp, "rb") as f:
                            data = f.read()
                        h.update(data)
                        tf.addfile(ti, io.BytesIO(data))
                        members.append({"path": rel, "bytes": st.st_size, "sha256": h.hexdigest()})
                        tot += st.st_size
        asha = _sha(ap)
        man = {"archive": os.path.basename(ap), "name": name, "package_version": __version__, "created_utc": utcnow(),
               "n_files": len(members), "bytes_uncompressed": tot, "bytes_archive": os.path.getsize(ap),
               "archive_sha256": asha, "layout": "paths relative to DATA_ROOT", "files": members}
        write_json(ap + ".MANIFEST.json", man)
        with open(ap + ".sha256", "w") as f:
            f.write(f"{asha}  {os.path.basename(ap)}\n")
        res[name] = {k: man[k] for k in ("n_files", "bytes_uncompressed", "bytes_archive", "archive_sha256")}
    return res


def _manifest_for(archive: str) -> dict:
    mp = archive + ".MANIFEST.json"
    if not os.path.exists(mp):
        raise MissingInputError(f"{mp} not found (copy the MANIFEST next to the archive)")
    return read_json(mp)


def verify_archive(archive: str) -> dict:
    """Archive sha256 == recorded, every member present with the recorded size and sha256, no extra members."""
    man = _manifest_for(archive)
    if _sha(archive) != man["archive_sha256"]:
        raise TraceCapError(f"{archive}: sha256 differs from its MANIFEST (corrupt or partial copy)")
    want = {m["path"]: m for m in man["files"]}
    seen = 0
    with tarfile.open(archive, "r:gz") as tf:
        for ti in tf:
            if not ti.isfile():
                continue
            m = want.get(ti.name)
            if m is None:
                raise TraceCapError(f"{archive}: unexpected member {ti.name}")
            h = hashlib.sha256(tf.extractfile(ti).read()).hexdigest()
            if h != m["sha256"] or ti.size != m["bytes"]:
                raise TraceCapError(f"{archive}: member {ti.name} differs from its MANIFEST")
            seen += 1
    if seen != len(want):
        raise TraceCapError(f"{archive}: {len(want) - seen} members missing")
    return {"archive": os.path.basename(archive), "ok": True, "n_files": seen, "archive_sha256": man["archive_sha256"]}


def _pid_of(path: str) -> Optional[str]:
    parts = path.split("/")
    if len(parts) >= 4 and parts[0] == "datasets" and parts[2] in ("bundle", "bundle_sections"):
        return parts[3]
    if len(parts) >= 3 and parts[0] == "teacher":
        return parts[2]
    return None


def install_archive(archive: str, data_root: str, pids: Optional[Sequence[str]] = None, force: bool = False) -> dict:
    """Verify, then extract into DATA_ROOT. --pids keeps only those patients' bundle/teacher files (plus every
    non-patient file). Existing files with different content are an error unless force=True."""
    man = _manifest_for(archive)
    if _sha(archive) != man["archive_sha256"]:
        raise TraceCapError(f"{archive}: sha256 differs from its MANIFEST (corrupt or partial copy)")
    keep = set(map(str, pids)) if pids else None
    want = {m["path"]: m for m in man["files"]}
    root = os.path.abspath(data_root)
    n, skipped_same = 0, 0
    with tarfile.open(archive, "r:gz") as tf:
        for ti in tf:
            if not ti.isfile():
                continue
            pid = _pid_of(ti.name)
            if keep is not None and pid is not None and pid not in keep:
                continue
            dst = os.path.abspath(os.path.join(root, ti.name))
            if not dst.startswith(root + os.sep):
                raise TraceCapError(f"unsafe member path {ti.name}")
            data = tf.extractfile(ti).read()
            h = hashlib.sha256(data).hexdigest()
            if h != want[ti.name]["sha256"]:
                raise TraceCapError(f"{archive}: member {ti.name} differs from its MANIFEST")
            if os.path.exists(dst):
                if _sha(dst) == h:
                    skipped_same += 1
                    continue
                if not force:
                    raise TraceCapError(f"{dst} exists with different content; use --force to overwrite")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + ".part", "wb") as f:
                f.write(data)
            os.replace(dst + ".part", dst)
            n += 1
    rec = {"archive": man["archive"], "archive_sha256": man["archive_sha256"], "n_written": n,
           "n_already_identical": skipped_same, "pids": sorted(keep) if keep else "all", "utc": utcnow()}
    os.makedirs(os.path.join(root, "manifests"), exist_ok=True)
    write_json(os.path.join(root, "manifests", f"INSTALLED_{man['name']}.json"), rec)
    return rec
