#!/usr/bin/env python3
"""LEAP Portable UIT Package — checksum of a transferred file or directory tree (as listed in TRANSFER_LIST.md).
Tree hash = sha256 over lines "<relative path> <sha256 of file>\\n" for every file, files sorted by full path.
Usage: python scripts/tree_sha256.py [--only FILENAME] PATH [PATH ...]
  --only chunks.jsonl   hash only files with that name (the bundle checksums listed in TRANSFER_LIST.md)"""
import hashlib
import os
import sys


def tree(path, only=None):
    if os.path.isfile(path):
        return {"bytes": os.path.getsize(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    hs, tot, n = hashlib.sha256(), 0, 0
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs)
    for p in files:
        tot += os.path.getsize(p)
        n += 1
        if only and os.path.basename(p) != only:
            continue
        hs.update((os.path.relpath(p, path) + " " + hashlib.sha256(open(p, "rb").read()).hexdigest() + "\n").encode())
    return {"bytes": tot, "n_files": n, "tree_sha256": hs.hexdigest()}


if __name__ == "__main__":
    args, only = sys.argv[1:], None
    if args[:1] == ["--only"]:
        only, args = args[1], args[2:]
    for p in args:
        r = tree(p, only)
        if only and "tree_sha256" in r:
            r[f"{only}_tree_sha256"] = r.pop("tree_sha256")
        print(p, r)
