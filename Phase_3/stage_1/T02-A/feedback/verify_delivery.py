"""Verify the reviewed files and the handoff supplement. Never traverse MAPDL scratch."""
import csv
import hashlib
import io
import json
import os
import stat
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse

ROOT = Path(__file__).resolve().parents[1]
BASE_SHA = "c346e8a6cc1330701eaef8881b8d31126493e5570feed69bf4b39a01a4be8450"
BASE = "feedback/manifest_v1.0.csv"
EXCLUDED = "ansys/job/.ansys"
def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe(name):
    parts = name.split("/")
    need(not any(c in name for c in ("\\", ":", "\0"))
         and all(p and p not in (".", "..") and p == p.strip().rstrip(".")
                 and p.casefold() not in (".ansys", "__pycache__") for p in parts)
         and not name.casefold().endswith(".pyc"), "excluded or unsafe entry")


def index(data):
    result = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        path = row["relative"]
        safe(path)
        need(path != "manifest.csv" and path not in result, "duplicate entry")
        result[path] = (int(row["bytes"]), row["sha256"])
    need(len(set(s.casefold() for s in result)) == len(result), "case collision")
    return result


def inventory():
    # Enumerate only to check completeness. The archive uses manifest names alone.
    def walk(folder):
        for p in folder.iterdir():
            rel = p.relative_to(ROOT).as_posix()
            if rel.casefold() == EXCLUDED:
                continue
            safe(rel)
            st = p.lstat()
            need(not stat.S_ISLNK(st.st_mode) and not getattr(st, "st_file_attributes", 0) & 1024,
                 "link or reparse point")
            if stat.S_ISDIR(st.st_mode):
                yield from walk(p)
            else:
                need(stat.S_ISREG(st.st_mode), "non-regular entry")
                yield rel
    return set(walk(ROOT))


def reviewed():
    raw = (ROOT / BASE).read_bytes()
    need(digest(raw) == BASE_SHA, "base manifest changed")
    entries = index(raw)
    need(len(entries) == 272, "base count")
    for path, pair in entries.items():
        data = (ROOT/path).read_bytes()
        need((len(data), digest(data)) == pair, path)
    jobs = json.loads((ROOT/"ansys/receipt.json").read_bytes())["raw"]
    named = {"ansys/job/"+p: (r["bytes"], r["sha256"]) for p,r in jobs.items()}
    need(len(jobs) == 124 and named == {p:r for p,r in entries.items() if p.startswith("ansys/job/")},
         "job receipt")
    return entries


def verify():
    disk = inventory()
    base = reviewed()
    raw = (ROOT/"manifest.csv").read_bytes()
    need(raw.startswith((ROOT/BASE).read_bytes()), "reviewed rows not preserved")
    entries = index(raw)
    need(set(entries) | {"manifest.csv"} == disk, "unlisted or missing file")
    need(all(k.startswith("feedback/") for k in entries.keys()-base.keys()), "unexpected extension")
    entries["manifest.csv"] = (len(raw), digest(raw))
    for path, pair in entries.items():
        b = (ROOT/path).read_bytes()
        need((len(b), digest(b)) == pair, path)
    return entries


def archive(path, entries, create):
    if create:
        need(not path.resolve().is_relative_to(ROOT), "write ZIP outside delivery tree")
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
            for name, pair in entries.items():
                b = (ROOT/name).read_bytes()
                need((len(b), digest(b)) == pair, name)
                z.writestr("T02-A/"+name, b)
    with ZipFile(path) as z:
        expected = {"T02-A/"+k:v for k,v in entries.items()}
        need(len(z.namelist()) == len(expected) and set(z.namelist()) == set(expected),
             "ZIP entries")
        for name, pair in expected.items():
            need(z.getinfo(name).file_size == pair[0] and digest(z.read(name)) == pair[1], name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pack", type=Path)
    mode.add_argument("--check-zip", type=Path)
    opts = parser.parse_args()
    entries = verify()
    if opts.pack or opts.check_zip:
        archive(opts.pack or opts.check_zip, entries, opts.pack is not None)
    print("Reviewed 272, MAPDL 124, supplement", len(entries)-273,
          "including archived manifest. Total with current manifest",len(entries))
    print("Excluded before traversal:",EXCLUDED,"  OK")
