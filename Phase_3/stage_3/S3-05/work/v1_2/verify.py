"""Verify only the approved K3-05 checklist edit and the three plan versions."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
V11 = BASE / "v1_1"
STAGE = BASE.parents[1]
TODO = STAGE / "astra_phase3_stage3_todo_v1.0_20261225.md"
BEFORE = "9cf827c80260e5d03a27ca73fd4edcff6a7eccd574a3d56f855df1b067fe640a"
AFTER = "6161e0d7ab1cca82db701a3e78472470b534323248e6db3fd2fa426c06aac91a"

def need(ok, what):
    if not ok:
        raise ValueError(what)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def prior_bytes(current):
    # K3-05 L135. Never change files or accept a later, unregistered checklist.
    need(len(current) == 76180 and sha(current) == AFTER, "unrecognized current checklist")
    lines = current.decode("utf-8").splitlines(keepends=True)
    need(len(lines) == 611 and all(x.endswith("\r\n") for x in lines), "line layout")
    need(lines[342].startswith("- [x]") and lines[347].count("前期思考/") == 5, "scope")
    need("K3-05" in lines[604] and "K3-05" in lines[572], "registration")
    lines[342] = lines[342].replace("[x]", "[ ]", 1)
    lines[347] = lines[347].replace("前期思考/", "")
    lines[349] = "**本项记录**　待执行。登记时填写日期、执行版、独审路径、节点路径和仍未测事项。\r\n"
    lines[572] = "| S3-05 | 待登记 | 待审 | K3-05 待定 | — |\r\n"
    del lines[604:610]
    raw = "".join(lines).encode("utf-8")
    need(len(raw) == 74205 and sha(raw) == BEFORE, "historical checksum")
    return raw

def manifest(folder, expected):
    doc = json.loads((folder/"delivery.json").read_text(encoding="utf-8"))
    need(doc["task"] == "S3-05" and len(doc["sha256"]) == expected, folder.name)
    for name, checksum in doc["sha256"].items():
        path = (folder/name).resolve()
        need(path.parent == folder and path.suffix in {".csv",".md",".svg",".py"}, name)
        need(sha(path.read_bytes()) == checksum, folder.name+"/"+name)
    return doc

def main():
    this = manifest(HERE, 5)
    # Check only the explicitly recorded plan-level inputs, never registry/NPZ files.
    inputs = rows(HERE/"access.csv")
    for r in inputs:
        path = (STAGE/r["relative_to_stage_3"]).resolve()
        need(STAGE in path.parents and path.suffix in {".md",".csv",".py",".json",".svg"}, str(path))
        data = path.read_bytes()
        need(len(data) == int(r["bytes"]) and sha(data) == r["sha256"], r["id"])
    raw = TODO.read_bytes()
    old = prior_bytes(raw)
    need(sha(raw) == this["checklist_after"] and sha(old) == this["checklist_before"], "T versions")
    for folder, count in [(BASE,16), (V11,10)]:
        manifest(folder,count)
        t = [row for row in rows(folder/"access.csv") if row["id"]=="T"]
        need(len(t)==1 and int(t[0]["bytes"])==len(old) and t[0]["sha256"]==sha(old)
             and t[0]["relative_to_Phase_3"]=="stage_3/"+TODO.name,"T in "+folder.name)
    need(TODO.read_bytes()==raw, "checklist changed during check")
    print("T: %d -> %d bytes, exact historical hash in both ledgers. Disk unchanged."%(len(raw),len(old)))
    print("Plan digests 16 + 10 + 5 OK. Source records for v1.2:",len(inputs))
    print("No historical tables rebuilt, no review code, scorer or experiment invoked.")

if __name__=="__main__":
    main()
