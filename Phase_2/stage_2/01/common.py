"""Phase 2 stage 2, development data only."""
import os, sys, csv, json, hashlib
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "00"))
from pilot00 import Pilot, D, DIST, REV, BASIS, need
from score00 import relative, score_c06
CFG=json.loads((ROOT/"config.json").read_bytes())
Q=("u","N","R")
CACHE=ROOT/"cache"
RUNS=ROOT/"runs"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    path=ROOT/path
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,
                    default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),encoding="utf8")

def read(path):
    return json.loads((ROOT/path).read_bytes())

def table(path, rows):
    rows=list(rows)
    need(bool(rows),f"empty table {path}")
    path=ROOT/path
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def csvrows(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def rel(a,b,floor=1.):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),floor))

def archive(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def load(role, labels=True, seats=None):
    idx=read("index.json")
    data={}
    for k,info in idx.items():
        if info["role"]!=role or (seats is not None and k not in seats):
            continue
        row=dict(info)
        for group in (["x","y"] if labels else ["x"]):
            path=CACHE/f"{k}_{group}.npz"
            need(sha(path)==info[group+"_sha"],"cache_digest:"+k)
            row.update(archive(path))
        data[k]=row
    return data
