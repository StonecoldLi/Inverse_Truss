"""Local, deterministic records for the 05 development fixtures."""
from pathlib import Path
import os,hashlib,json,csv,time
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/"design.json").read_bytes())
OUT=ROOT/"results"
def need(condition,msg):
    if not condition:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,data):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    if p.suffix==".json":
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist()),encoding="utf-8")
    elif p.suffix==".npz":
        with tmp.open("wb") as f:np.savez(f,**data)
    else:
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader();w.writerows(data)
    tmp.replace(p)
def load(p):
    with np.load(p,allow_pickle=False) as v:return dict(v)
def check04():
    p=ROOT.parent/"04"/"review/before.json"
    for k,h in json.loads(p.read_bytes())["files"].items():
        if k in ("predictions.json","lock.json","complete.json","scoring.json","preregistered.json"):
            need(sha(ROOT.parent/"04"/k)==h,"04 drift "+k)
    return sha(ROOT.parent/"02/access.jsonl")
