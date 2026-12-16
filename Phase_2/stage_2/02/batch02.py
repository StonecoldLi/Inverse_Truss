"""Batch 1a. All files produced by this step live below this directory."""
import sys, os, json, csv, gzip, hashlib, time, math, psutil, itertools, traceback
from pathlib import Path
from collections import Counter, defaultdict
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parents[1]
sys.path.insert(0,str(P.parent))
from Phase_2.src.p2_apdl import plan
from Phase_2.src.p2_mechanics import sparse_fe as fe, loads
from Phase_2.src.p2_schema import schema
from Phase_2.src.p2_geometry import pilot_geometry as pg, grid_templates as grid
from Phase_2.src.p2_geometry.pilot_sampler import shape
from Phase_2.src.p2_schema import dedup
Q=("u","N","R")
B=tuple(loads.BASIS)
FLOOR=dict(u=1.e-12,N=1.e-6,R=1.)
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(path):
    with (ROOT/path).open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def plain(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return x.as_posix()
    return x.tolist()
def dumps(o):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,default=plain,separators=(",",":"))
def put(path,raw):
    path=ROOT/path
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
def save(path,o):
    if str(path).endswith(".gz"):
        put(path,gzip.compress(dumps(o).encode(),compresslevel=3,mtime=0))
    else:
        put(path,json.dumps(o,ensure_ascii=False,allow_nan=False,default=plain,indent=2).encode())
def read(path):
    b=(ROOT/path).read_bytes()
    return json.loads(gzip.decompress(b) if str(path).endswith(".gz") else b)
def table(path,rows):
    import io
    rows=list(rows)
    need(rows,"empty_table:"+str(path))
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    for r in rows:
        w.writerow({k:dumps(v) if isinstance(v,(list,tuple,dict,np.ndarray)) else v for k,v in r.items()})
    put(path,f.getvalue().encode("utf-8-sig"))
def csvrows(path):
    with (ROOT/path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def rng(*keys):
    seed=np.frombuffer(hashlib.sha256(dumps(keys).encode()).digest(),dtype="<u4")
    return np.random.Generator(np.random.PCG64(seed))
def rel(x,y,floor=1.):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),floor))
def prof():
    p=psutil.Process()
    return time.perf_counter(),time.process_time(),p.memory_info().peak_wset
def elapsed(start):
    end=prof()
    return dict(wall_s=end[0]-start[0],cpu_s=end[1]-start[1],process_peak_MiB=end[2]/2**20)
def geom(tag):
    return read(f"geometries/{tag}.json.gz")
def models():
    return read("admitted.json")
def subsets(m,y):
    return dict(u=y["u"][m["free"]],N=y["N"],R=y["R"][m["fixed"]])
def matvec(c,A):
    return A @ np.asarray(c,float)
def combos():
    C=plan.coefficients()
    for j in range(2,6):
        c=np.zeros(8);c[0]=1;c[j]=.5
        C[f"C{j+23}"]=c
    for j in (6,7):
        c=np.zeros(8);c[0]=1;c[j]=.35
        C[f"C{j+23}"]=c
    need(len(C)==len(set(map(tuple,C.values())))==30 and B==plan.BASE,"combos")
    return C
def fp(m,F):
    return schema.force_fingerprint(m["node_ids"],F.reshape(-1,3))
def lock(path,o):
    if (ROOT/path).exists():
        need(dumps(o)==dumps(read(path)),"changed_plan:"+path)
    else:save(path,o)
