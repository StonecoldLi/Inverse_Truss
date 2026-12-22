from pathlib import Path
import os,sys,csv,json,time,datetime,hashlib
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
OLD=ROOT/'Phase_2/stage_2/02/learning'
T1=D.parent/'T01'
TB=D.parent/'T02-B'
TODO=D.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md'
NET=('precheck','train','infer')
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def need(c,msg):
    if not c:raise ValueError(str(msg))
def sha(x):return hashlib.sha256(x).hexdigest()
def hashfile(p):
    h=hashlib.sha256()
    with (D/p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with (D/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads((D/p).read_bytes())
def path(p):
    p=D/p;p.parent.mkdir(parents=True,exist_ok=True)
    return p
def dump(p,data):
    with path(p).open('w',encoding='utf8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())
def table(p,rows,fields=None):
    with path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
    import numpy as np
    with np.load(D/p,allow_pickle=False) as v:return dict(v)
def save(p,**z):
    import numpy as np
    np.savez_compressed(path(p),**z)
def ids(n=55):return [f'{j:02}' for j in range(n)]
def ms(start):return (time.perf_counter()-start)*1000
