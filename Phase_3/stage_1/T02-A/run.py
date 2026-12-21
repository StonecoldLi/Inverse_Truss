"""python -B run.py <phase>. Project opens are restricted to T02-A and named references."""
import os,sys,hashlib,time,json,csv,datetime,platform
from pathlib import Path
for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
H=ROOT/"Phase_2/stage_2/05"
TAG="dev_C2_S1_01"
SRC=H/"nominal"/(TAG+".npz")
TO=ROOT/"Phase_3/astra_phase3_stage1_todo_v1.0_20261221.md"
K1=D.parent/"T01_Review_KR/v1.2/decision.md"
allow={SRC,H/"nominal/manifest.json",H/"physics/mirror.json",K1,TO}
def now():return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")
def sha(b):return hashlib.sha256(b).hexdigest()
def stamp(p):return sha((D/p).read_bytes())
def dump(p,a):(D/p).write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=2,default=lambda v:v.tolist())+"\n",encoding="utf8")
def obj(p):return json.loads((D/p).read_bytes())
def table(p,rows,cols=None):
    with (D/p).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]));w.writeheader();w.writerows(rows)
def read(p):
    with (D/p).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def need(ok,msg):
    if not ok:raise ValueError(msg)
def guard(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p.is_relative_to(D) or (p in allow and not wr)
    events.append(dict(at=now(),path=p.relative_to(ROOT).as_posix(),write=int(wr),ok=int(ok)))
    if not ok:raise PermissionError(p)
if __name__=="__main__":
    phase=sys.argv[1]
    need(phase in ('mirror','register','generate','infer','grade','verify','plots','report'),'phase')
    t=time.perf_counter()
    events=[]
    sys.modules['run']=sys.modules[__name__]
    log="logs/"+phase+"_"+datetime.datetime.now().strftime("%H%M%S_%f")
    os.chdir(D)
    sys.addaudithook(guard)
    import numpy as np, scipy, scipy.sparse.linalg,threadpoolctl,psutil,importlib
    def threads():
        np.eye(4)@np.eye(4)
        pools=threadpoolctl.threadpool_info()
        need(pools and all(x['num_threads']==1 for x in pools),'threads')
        return pools
    info=dict(start=now(),cmd=[sys.executable,"-B",*sys.argv],python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
              cpu=platform.processor(),host=platform.platform(),threads_before=threads(),ok=False)
    try:
        module=importlib.import_module(phase)
        info['result']=module.main()
        info['threads_after']=threads()
        info['ok']=True
    finally:
        info.update(end=now(),seconds=time.perf_counter()-t,peak_bytes=psutil.Process().memory_info().peak_wset,
                    code={p.name:stamp(p) for p in D.glob('*.py')})
        table(log+'.csv',list(events),['at','path','write','ok'])
        dump(log+'.json',info)
        print(log,info['ok'],round(info['seconds'],3))
