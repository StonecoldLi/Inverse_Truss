"""Start inside T02-B. Each phase is a separate CPU process."""
import os,sys,time,csv,json,hashlib,datetime,platform,traceback,importlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
OLD=ROOT/'Phase_2/stage_2/02/learning/dev'
PRE=D.parent/'T02-A'
TODO=ROOT/'Phase_3/astra_phase3_stage1_todo_v1.0_20261221.md'
K1=D.parent/'T01_Review_KR/v1.2/decision.md'
K2=D.parent/'T02-A_Review_KR/decision.md'
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def need(ok,why):
    if not ok:raise ValueError(str(why))
def sha(b):return hashlib.sha256(b).hexdigest()
def hashfile(p):
    h=hashlib.sha256()
    with (D/p).open('rb') as f:
        for v in iter(lambda:f.read(1048576),b''):h.update(v)
    return h.hexdigest()
def path(p):
    f=D/p;f.parent.mkdir(parents=True,exist_ok=True);return f
def dump(p,o):path(p).write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2,default=lambda a:a.tolist())+'\n',encoding='utf8')
def obj(p):return json.loads((D/p).read_bytes())
def table(p,rs,cols=None):
    with path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rs[0]));w.writeheader();w.writerows(rs)
def read(p):
    with (D/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def tag(g):return 'dev_'+g+'_S1_01'
def source(g):return OLD/tag(g)/'main_x.npz'
def logsuffix():return datetime.datetime.now().strftime('%H%M%S_%f')
if __name__=='__main__':
    sys.modules['run']=sys.modules[__name__]
    need(Path.cwd()==D,'run within T02-B')
    stage=sys.argv[1];need(stage in ('register','generate','identify','request','score','distances','plot','verify','summarize','precheck'),'stage')
    suf=logsuffix();prefix=f'logs/{stage}_{suf}';events=[];start=time.perf_counter()
    allow=set()
    if stage=='register':allow|={K1,K2,TODO,OLD/'catalog.json',PRE/'visible/model.json',PRE/'layout.csv'}
    if stage in ('register','score'):allow|={source(g) for g in ('C2','F1')}
    if stage in ('distances','verify','plot','summarize'):allow|={PRE/'cases.csv',PRE/'verification/budget_ties.csv'}
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(ROOT):return
        w=event=='open' and bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        ok=p.is_relative_to(D) or (p in allow and not w and event=='open')
        if stage=='identify' and p.is_relative_to(D):
            q=p.relative_to(D)
            if q.parts:
                part=q.parts[0]
                ok=(len(q.parts)==1 and (p.suffix=='.py' or part in ('pin.json','proxy_pin.json')) and not w or
                    part in ('visible','registry','proxy0a','proxy11') and not w or
                    part in ('submitted','logs','requests'))
        events.append(dict(time=now(),path=p.relative_to(ROOT).as_posix(),write=int(w),event=event,allowed=int(ok)))
        if not ok:raise PermissionError(p)
    sys.addaudithook(guard)
    record=dict(stage=stage,started=now(),cmd=[sys.executable,'-B',*sys.argv],processor=platform.processor(),python=sys.version)
    try:
        import numpy as np,scipy,scipy.sparse.linalg,psutil,threadpoolctl
        def pools():
            np.eye(3)@np.eye(3)
            pools=threadpoolctl.threadpool_info()
            need(pools and all(m['num_threads']==1 for m in pools),'threads')
            return pools
        record.update(before=pools(),numpy=np.__version__,scipy=scipy.__version__,code={p:hashfile(p) for p in ('run.py',stage+'.py')})
        record['result']=importlib.import_module(stage).main()
        record.update(after=pools(),ok=True)
    except BaseException:
        record.update(ok=False,error=traceback.format_exc());raise
    finally:
        record.update(finished=now(),wall_sec=time.perf_counter()-start)
        if 'psutil' in globals():record['peak_bytes']=getattr(psutil.Process().memory_info(),'peak_wset',None)
        print(stage,record['ok'],record['wall_sec'])
        table(prefix+'.csv',list(events),['time','path','write','event','allowed'])
        dump(prefix+'.json',record)
