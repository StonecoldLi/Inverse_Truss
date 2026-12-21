"""Single-purpose replay launcher. Run from T02-B with python -I -B feedback/audit.py STAGE."""
import os,sys,time,platform,datetime,hashlib,traceback,importlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
P=H.parent
sys.path[:0]=[str(H),str(P)]
assert Path.cwd()==P
stage=sys.argv[1]
job=dict(ask='scenarios',reply='scenarios',fit='scenarios',grade='assess',replay='retable',diagnostics='diagnostics',version='version',verify='recheck')[stage]
root=P.parents[2]
start=time.perf_counter()
def ts():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
stamp=ts()
log='feedback/logs/'+stage+'_'+datetime.datetime.now().strftime('%H%M%S_%f')
events=[]
allowed_sources={root/'Phase_2/stage_2/02/learning/dev'/('dev_'+g+'_S1_01')/'main_x.npz' for g in ('C2','F1')}
def guard(ev,a):
    if ev not in ('open','os.listdir','os.scandir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(root):return
    w=ev=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    allow=False
    if p.is_relative_to(P):
        q=p.relative_to(P).as_posix()
        allow=not w or p.is_relative_to(H)
        if stage in ('ask','fit','reply'):
            common={'run.py','match.py','packet.py','physics.py','identify.py','pin.json','feedback/protocol.md','feedback/scenarios.py','feedback/audit.py'}
            allow=(q in common and not w or q.startswith(('registry/','visible/','requests/')) and not w or
                q.startswith('feedback/logs/') or q.startswith('feedback/issued/') and (stage=='ask' or not w) or
                q.startswith('feedback/observed/') and (stage=='reply' or (stage=='fit' and not w)) or
                q.startswith('feedback/predictions/') and stage=='fit' or
                q.startswith('submitted/') and (q.endswith('_A.npz') or q=='submitted/index.json') and not w or
                stage=='reply' and q.startswith('private/') and not w)
        if w and q.startswith(('feedback/holdout/','feedback/original/')):allow=(stage=='grade' and bool(a[2]&os.O_EXCL) and q.startswith('feedback/holdout/'))
    if ev=='os.listdir' and p in (P,H):allow=True
    if ev=='open' and not w and p.parent.name=='__pycache__' and p.parent.parent in (P,H) and not p.exists():allow=True
    if stage in ('diagnostics','verify','version') and not w and p.is_relative_to(P.parent/'T02-B_Review'):allow=True
    if stage=='grade' and not w and p in allowed_sources:
        allow=(H/'holdout/03_sensitivity.json').is_file() and ev=='open'
    events.append(dict(time=ts(),event=ev,path=p.relative_to(root).as_posix(),write=int(w),allowed=int(allow)))
    if not allow:raise PermissionError(p)
sys.addaudithook(guard)
from run import need,hashfile,table,dump
assert Path(sys.modules['run'].__file__).resolve()==P/'run.py'
record=dict(stage=stage,cmd=[sys.executable,'-I','-B',*sys.argv],started=stamp,version=sys.version,processor=platform.processor(),ok=False)
try:
    import numpy as np,scipy,scipy.linalg,psutil,threadpoolctl
    def pools():
        np.eye(2)@np.eye(2)
        v=threadpoolctl.threadpool_info()
        need(v and all(t['num_threads']==1 for t in v),'threads')
        return v
    record.update(before=pools(),numpy=np.__version__,scipy=scipy.__version__,code={k:hashfile(k) for k in ('feedback/audit.py','feedback/'+job+'.py','run.py')})
    module=importlib.import_module(job)
    record['result']=getattr(module,stage if job=='scenarios' else 'main')()
    record.update(after=pools(),ok=True)
except BaseException:
    record['error']=traceback.format_exc();raise
finally:
    event_copy=events.copy()
    record.update(finished=ts(),wall_sec=time.perf_counter()-start,events=len(event_copy),blocked=sum(not e['allowed'] for e in event_copy))
    if 'psutil' in globals():record.update(peak_bytes=psutil.Process().memory_info().peak_wset)
    print(stage,record['ok'],record['wall_sec'],len(event_copy),record['blocked'])
    table(log+'.csv',event_copy)
    dump(log+'.json',record)
