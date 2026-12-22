"""Local audit for packaging and migration. Write receipts after the measured work."""
from common import *
import platform,traceback
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'

def measured(stage,work,record=True):
    need(sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize and Path.cwd()==D,'-I -B cwd')
    t0=time.perf_counter()
    prefix='revision/logs/'+stage+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    events=[];active=[True]
    def hook(action,args):
        if not active[0] or action not in ('open','os.listdir','os.scandir','os.mkdir','os.rename') or not isinstance(args[0],(str,bytes,os.PathLike)):return
        write=action in ('os.mkdir','os.rename') or action=='open' and bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
        for a in (args[:2] if action=='os.rename' else args[:1]):
            p=Path(os.path.abspath(os.fsdecode(a)))
            if not p.is_relative_to(ROOT):continue
            allowed=p.is_relative_to(D) and (not write or record)
            events.append(dict(time=now(),event=action,path=p.relative_to(ROOT).as_posix(),write=int(write),allowed=int(allowed)))
            if not allowed:raise PermissionError(p)
    sys.addaudithook(hook)
    rec=dict(stage=stage,started=now(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor(),ok=False)
    try:
        import numpy as np,psutil,threadpoolctl
        def measure():
            np.eye(2)@np.eye(2)
            v=threadpoolctl.threadpool_info()
            need(v and all(q['num_threads']==1 for q in v),'thread limit')
            return v
        rec.update(numpy=np.__version__,before=measure(),sources={p:hashfile(p) for p in ('auditlog.py','common.py',Path(sys.argv[0]).name)})
        rec['result']=work()
        rec.update(after=measure(),ok=True)
    except BaseException:
        rec['error']=traceback.format_exc()
        raise
    finally:
        active[0]=False
        rec.update(finished=now(),seconds=time.perf_counter()-t0,events=len(events),blocked=sum(not e['allowed'] for e in events))
        if 'psutil' in locals():rec['peak_bytes']=psutil.Process().memory_info().peak_wset
        if record:
            table(prefix+'.csv',events);dump(prefix+'.json',rec)
        print(stage,rec['ok'],rec['seconds'],len(events),rec['blocked'],prefix if record else 'read-only')
    return rec['result']
