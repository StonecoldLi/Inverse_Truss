"""Run one independently logged difference check in a new subdirectory, never in place."""
import sys,os,json,csv,time,traceback,datetime,hashlib,importlib
from pathlib import Path
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(here))
if Path.cwd()!=base or not sys.flags.isolated:raise RuntimeError('use python -I -B K2b/run_check.py from T02-B')
job=sys.argv[1]
module={'forecast':'rebuild','compare':'compare','versions':'versions','draws':'draws','exceptions':'exceptions_audit'}[job]
if job=='compare':
    prior=here/'records'/sys.argv[2]
    if not prior.name.startswith('forecast_') or prior.resolve().parent!=(here/'records').resolve():raise ValueError('need forecast folder')
else:prior=None
start=time.perf_counter()
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(2**20),b''):h.update(b)
    return h.hexdigest()
out=here/'records'/(job+'_'+datetime.datetime.now().strftime('%H%M%S_%f'))
out.mkdir(parents=True,exist_ok=False)
events=[]
def guard(event,args):
    if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if os.fsdecode(args[0]).lower() in (os.devnull.lower(),r'\\.\nul'):return
    writing=event=='open' and bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    if not path.is_relative_to(base.parents[2]) and not writing:return
    in_tree=path.is_relative_to(base)
    name=path.relative_to(base).as_posix() if in_tree else str(path)
    ok=in_tree and (not writing or path.is_relative_to(out))
    if job=='forecast' and not writing:
        ok=ok and (name.startswith(('registry/','visible/','feedback/observed/','K2b/__pycache__/')) or
          path in (here,out) or path.is_relative_to(out) or
          name in ('K2b/run_check.py','K2b/rebuild.py','K2b/protocol.md','K2b/pre_KR_manifest.csv'))
    events.append([now(),event,name,int(writing),int(ok)])
    if not ok:raise PermissionError(name)
sys.addaudithook(guard)
rec=dict(stage=job,started=now(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,ok=False)
try:
    import numpy as np,pandas as pd,psutil,threadpoolctl
    def threads():
        np.eye(3)@np.eye(3)
        state=threadpoolctl.threadpool_info()
        if not state or any(t['num_threads']!=1 for t in state):raise RuntimeError('thread count')
        return state
    rec.update(before=threads(),numpy=np.__version__,pandas=pd.__version__)
    names={'run_check.py','protocol.md','pre_KR_manifest.csv',module+'.py'}
    if job=='compare':names.add('rebuild.py')
    rec['sources']={k:digest(here/k) for k in sorted(names)}
    mod=importlib.import_module(module)
    if Path(mod.__file__).resolve()!=here/(module+'.py'):raise RuntimeError('wrong module')
    if prior:
        meta=json.loads((prior/'process.json').read_bytes())
        if not meta['ok'] or meta['sources']['rebuild.py']!=rec['sources']['rebuild.py']:raise ValueError('forecast')
        for k,h in meta['outputs'].items():
            if digest(prior/k)!=h:raise ValueError(k)
        rec['forecast']=prior.name
        rec['forecast_receipt']=digest(prior/'process.json')
    rec['result']=mod.main(base,out,prior) if prior else mod.main(base,out)
    rec['outputs']={f.name:digest(f) for f in sorted(out.iterdir()) if f.is_file()}
    rec['after']=threads()
    rec['ok']=True
except BaseException:
    rec['error']=traceback.format_exc()
    raise
finally:
    log=events.copy()
    rec.update(finished=now(),wall_sec=time.perf_counter()-start,events=len(log),blocked=sum(row[-1]==0 for row in log))
    if 'psutil' in globals():rec['peak_bytes']=psutil.Process().memory_info().peak_wset
    with (out/'access.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['time','event','path','write','allowed'])
        w.writerows(log)
    rec['access_sha256']=digest(out/'access.csv')
    with (out/'process.json').open('x',encoding='utf8') as f:
        json.dump(rec,f,indent=2,allow_nan=False,ensure_ascii=False,default=lambda x:x.tolist())
    print(out.name,rec['ok'],rec['wall_sec'],rec['events'],rec['blocked'])
