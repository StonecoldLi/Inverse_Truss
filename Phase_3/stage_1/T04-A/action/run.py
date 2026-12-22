"""T04-A: rerunnable, separated processes for adaptive sensing, Python 3.9+."""
import os,sys,time,datetime,pathlib,csv,io,json,hashlib,traceback,platform,re,subprocess
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent
PROJECT=P.parents[2]
STAGES='prepare choose reveal submit score verify'.split()
if not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode:
    raise SystemExit('Use python -I -B run.py all run01 (assertions enabled)')
assert len(sys.argv)==3 and sys.argv[1] in STAGES+['all']
phase,job=sys.argv[1:]
assert re.fullmatch('run[0-9]{2,}',job)
W=D/job
if phase=='all':
    assert not W.exists(),'Pick a new run number. Never overwrite historical results.'
    for name in STAGES:
        subprocess.run([sys.executable,'-I','-B',str(D/'run.py'),name,job],check=True,cwd=D)
    sys.exit(0)
start=time.perf_counter()
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def obj(path):return json.loads(path.read_text(encoding='utf-8'))
def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def elapsed(t):return (time.perf_counter()-t)*1000.
def save(name,body):
    p=W/name
    assert p.parent==W and name not in result['outputs']
    with p.open('xb') as f:f.write(body)
    result['outputs'][name]=sha(p)
def encode(rows):
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader();out.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')
def csvout(name,rows):save(name+'.csv',encode(rows))
def frame(name,t):save(name+'.csv',t.to_csv(index=False,float_format='%.17g',line_terminator='\n').encode('utf-8-sig'))
if phase=='prepare':W.mkdir()
assert W.is_dir() and not (W/(phase+'.json')).exists()
allowed={D/k for k in ('plan.md','run.py','engine.py','analysis.py')}
allowed|={P/'cache'/f'{g}.npz' for g in range(25,55)} if phase in ('prepare','choose','reveal','submit','verify') else set()
if phase in ('score','verify'):allowed|={P/'truth.csv',P/'base.csv'}
events=[]
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    write=bool(args[2] & (os.O_TRUNC|os.O_RDWR|os.O_APPEND|os.O_WRONLY|os.O_CREAT))
    if PROJECT not in p.parents and not write:return
    path=str(p.relative_to(PROJECT).as_posix()) if PROJECT in p.parents else str(p)
    ok=p.parent==W or (not write and p in allowed)
    events.append(dict(time=stamp(),file=path,write=int(write),permitted=int(ok)))
    if not ok:raise PermissionError(path)
def metadata(v):
    return dict(v,started=stamp(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor(),system=platform.platform(),ok=False)
def write_json(path,j):
    with path.open('x',encoding='utf-8') as f:json.dump(j,f,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)
result=metadata(dict(stage=phase,inputs={},outputs={},cache_reads={},previous={},source={}))
sys.addaudithook(guard)
try:
    import psutil
    memory=psutil.Process()
    import numpy as np
    from scipy.special import expit,logsumexp
    import scipy,threadpoolctl
    if phase in ('score','verify'):import pandas as pd
    result.update(numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__ if phase in ('score','verify') else None)
    result['threads_start']=threadpoolctl.threadpool_info()
    assert result['threads_start'] and all(z['num_threads']==1 for z in result['threads_start'])
    for name in ('plan.md','run.py','engine.py','analysis.py'):
        result['source'][name]=sha(D/name)
    for before in STAGES[:STAGES.index(phase)]:
        p=W/(before+'.json')
        rec=obj(p)
        assert rec['ok'] and rec['source']==result['source'] and rec['blocked']==0
        for file,digest in rec['outputs'].items():assert sha(W/file)==digest,file
        assert sha(W/(before+'_events.csv'))==rec['log_sha']
        result['previous'][p.name]=sha(p)
    def pin(path):
        key=path.relative_to(P).as_posix()
        digest=sha(path)
        assert result['inputs'].setdefault(key,digest)==digest
        return digest
    def read_cache(g,keys):
        # No hidden cache array is extracted in either inference stage. Inference
        # reads nominal fields by key only, with the simulator file bound in prepare.
        permitted={'prepare':{'delta','row','p','sigma'},'choose':set(),'submit':set(),
                   'reveal':{'row','repeat','repeat_ind','delta'}}[phase]|set('p T rho sigma nodes ids'.split())
        assert set(keys)<=permitted,(phase,keys)
        path=P/'cache'/f'{g}.npz'
        if phase=='prepare':pin(path)
        else:
            # Hash the input only in simulation processes. Final evaluate checks each source again.
            key=path.relative_to(P).as_posix()
            result['inputs'][key]=obj(W/'prepare.json')['inputs'][key]
        result['cache_reads'][g]=list(keys)
        with np.load(path,allow_pickle=False) as z:return tuple(z[k] for k in keys)
    if phase in ('prepare','choose','reveal','submit'):
        exec(compile((D/'engine.py').read_bytes(),'engine.py','exec'),globals())
    else:
        exec(compile((D/'analysis.py').read_bytes(),'analysis.py','exec'),globals())
    result['checks']=globals()[phase]()
    result['threads_end']=threadpoolctl.threadpool_info()
    assert all(z['num_threads']==1 for z in result['threads_end'])
    result['ok']=True
except BaseException:
    result['error']=traceback.format_exc()
    raise
finally:
    log=encode(events)
    result.update(seconds=time.perf_counter()-start,ended=stamp(),events=len(events),blocked=sum(not x['permitted'] for x in events),
                  peak_bytes=getattr(memory.memory_info(),'peak_wset',memory.memory_info().rss) if 'memory' in globals() else None,
                  log_sha=hashlib.sha256(log).hexdigest())
    with (W/(phase+'_events.csv')).open('xb') as f:f.write(log)
    write_json(W/(phase+'.json'),result)
    print(job,phase,'ok=',result['ok'],round(result['seconds'],3),'s',result.get('checks','-'),flush=True)
