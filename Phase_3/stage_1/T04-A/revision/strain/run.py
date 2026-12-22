"""Launch a single MF-3 stage, retaining receipts and immutable stage outputs."""
import os,sys,datetime as dt,hashlib,csv,time,json,platform,traceback,re,io
from pathlib import Path
from collections import Counter
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np, scipy,threadpoolctl,psutil
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import expit,logsumexp
from scipy.optimize import brentq
if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode): raise ValueError('use python -I -B')
D=Path(__file__).resolve().parent
P=D.parents[1]; A=P.parent/'T03-A'
job,out=sys.argv[1:]
assert job in ('generate','predict','score') and re.fullmatch(r'run[0-9]+',out)
if job=='score':import pandas as pd
R=D/out
if job=='generate':R.mkdir()
assert R.is_dir() and not (R/(job+'.json')).exists()
tic=time.perf_counter
now=lambda:dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
t0=tic()
events=Counter()
basefiles=[D/'run.py',D/(job+'.py'),D/'plan.md']
gs=range(25,55)
perm=set(basefiles)|{P/'manifest.csv',P/'config.json'}
if job=='generate':perm.update([P/i for i in ('truth.csv','streams.csv','gauges.csv')]+[A/f'registry/{g}.npz' for g in gs]+[P/f'cache/{g}.npz' for g in gs])
if job=='predict':perm.update([P/i for i in ('core.py','inference.py')]+[R/f'packet{g}.npz' for g in gs]+[R/'generate.json'])
if job=='score':perm.update([P/i for i in ('truth.csv','cases.csv','split.csv')]+[R/f for f in ('predict.json','predictions.csv','timing.csv','graphs.csv')])
inputs={};outputs={}
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    wr=bool(args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    if P.parents[2] not in p.parents and not wr:return
    ok=(R in p.parents and not p.exists()) if wr else p in perm
    events[(str(p.relative_to(P.parents[2])) if P.parents[2] in p.parents else str(p),int(wr),int(ok))]+=1
    if not ok:raise PermissionError(str(p))
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def save(name,b):
    with (R/name).open('xb') as f:f.write(b)
    outputs[name]=sha(b)
def table(name,values,keys=None):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=keys or list(values[0]),lineterminator='\n')
    w.writeheader();w.writerows(values);save(name,s.getvalue().encode('utf-8-sig'))
def obj(p):return json.loads(p.read_text(encoding='utf8'))
def ms(t):return (tic()-t)*1000
def execute(p):exec(compile(p.read_bytes(),str(p),'exec'),globals())
sys.addaudithook(guard)
rec=dict(job=job,start=now(),command=[sys.executable,'-I','-B',*sys.argv],cpu=platform.processor(),python=sys.version,
         numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__ if job=='score' else None,ok=False,
         threads=threadpoolctl.threadpool_info(),inputs=inputs,outputs=outputs)
try:
    assert all(i['num_threads']==1 for i in rec['threads'])
    assert sha((P/'manifest.csv').read_bytes())=='ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'
    refs={P/r['file']:r['sha256'] for r in rows(P/'manifest.csv')}
    refs[P/'manifest.csv']='ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'
    assert sha((P/'config.json').read_bytes())==refs[P/'config.json']
    refs.update({P.parents[1]/k:v for k,v in obj(P/'config.json')['inputs'].items()})
    refs[D/'plan.md']='bcc260f561c303470c4af316ea3db88e519741dbf5846e37f5116c3e6369bd4a'
    if job!='generate':
        previous=R/('generate.json' if job=='predict' else 'predict.json')
        prev=obj(previous);assert prev['ok']
        refs.update({R/k:v for k,v in prev['outputs'].items()})
        if job=='score':refs[R/'graphs.csv']=prev['graphs_sha']
    for p in sorted(perm):
        v=sha(p.read_bytes())
        inputs[p.relative_to(P.parent).as_posix()]=v
        if p not in basefiles[:2] and p.name not in ('generate.json','predict.json'):assert refs[p]==v,p
    if job=='predict':rec['graphs_sha']=prev['outputs']['graphs.csv']
    execute(D/(job+'.py'))
    rec['result']=main()
    rec['threads_end']=threadpoolctl.threadpool_info()
    assert all(i['num_threads']==1 for i in rec['threads_end'])
    rec['ok']=True
except Exception:
    rec['error']=traceback.format_exc()
    raise
finally:
    table(job+'_access.csv',[dict(file=p,write=w,allowed=a,opens=n) for (p,w,a),n in sorted(events.items())])
    rec.update(end=now(),seconds=tic()-t0,peak_bytes=psutil.Process().memory_info().peak_wset,
               blocked=sum(n for (p,w,a),n in events.items() if not a))
    name=job+'.json' if rec['ok'] else job+dt.datetime.now().strftime('_failed_%H%M%S_%f.json')
    with (R/name).open('x',encoding='utf8') as f:json.dump(rec,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
    print(job,rec['ok'],rec['seconds'],str(rec.get('result',''))[:800])
