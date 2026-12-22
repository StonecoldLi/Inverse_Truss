"""Entry point. Use python -I -B run.py register|replay|check|build|predict|modal|score|audit [part parts]."""
import os,sys,csv,hashlib,json,time,platform,datetime as dt,traceback,io,shutil
from pathlib import Path
from collections import Counter
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np, scipy, pandas as pd, psutil
from threadpoolctl import threadpool_info
from scipy.special import logsumexp,expit
from scipy import sparse
from scipy.sparse.linalg import splu
if not __debug__:raise ValueError('enable assertions')
D=Path(__file__).resolve().parent
os.chdir(D)
S=D.parent;A=S/'T03-A';B=S/'T03-B'
todo=S.parent/'astra_phase3_stage1_todo_v1.0_20261221.md'
job=sys.argv[1];tic=time.perf_counter
graphs=[str(g) for g in range(25,55)]
if len(sys.argv)>2:graphs=graphs[int(sys.argv[2])::int(sys.argv[3])]
def now():return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def obj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,raw):
    p=Path(p);p.parent.mkdir(exist_ok=True)
    if p.exists():assert p.read_bytes()==raw,('would replace',p)
    else:
        with p.open('xb') as f:f.write(raw)
def dump(p,v):write(p,json.dumps(v,ensure_ascii=False,indent=2,default=lambda a:a.tolist(),allow_nan=False).encode())
def table(p,t,fields=None):
    t=list(t)
    fp=io.StringIO();w=csv.DictWriter(fp,fieldnames=fields or list(t[0]),lineterminator='\n')
    w.writeheader();w.writerows(t);write(p,fp.getvalue().encode('utf-8-sig'))
def save(path,**kw):
    f=io.BytesIO();np.savez(f,**kw);write(path,f.getvalue())
def load(p):
    with np.load(p,allow_pickle=False) as data:return dict(data)
def elapsed(s):return 1000*(tic()-s)
def local(p):exec(compile(Path(p).read_bytes(),p,'exec'),globals())
def rel(p):return p.relative_to(S.parent).as_posix()
docs=[S/p for p in ['T03-A_Review_KR/v1.1/decision.md','T03-B_Review_KR/decision.md','T03-B_Review_KR/evidence.md','T03-B_K3b_Supplement/README.md','T03-B/eval/protocol.md']]
sources=[A/f'{k}/{g}.npz' for k in ('registry','replay') for g in range(25,55)]
sources+=[A/p for p in ['layout.csv','split.csv','private/cases.csv','checks/offline_only.csv','initial.py','create.py']]
sources+=[B/p for p in ['split.csv','eval/cases.csv','eval/headline.csv','eval/thresholds.csv','eval/calibration_keys.csv','physical/predictors.py','physical/integrals.py','observations.py']]
log=Counter();pins={}
def guard(name,args):
    if name!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    w=bool(args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    if w and D not in p.parents:raise PermissionError(p)
    if S.parent.parent not in p.parents:return
    ok=D in p.parents
    if not ok:ok=p in permitted
    if job in ['replay','predict','modal'] and p.name in ('truth.csv','base.csv','cases.csv','private.csv','thresholds.csv'):ok=False
    log[rel(p) if S.parent in p.parents else str(p),int(w),int(ok)]+=1
    if not ok:raise PermissionError(p)
def register():
    assert sha(todo)=='59314721c65697aca0abe2b58e1b9b1d5211d0ed78679b86069f9aa49849020b'
    assert sha(A/'split.csv')==sha(B/'split.csv')
    for h in [A,B]:
        manifest={h/r['file']:r['sha256'] for r in rows(h/'manifest.csv')}
        for p in sources:
            if h in p.parents:assert manifest[p]==sha(p),p
    files=docs+sources+[A/'manifest.csv',B/'manifest.csv']
    write('checklist_before.txt',todo.read_bytes())
    s=[r for r in rows(B/'split.csv') if r['role']=='dev']
    assert [r['g'] for r in s]==graphs and Counter(r['fold'] for r in s)=={'0':10,'1':10,'2':10}
    table('split.csv',s)
    config=dict(version='T04-A.1',registered=now(),scope='dev-delta',main='geo10',folds=3,rank=115,ncal=120,
        g=graphs,levels=[.1,.25],strong=[.5,.8],layout=[1,5,10,25,50,100],loads=['C06','W+X'],budget_load='C06',
        seeds=dict(original=11,random=40401,new_noise=40402,strain=40403,section=40404,bootstrap=11,action=4042026,mode=404061),
        limits=[.05,.80],draws=2000,active_score=4,old_review=[(S/p).exists() for p in ['T02-B_Review_KR/K2b/decision.md','T03-B_Review_KR/K3b/decision.md']],
        local={k:sha(k) for k in ('plan.md','split.csv','checklist_before.txt')},inputs={rel(p):sha(p) for p in files})
    dump('config.json',config)
    return dict(inputs=len(files),graphs=len(s),config=sha('config.json'))
def run():
    global permitted,split,cfg
    permitted=set(sources+docs+[todo,A/'manifest.csv',B/'manifest.csv']) if job=='register' else set()
    sys.addaudithook(guard)
    if job=='register':return register()
    cfg=obj('config.json')
    for k,v in cfg['local'].items():assert sha(k)==v
    split={r['g']:r for r in rows('split.csv')}
    if job in ('replay','build','audit'):permitted.update(p for p in sources if p.suffix=='.npz' and p.stem in graphs)
    if job in ('check','audit'):permitted.update(p for p in sources if p.suffix=='.csv')
    if job=='check':permitted.update(A/f'registry/{g}.npz' for g in graphs)
    if job=='build':permitted.update([A/'private/cases.csv',A/'layout.csv'])
    if job=='audit':permitted.update(S.parent/k for k in cfg['inputs'])
    for p in permitted:assert sha(p)==cfg['inputs'][rel(p)],p
    if job not in ('replay','check'):assert obj('baseline.json')['passed']
    local('core.py')
    if job in ('check','score','audit'):local('score.py')
    if job in ('score','audit'):local('summaries.py')
    if job=='audit':local('diagnostics.py')
    if job=='timing':local('experiment.py');local('inference.py');local('timing.py')
    if job in ('build','predict','modal'):local('experiment.py')
    if job in ('predict','modal'):local('inference.py')
    return globals()[job]()
(D/'logs').mkdir(exist_ok=True)
t=tic();v=dict(job=job,command=[sys.executable,'-I','-B',*sys.argv],start=now(),cpu=platform.processor(),python=sys.version,
                numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,threads=threadpool_info(),ok=False)
try:
    assert all(e['num_threads']==1 for e in v['threads'])
    v.update(result=run(),ok=True)
except BaseException:
    v['error']=traceback.format_exc();raise
finally:
    v.update(end=now(),seconds=tic()-t,peak_bytes=psutil.Process().memory_info().peak_wset,threads_end=threadpool_info(),
             scripts={q.name:sha(q) for q in D.glob('*.py')},config=sha('config.json') if Path('config.json').exists() else '')
    p='logs/'+job+dt.datetime.now().strftime('_%Y%m%d_%H%M%S_%f')
    ev=[dict(path=r,write=w,allowed=a,opens=n) for (r,w,a),n in sorted(log.items())]
    table(p+'.csv',ev,['path','write','allowed','opens'])
    v.update(blocked=sum(r['opens'] for r in ev if not r['allowed']),events=sha(p+'.csv'))
    dump(p+'.json',v)
    print(p,v.get('result'),v['seconds'],flush=True)
