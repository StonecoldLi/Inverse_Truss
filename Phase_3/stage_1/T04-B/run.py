"""Run a single T04-B job with scoped data access. Python 3.9, -I -B."""
import sys, os, time, csv, io, hashlib, json, traceback, datetime, platform
from pathlib import Path
from collections import Counter
start=time.perf_counter()
cpu=time.process_time()
D=Path(__file__).resolve().parent
os.chdir(D)
assert D.name=='T04-B' and __debug__ and sys.flags.isolated and sys.dont_write_bytecode
S=D.parent
T=S/'T04-A'
proj=S.parent.parent
todo=S.parent/'astra_phase3_stage1_todo_v1.0_20261221.md'
cmd=sys.argv[1]
f=int(sys.argv[2]) if cmd=='fit' else None
assert (cmd=='fit' and f in range(3) and len(sys.argv)==3) or (cmd in ['register','route','freeze','predict','score','report','verify','index','tick'] and len(sys.argv)==2)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
stamp=datetime.datetime.now().astimezone()
tag=stamp.strftime('%Y%m%d_%H%M%S_%f')+'_'+'_'.join(sys.argv[1:])
Path('logs').mkdir(exist_ok=True)
outlog='logs/'+tag
events=[]
files=['manifest.csv','split.csv','cases.csv','truth.csv','thresholds.csv','hard_keys.csv','baseline.json']
newdocs=[todo,S/'T03-B_Review_KR/decision.md',S/'T04-A_Review_KR/decision.md',S/'T04-A_Review_KR/evidence.md',S/'T03-B_Review_KR/evidence.md',S/'T03-B/split.csv']
allowed={'register':newdocs+[T/k for k in files],'route':[T/'truth.csv'],'score':[T/'truth.csv',T/'hard_keys.csv',T/'cases.csv'],'verify':[T/k for k in files]+newdocs,'tick':[todo]}
ext={os.path.normcase(str(p)) for p in allowed.get(cmd,[])}
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=os.path.abspath(os.fsdecode(args[0]))
    if not os.path.normcase(path).startswith(os.path.normcase(str(proj)+os.sep)):return
    k=os.path.relpath(path,D).replace('\\','/')
    write=bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
    ok=not k.startswith('../')
    if not ok:ok=os.path.normcase(path) in ext and (not write or cmd=='tick')
    if not write and cmd in ['fit','predict'] and not k.startswith('logs/') and k not in finished:
        ok=k in ['run.py','model.py','pipeline.py','routes.json','config.json','freeze.json','split.csv']
        if cmd=='fit':ok|=k in [f'routing/f{f}/{x}.csv' for x in ('fit','health')]
        else:ok|=k in [f'routing/f{i}/evaluate.csv' for i in range(3)]+[f'fold{i}.json' for i in range(3)]
    events.append((k,'w' if write else 'r',int(ok)))
    if not ok:raise PermissionError((cmd,k))
sys.addaudithook(guard)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as h:yield from csv.DictReader(h)
finished=set()
def put(p,b):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    finished.add(os.path.relpath(p,D).replace('\\','/'))
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('Output differs, preserve original: '+str(p))
    else:
        with p.open('xb') as h:h.write(b)
def save(p,r):
    put(p,(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def table(p,r,fields=None):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=fields or list(r[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(r)
    put(p,b.getvalue().encode('utf-8'))
def module(p):
    exec(compile(Path(p).read_bytes(),p,'exec'),globals())
def pinned(p,h):
    assert sha(p)==h,p
def relative(p):return os.path.relpath(p,D).replace('\\','/')
def digest(paths):return {relative(p):sha(p) for p in paths}
status='interrupted'
stats={}
versions={}
pools=[]
try:
    import numpy as np, scipy, psutil, threadpoolctl
    from scipy.special import expit,log_expit
    from scipy.optimize import minimize
    versions=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,psutil=psutil.__version__)
    pools=threadpoolctl.threadpool_info()
    assert all(x['num_threads']==1 for x in pools)
    module('model.py')
    module('pipeline.py')
    if cmd in ['report','verify','index','tick']:module(cmd+'.py' if cmd=='report' else 'verify.py')
    else:globals()['do_'+cmd]()
    status='ok'
except BaseException:
    status=traceback.format_exc()
    raise
finally:
    elapsed=time.perf_counter()-start
    runtime=time.process_time()-cpu
    mem=getattr(psutil.Process().memory_info(),'peak_wset',0) if 'psutil' in globals() else None
    src={k:sha(k) for k in sorted({'run.py'}|{p for p,_,a in events if p.endswith('.py') and a and not p.startswith('../')})}
    table(outlog+'.csv',[dict(path=k,mode=m,allowed=a) for k,m,a in events])
    log=dict(command=[sys.executable,'-I','-B']+sys.argv,started=stamp.isoformat(),status=status,wall_s=elapsed,cpu_s=runtime,peak_bytes=mem,versions=versions,threads=pools,stats=stats,source=src,blocked=sum(not a for _,_,a in events),events_sha=sha(outlog+'.csv'))
    save(outlog+'.json',log)
    print(cmd,stats,round(elapsed,3),'s',outlog,status[:10])
