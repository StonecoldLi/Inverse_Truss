"""Physical predictors and post-freeze checks; cd T03-B/physical, python -I -B run.py stage."""
import os,sys,json,hashlib,csv,datetime,time,traceback,ast,platform,io,types
from pathlib import Path
for k in ('OPENBLAS','MKL','OMP','BLIS','NUMEXPR'):os.environ[k+'_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
B=D.parent
A=B.parent/'T03-A'
ROOT=A.parents[2]
def need(a,msg):
    if not a:raise ValueError(str(msg))
need(Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize,'cwd / -I -B')
stage=sys.argv[1]
verify=len(sys.argv)==3 and sys.argv[2]=='verify'
need(stage in ('base','11','29','47','summary'),'stage')
graphs=['%02d'%i for i in range(55)]
src={'manifest.csv','advanced.py','observations.py','initial.py'}|{f'{k}/{g}.npz' for k in ('registry','replay') for g in graphs}
allowed={A/s for s in src}
if stage.isdigit():
    allowed.update([B/'requests.csv',B/'nn'/(stage+'_B.csv'),B/'nn'/(stage+'_B.csv.sha256')])
if stage=='summary':
    allowed.update([A/'private/cases.csv',A/'split.csv'])
    for g in graphs:
        allowed.add(A/'a0'/(g+'.npz'))
        if int(g)<25:allowed.add(A/'adv'/(g+'.npz'))
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
events=[]
def audit(ev,a):
    if ev not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(ROOT):return
    w=ev=='os.mkdir' or ev=='open' and bool(a[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    ok=(not w and p in allowed) or (p.is_relative_to(D) and (not w or not verify))
    events.append(dict(time=stamp(),event=ev,path=p.relative_to(ROOT).as_posix(),write=int(w),allowed=int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(audit)
meta=dict(stage=stage,time=stamp(),verify=verify,command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor(),ok=False,inputs={},sources={},outputs={})
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1<<20),b''):h.update(v)
    return h.hexdigest()
def pin(p,expected=None):
    s=sha(p)
    if expected is not None:need(expected==s,p)
    meta['inputs'][p.relative_to(ROOT).as_posix()]=s
    return s
def frozen(p):
    p=Path(p).resolve()
    pin(p,Path(str(p)+'.sha256').read_text(encoding='utf-8-sig').strip())
    return p
def old(k):
    p=A/k;pin(p,pins[k])
    return p
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(path,b):
    p=D/path
    if verify or p.exists():need(p.read_bytes()==b,p)
    else:
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:f.write(b)
def bind(path,b):
    s=hashlib.sha256(b).hexdigest()
    emit(path,b);emit(path+'.sha256',s.encode('ascii'))
    meta['outputs'][path]=s
def table(path,rows,keys=None):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=keys or list(rows[0]))
    w.writeheader();w.writerows(rows)
    data=b.getvalue().encode('utf-8-sig')
    if verify:
        a=read(frozen(path))
        actual=list(csv.DictReader(io.StringIO(b.getvalue(),newline='')))
        strip=lambda t:{k:v for k,v in t.items() if not k.endswith('ms')}
        need(len(a)==len(actual) and all(strip(q)==strip(y) for q,y in zip(a,actual)),path)
    else:bind(path,data)
def jsonout(path,out):
    bind(path,json.dumps(out,indent=2,allow_nan=False,default=lambda t:t.tolist()).encode('utf-8'))
def from_prior(file,names):
    tree=ast.parse(old(file).read_text(encoding='utf-8-sig'))
    chosen=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in names.split()]
    need(len(chosen)==len(names.split()),file)
    exec(compile(ast.Module(body=chosen,type_ignores=[]),file,'exec'),globals())
def threads():
    np.eye(2)@np.eye(2)
    q=threadpoolctl.threadpool_info()
    need(q and all(t['num_threads']==1 for t in q),'threads')
    return q
def local(file):
    meta['sources'][file]=sha(D/file)
    exec(compile((D/file).read_bytes(),file,'exec'),globals())
clock=time.perf_counter;begin=clock()
def elapsed(t):return 1000*(clock()-t)
try:
    import numpy as np, scipy, psutil,threadpoolctl
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.special import expit,logsumexp
    meta.update(numpy=np.__version__,scipy=scipy.__version__,before=threads())
    pin(A/'manifest.csv','b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7')
    pins={q['file']:q['sha256'] for q in read(A/'manifest.csv')}
    meta['sources'].update({k:sha(k) for k in ('run.py','plan.md')})
    FIELDS={'delta_mm','valid','sigma_mm'}
    GOLD=32;LOOP=24;TOL=1.e-7
    from_prior('observations.py','check')
    from_prior('initial.py','complete rank project')
    from_prior('advanced.py','nuisance proposal fit1 assemble combine dot predict grid joint')
    if stage=='summary':local('summary.py');meta['result']=summary()
    else:
        local('integrals.py')
        local('predictors.py')
        if stage=='base':meta['result']=base()
        else:local('network.py');meta['result']=net()
    meta.update(after=threads())
    need(all(q['allowed'] for q in events),'audit')
    meta.update(ok=True)
except BaseException:
    meta['error']=traceback.format_exc()
    raise
finally:
    meta.update(ended=stamp(),events=len(events),blocked=sum(1-q['allowed'] for q in events),seconds=clock()-begin)
    if 'psutil' in globals():meta['peak_bytes']=psutil.Process().memory_info().peak_wset
    print('physical',stage,meta['ok'],meta['seconds'],meta['events'],meta['blocked'],meta.get('result'),flush=True)
    if not verify:
        name='logs/'+stage+'_'+datetime.datetime.now().strftime('%H%M%S_%f')
        table(name+'.csv',list(events))
        emit(name+'.json',json.dumps(meta,indent=2,allow_nan=False,default=lambda x:x.tolist()).encode('utf-8'))
