"""S2-03. Receipted phases, graph shards, no empirical input in design or calibration."""
import os,sys,datetime,time,traceback,math,json,hashlib,io,csv,struct,subprocess,itertools
from pathlib import Path
from collections import defaultdict,Counter
from types import ModuleType
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np,scipy,psutil,threadpoolctl
from scipy.special import ndtri
from scipy.sparse.linalg import splu
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
P=W.parents[2]
ROOT=P.parent
S1=P/'stage_1'
F=S1/'Stage1_Framework'
R=S1/'T03-A'
A=S1/'T04-A'
S=P/'stage_2'
O=S/'S2-01/work'
G=list(range(25,55))
mode=sys.argv[1]
g=int(sys.argv[2]) if len(sys.argv)>2 else 0
assert g in G+[0]
pins={F:'ff2e5457a78155031c4f4edb05a3456fd0c933a681ac43325430e0f37ad9763a',
      R:'b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7',
      A:'ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf',
      O:'74db5ee088ef59014c0ae1a1e49547747e56869042507463294118fb31d70266'}
started=time.perf_counter()
now=lambda:datetime.datetime.now().astimezone().isoformat()
key=lambda p:p.relative_to(ROOT).as_posix()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for a in iter(lambda:f.read(2**20),b''):h.update(a)
    return h.hexdigest()
def peak():return psutil.Process().memory_info().peak_wset/2**20
def threads():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(r['num_threads']==1 for r in t)
    return t
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_bytes())
def arrays(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def folder(stage,i):return W/'artifacts'/stage/f'g{i}'
def ticket(stage,i):return folder(stage,i)/'receipt.json'
out=folder(mode,g)
receipt=ticket(mode,g)
log=W/'logs'/f'{mode}_{g}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
log.mkdir(parents=True)
foreign={}
inputs={}
opened=Counter()
writes={}
cats={}
def hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    ok=p.is_relative_to(W) or (not wr and p in foreign)
    opened[key(p),'w' if wr else 'r',int(ok)]+=1
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
def pin(p,h=None):
    assert p.resolve()==p
    if not p.is_relative_to(W):foreign[p]=1
    if key(p) not in inputs:inputs[key(p)]=sha(p)
    assert h is None or h==inputs[key(p)],p
    return p
def src(base,n):
    if base not in cats:
        cats[base]={r.get('file',r.get('path')):r['sha256'] for r in rows(pin(base/'manifest.csv',pins[base]))}
    if base==R:assert n==f'registry/{g}.npz' and g in G
    elif base==F:assert n=='split.csv'
    elif base==A:assert mode=='generate' and n=='truth.csv'
    elif base==O:assert n in ('sources.py','threshold.py','cuts.csv','null_check.csv') or n in (f'calibration/g{g}_main_raw.npz',f'verification/g{g}_main_raw.npz')
    else:raise AssertionError(base)
    return pin(base/n,cats[base][n])
def module(name,p):
    m=ModuleType(name)
    m.__file__=str(p)
    sys.modules[name]=m
    exec(compile(p.read_bytes(),str(p),'exec'),vars(m))
    return m
def file(p,b):
    p=out/p
    assert p.resolve()==p and p.is_relative_to(W)
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert sha(p)==hashlib.sha256(b).hexdigest(),p
    else:
        with p.open('xb') as f:f.write(b)
    if not p.is_relative_to(log) and p!=receipt:writes[key(p)]=sha(p)
def dump(p,d):
    def default(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    file(p,(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=default)+'\n').encode())
def table(p,data,fields=None):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=fields or list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    file(p,buf.getvalue().encode())
def archive(p,**a):
    buf=io.BytesIO()
    np.savez(buf,**a)
    file(p,buf.getbuffer())
def get(stage,i,n):
    r=obj(pin(ticket(stage,i)))
    p=folder(stage,i)/n
    return pin(p,r['outputs'][key(p)])
def cfg(rate,arm,noise='main'):return f'{noise}{rate}_{arm}'
def budget():
    assert peak()<3584 and time.perf_counter()-started<5400
def execute(name):
    p=pin(W/name)
    exec(compile(p.read_bytes(),str(p),'exec'),globals())
def confirm(stage,i):
    r=obj(pin(ticket(stage,i)))
    for k,h in r['outputs'].items():pin(ROOT/k,h)
    for k,h in r['inputs'].items():
        p=ROOT/k
        if p.parent==W:pin(p,h)
info=dict(start=now(),phase=mode,g=g,before=threads(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
          psutil=psutil.__version__,threadpoolctl=threadpoolctl.__version__)

V='S2-03/1.1.0'
B=W.parent/'work'
REV=W.parent/'review'
def base(n):
    if n in ('submitted.csv','labels.csv','scored.csv','empty_intervals.csv','grid.csv','overview.csv'):
        assert mode in ('resolve','score','report','check')
    if n.endswith('/frames.npz'):assert mode in ('submit','score')
    if n.endswith('/labels.csv'):raise PermissionError(n)
    return pin(B/n,original[n])
def bound(stage,name):
    return get(stage,0,W/name)
def nominal():
    x=sources.read_registry(src(R,f'registry/{g}.npz'))
    source='pilot' if g in (35,44,53) else 'design'
    a=arrays(base(f'artifacts/{source}/g{g}/operator.npz'))
    lays={(int(k.split('_')[0]),k.split('_')[1]):v for k,v in a.items() if '_' in k}
    return x,a['G'],a['N'],a['mu'],a['sigma'],lays
def payload(a):
    return np.ascontiguousarray(a,dtype='<f8').tobytes()
def digest(a):
    return hashlib.sha256(payload(a)).hexdigest()
try:
    if receipt.exists():
        confirm(mode,g)
        info.update(reused=True,success=True)
    else:
        for n in ('plan.md','rules.json','run.py'):pin(W/n)
        rules=obj(W/'rules.json')
        assert rules['version']==V
        original={r['file']:r['sha256'] for r in rows(pin(B/'manifest.csv',rules['original']))}
        mc=module('threshold',src(O,'threshold.py'))
        engine=module('engine',base('engine.py'))
        sources=module('sources',src(O,'sources.py'))
        assert engine.VERSION=='S2-03/1.0.0' and mc.VERSION==rules['engine']
        split={int(r['g']):{k:r[k] for k in ('g','family','scale','design','role','p','members','free_z','loads','parent','sigma_C06','sigma_WX')} for r in rows(src(F,'split.csv'))}
        assert sorted(split)==G and len(set(r['parent'] for r in split.values()))==30
        assert all(r['role']=='dev' and r['loads']=='C06|W+X' for r in split.values())
        if mode in ('pilot','cal10','calx','submit','score'):execute('models.py')
        execute(dict(pilot='calibrate.py',cal10='calibrate.py',calx='calibrate.py',submit='submit.py',
                     freeze='freeze.py',resolve='resolve.py',score='evaluate.py',report='tables.py',check='check.py')[mode])
        main()
        budget()
        for p in foreign:assert sha(p)==inputs[key(p)]
        assert not any(not k[2] for k in opened)
        info.update(success=True,history_unchanged=True)
        dump(receipt,dict(phase=mode,g=g,at=now(),inputs=inputs,outputs=writes))
except BaseException:
    info.update(success=False,error=traceback.format_exc())
    raise
finally:
    info.update(end=now(),seconds=time.perf_counter()-started,peak_mib=peak(),after=threads(),
                inputs=inputs,outputs=writes,denied=sum(v for k,v in opened.items() if not k[2]))
    table(log/'access.csv',[dict(path=p,mode=m,allowed=a,opens=n) for (p,m,a),n in sorted(opened.items())])
    info['access_sha256']=sha(log/'access.csv')
    dump(log/'session.json',info)
    print(mode,g,info['success'],round(info['seconds'],2),round(info['peak_mib'],1),flush=True)
