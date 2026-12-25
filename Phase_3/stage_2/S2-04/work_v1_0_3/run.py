"""S2-04 analysis addendum, 1.0.3. Post-submission only, python -I -B run.py PHASE."""
import sys,os,json,io,csv,datetime,time,hashlib,math,traceback,itertools,statistics
from pathlib import Path
from collections import Counter,defaultdict
for p in ('MKL','OMP','OPENBLAS','BLIS','NUMEXPR'):os.environ[p+'_NUM_THREADS']='1'
import numpy as np,psutil,threadpoolctl
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
O=W.parent/'work';V=W.parent/'work_v1_0_2';K=W.parent/'key'/'decision.md'
ROOT=W.parents[3]
m=sys.argv[1]
assert m in ('pilot','effects','diff','check')
now=lambda:datetime.datetime.now().astimezone().isoformat()
start=now();clock=time.perf_counter()
rel=lambda p:p.relative_to(ROOT).as_posix()
digest=lambda b:hashlib.sha256(b).hexdigest()
peak=lambda:psutil.Process().memory_info().peak_wset/2**20
inputs={};out={};allow=set();records=Counter()
def hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    write=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p.is_relative_to(W) or (not write and p in allow)
    records[rel(p),'w' if write else 'r',int(ok)]+=1
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
def read(p,sha=None):
    assert p.resolve()==p
    allow.add(p)
    b=p.read_bytes();h=digest(b)
    assert (sha is None or sha==h) and inputs.setdefault(rel(p),h)==h,p
    return b
def parse(b):return csv.DictReader(io.StringIO(b.decode('utf-8-sig')))
def get(k,base=O):return read(base/k,registry[base][k])
def rows(k,base=O):return list(parse(get(k,base)))
def obj(k,base=O):return json.loads(get(k,base))
def here(k):return read(W/k)
def own(k):return list(parse(here(k)))
def arr(k,fields):
    with np.load(io.BytesIO(get(k)),allow_pickle=False) as f:return [f[a] for a in fields.split()]
def file(k,b):
    p=W/k
    assert p.resolve()==p and p.is_relative_to(W)
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
    if not k.startswith('logs/'):out[k]=digest(b)
def export(k,r):
    b=io.StringIO(newline='')
    f=csv.DictWriter(b,list(r[0]),lineterminator='\n')
    f.writeheader();f.writerows(r)
    file(k,b.getvalue().encode())
def dump(k,d):file(k,(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())+'\n').encode())
def code(k):exec(compile(here(k),k,'exec'),globals())
def previous(phase):
    z=json.loads(here('logs/'+phase+'.json'))
    assert z['ok']
    for k,v in z['outputs'].items():read(W/k,v)
    for k,v in z['inputs'].items():
        p=ROOT/k
        if p.parent==W:read(p,v)
    return z
def budget():
    assert peak()<3072 and time.perf_counter()-clock<900
def group(records,keys):
    d=defaultdict(list)
    for r in records:d[tuple(r[k] for k in keys.split())].append(r)
    return d
def near(x,y,eps=1.e-12):
    assert math.isclose(float(x),float(y),abs_tol=eps,rel_tol=0),(x,y)
def snapshot():
    np.eye(2)@np.eye(2)
    a=threadpoolctl.threadpool_info()
    require_pools(a)
    return a
code('portable.py')
receipt=W/'logs'/(m+'.json')
if receipt.exists():
    previous(m)
    print(m,'existing output verified')
    sys.exit()
before=snapshot()
ok=False;err=''
try:
    here('run.py');here('plan.md');here('scope.md')
    read(K,'532cda257c33fe90ebcca4ab7c45fbfed1bff77c687229c5650c3b400e473d7e')
    pins={O:'b5ea3cd44b9552c074e1aaab02936c8c10d696ec182cd5522267287756b0c5ad',
          V:'0467139b2faf6e0b2e9ca60586e76edfe06c990b44ae7f86ea985f216753a4ad'}
    registry={base:{r['file']:r['sha256'] for r in parse(read(base/'manifest.csv',h))} for base,h in pins.items()}
    assert len(registry[O])==995 and len(registry[V])==154
    if m!='pilot':previous('pilot')
    code(dict(pilot='pilot.py',effects='effects.py',diff='diff.py',check='check.py')[m])
    main()
    for k,h in inputs.items():assert digest((ROOT/k).read_bytes())==h,k
    assert all(z==1 for k,a,z in records)
    budget()
    ok=True
except BaseException:
    err=traceback.format_exc()
    raise
finally:
    after=snapshot()
    suffix=m if ok else m+'_failed_'+datetime.datetime.now().strftime('%H%M%S_%f')
    name='logs/'+suffix
    export(name+'.csv',[dict(path=k,action=a,allowed=z,n=v) for (k,a,z),v in sorted(records.items())])
    dump(name+'.json',dict(phase=m,start=start,end=now(),ok=ok,error=err,inputs=inputs,outputs=out,before=before,after=after,
        python=sys.version,numpy=np.__version__,threadpoolctl=threadpoolctl.__version__,psutil=psutil.__version__,
        seconds=time.perf_counter()-clock,peak_mib=peak(),access_sha=digest((W/(name+'.csv')).read_bytes())))
    print(m,ok,round(time.perf_counter()-clock,2),'s',round(peak(),2),'MiB')
