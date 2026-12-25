"""S2-04 1.0.2. Run new stages separately with python -I -B run.py STAGE."""
import os,sys,datetime,hashlib,io,csv,json,time,subprocess,traceback,math
from pathlib import Path
from collections import Counter,defaultdict
from types import ModuleType
for prefix in ('MKL','OMP','OPENBLAS','BLIS','NUMEXPR'):
    os.environ[prefix+'_NUM_THREADS']='1'
import numpy as np,threadpoolctl,psutil
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
O=W.parent/'work';R=W.parent/'review';ROOT=W.parents[3]
T=W.parents[1]/'astra_phase3_stage2_todo_v1.0_20261223.md'
G=[i for i in range(25,55) if i not in (35,53)]
mode=sys.argv[1]
script={'pilot':'trial','trial':'trial','seal':'trial','compare':'compare','release':'release','quality':'quality'}[mode]
now=lambda:datetime.datetime.now().astimezone().isoformat()
start=now();tic=time.perf_counter()
peak=lambda:psutil.Process().memory_info().peak_wset/2**20
rel=lambda p:p.relative_to(ROOT).as_posix()
H=lambda b:hashlib.sha256(b).hexdigest()
def pools():
    np.eye(2)@np.eye(2)
    p=threadpoolctl.threadpool_info()
    assert p and all(r['num_threads']==1 for r in p)
    return p
before=pools()
inputs={};outputs={};opens=Counter();allow=set()
def hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC))
    valid=p.is_relative_to(W) or (not wr and p in allow)
    opens[rel(p),'write' if wr else 'read',int(valid)]+=1
    if not valid:raise PermissionError(p)
sys.addaudithook(hook)
def read(p,h=None):
    assert p.resolve()==p
    allow.add(p)
    b=p.read_bytes()
    s=H(b)
    assert (h is None or s==h) and inputs.setdefault(rel(p),s)==s,p
    return b
def old(k):
    return read(O/k,index[k])
def decode(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def rows(k):return decode(old(k))
def here(k):return read(W/k)
def npz(k):
    with np.load(io.BytesIO(old(k)),allow_pickle=False) as f:return {n:f[n] for n in f.files}
def put(k,b):
    p=W/k
    assert p.resolve()==p and p.is_relative_to(W)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert H(p.read_bytes())==H(b),p
    else:
        with p.open('xb') as f:f.write(b)
    if not k.startswith('logs/'):outputs[k]=H(b)
def table(k,a,fields=None):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fields or list(a[0]),lineterminator='\n')
    w.writeheader();w.writerows(a)
    put(k,f.getvalue().encode())
def dump(k,a):
    put(k,(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())+'\n').encode())
def lib(k,b):
    m=ModuleType(k);m.__file__=k
    exec(compile(b,k,'exec'),vars(m))
    return m
def previous(stage):
    z=json.loads(here('logs/'+stage+'.json'))
    assert z['success']
    for k,h in z['outputs'].items():assert H(here(k))==h
    for k,h in z['inputs'].items():
        if (ROOT/k).parent==W and k.endswith(('.py','.md')):read(ROOT/k,h)
    return z
def budget():
    assert peak()<4096 and time.perf_counter()-tic<3600
receipt=W/'logs'/(mode+'.json')
if receipt.exists():
    previous(mode)
    print('Already complete and verified',mode)
    sys.exit()
success=False;err=''
try:
    index={r['file']:r['sha256'] for r in decode(read(O/'manifest.csv','b5ea3cd44b9552c074e1aaab02936c8c10d696ec182cd5522267287756b0c5ad'))}
    assert len(index)==995
    here('run.py');here('plan.md')
    exec(compile(here(script+'.py'),script+'.py','exec'),globals())
    main()
    for k,h in list(inputs.items()):assert H((ROOT/k).read_bytes())==h
    budget()
    success=True
except BaseException:
    err=traceback.format_exc()
    raise
finally:
    after=pools()
    name=mode if success else mode+'_failed_'+datetime.datetime.now().strftime('%H%M%S_%f')
    table('logs/'+name+'.csv',[dict(path=k,access=a,allowed=v,count=n) for (k,a,v),n in sorted(opens.items())])
    dump('logs/'+name+'.json',dict(stage=mode,start=start,end=now(),success=success,error=err,
        seconds=time.perf_counter()-tic,peak_mib=peak(),before=before,after=after,python=sys.version,numpy=np.__version__,
        inputs=inputs,outputs=outputs,access_sha256=H((W/'logs'/(name+'.csv')).read_bytes())))
    print(mode,success,round(time.perf_counter()-tic,2),flush=True)
