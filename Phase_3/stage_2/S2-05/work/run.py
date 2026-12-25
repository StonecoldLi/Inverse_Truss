"""S2-05/1.0.0. Launch each step as a separate isolated process. No historical runner."""
import os,sys,io,csv,json,hashlib,itertools,math,datetime,time,traceback,subprocess,contextlib
from pathlib import Path
from collections import Counter,defaultdict
for k in ('MKL','OPENBLAS','OMP','NUMEXPR','BLIS'):os.environ[k+'_NUM_THREADS']='1'
import numpy as np, psutil,threadpoolctl
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
O=ROOT/'Phase_3/stage_1/T05b'
todo=W.parents[1]/'astra_phase3_stage2_todo_v1.0_20261223.md'
PINS={'graph.npz':'c91796fb812ac3f0e4c545f7d50505c87264bc75b11ba3218de3801cf1dbe9a7',
      'profiles.npz':'9d05d0307136f9c057dbe2f32dde10a7ff75ae460aed656fbe3b9361fdf63d7d',
      'intervals.npz':'36e814d42566cbeec0bc3c92cbbec3208f894cbf247515519fa12d5342dd0ab2',
      'members.csv':'396cad9774b563680f1d03129db90ebf788e3e8ed38cb729aa3b823be75420db',
      'layout.csv':'946e596f64c507de40179c5fed215264e2d5da704711376a79f5fc8dbe09f148'}
phase=sys.argv[1]
# Allowed archive fields for each process. The inference worker has no filesystem grant.
stages={
 'pilot':('nominal.py','', 'graph profiles intervals members layout'),
 'design':('nominal.py','pilot','graph profiles intervals members layout'),
 'cal':('calibrate.py','design',''),
 'nullscreen':('calibrate.py','cal',''),
 'nullcheck':('nullmeter.py','nullscreen',''),
 'ocal':('opticalstage.py','design',''),
 'freeze':('freeze.py','cal nullcheck ocal',''),
 'synth':('synth.py','freeze','graph profiles members'),
 'screening':('router.py','synth',''),
 'grantG':('grant.py','screening','profiles'),
 'grantV':('grant.py','grantG','graph profiles'),
 'answer':('router.py','grantV',''),
 'opred':('router.py','synth',''),
 'submit':('submit.py','answer opred',''),
 'score':('scorestage.py','submit','profiles'),
 'audit':('audit.py','score','graph profiles intervals members layout')}
assert phase in stages
name,deps,historical=stages[phase]
now=lambda:datetime.datetime.now().astimezone().isoformat()
start=now();clock=time.perf_counter()
rel=lambda p:p.relative_to(ROOT).as_posix()
sha=lambda b:hashlib.sha256(b).hexdigest()
peak=lambda:psutil.Process().memory_info().peak_wset/2**20
inputs={};outputs={};approved=set();events=Counter();cache={};own={}
def hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    write=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=(p in approved and not write) or (p.is_relative_to(W) and write)
    events[rel(p),'w' if write else 'r',int(ok)]+=1
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
def read(p,h=None):
    assert p.resolve()==p and p.is_relative_to(ROOT)
    approved.add(p);b=p.read_bytes();v=sha(b)
    assert (h is None or h==v) and inputs.setdefault(rel(p),v)==v,p
    return b
def get(k):
    assert '..' not in k and (W/k).is_relative_to(W)
    if k.startswith('private/') and phase not in ('grantG','grantV','score','audit'):raise PermissionError(k)
    if k.startswith('results/') and phase not in ('audit',):raise PermissionError(k)
    if k not in own and not (k.endswith('.py') or k=='plan.md' or k.startswith('logs/')):raise PermissionError(k)
    return read(W/k,own.get(k))
def prior(s):
    if s in cache:return cache[s]
    d=json.loads(get('logs/'+s+'.json'))
    assert d['phase']==s and d['ok']
    for k,h in d['outputs'].items():assert own.setdefault(k,h)==h
    for a in stages[s][1].split():assert sha(get('logs/'+a+'.json'))==d['inputs'][rel(W/'logs'/(a+'.json'))];prior(a)
    for k,h in d['inputs'].items():
        if k.endswith('.py') or k.endswith('/plan.md') and (ROOT/k).parent==W:
            if (ROOT/k).parent==W:own[k.split('/')[-1]]=h
    cache[s]=d
    return d
def hist(k):
    assert k in PINS and k.split('.')[0] in historical.split()
    return read(O/k,PINS[k])
def file(k,b):
    p=W/k
    assert p.resolve()==p and p.is_relative_to(W)
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        approved.add(p);assert sha(p.read_bytes())==sha(b),p
    else:
        with p.open('xb') as f:f.write(b)
    if not k.startswith('logs/'):outputs[k]=sha(b)
def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def dump(k,v):file(k,(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2,default=encode)+'\n').encode())
def obj(k):return json.loads(get(k))
def parse(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def rows(k):return parse(get(k))
def table(k,v):
    assert len(v)>0,k
    f=io.StringIO(newline='');w=csv.DictWriter(f,list(v[0]),lineterminator='\n')
    w.writeheader();w.writerows(v);file(k,f.getvalue().encode())
def pack(k,**data):
    b=io.BytesIO();np.savez(b,**data);file(k,b.getvalue())
def unpack(b,fields=None):
    with np.load(io.BytesIO(b),allow_pickle=False) as f:return {a:f[a] for a in (fields.split() if fields else f.files)}
def load(k):return unpack(get(k))
def code(k):exec(compile(get(k),k,'exec'),globals())
def rng(s,*keys):return np.random.Generator(np.random.PCG64([2026122505,s,*map(int,keys)]))
def budget():
    assert peak()<4096 and time.perf_counter()-clock<1800
def snap():
    np.eye(2)@np.eye(2)
    a=threadpoolctl.threadpool_info()
    assert any(t['user_api']=='blas' for t in a) and all(t['num_threads']==1 for t in a)
    return a
receipt=W/'logs'/(phase+'.json')
if receipt.exists():
    rec=prior(phase)
    for k,h in rec['outputs'].items():read(W/k,h)
    print(phase,'already done, outputs OK')
    sys.exit()
before=snap();ok=False;error=''
try:
    for s in deps.split():prior(s)
    get('run.py');get('plan.md')
    code(name);main()
    for k,v in inputs.items():assert sha((ROOT/k).read_bytes())==v,k
    assert all(t==1 for k,a,t in events)
    budget()
    assert sum(q.stat().st_size for q in W.rglob('*') if q.is_file())<2**30
    ok=True
except BaseException:
    error=traceback.format_exc()
    raise
finally:
    after=snap()
    tag=phase if ok else phase+'_failed_'+datetime.datetime.now().strftime('%H%M%S_%f')
    k='logs/'+tag
    table(k+'.csv',[dict(path=p,action=a,allowed=t,count=n) for (p,a,t),n in sorted(events.items())])
    approved.add(W/(k+'.csv'))
    dump(k+'.json',dict(phase=phase,start=start,end=now(),ok=ok,error=error,inputs=inputs,outputs=outputs,before=before,after=after,
        python=sys.version,numpy=np.__version__,threadpoolctl=threadpoolctl.__version__,psutil=psutil.__version__,
        seconds=time.perf_counter()-clock,peak_mib=peak(),access_sha=sha((W/(k+'.csv')).read_bytes())))
    print(phase,ok,round(time.perf_counter()-clock,2),'s',round(peak(),2),'MiB')
