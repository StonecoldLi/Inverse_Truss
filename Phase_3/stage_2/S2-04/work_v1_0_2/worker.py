"""Isolated one-frame solver. No project reads permitted during inference."""
import os,sys,json,hashlib,time
for prefix in ('MKL','OMP','OPENBLAS','BLIS','NUMEXPR'):
    os.environ[prefix+'_NUM_THREADS']='1'
from pathlib import Path
from types import ModuleType
from collections import Counter
import numpy as np
from numpy.linalg import norm
import psutil,threadpoolctl
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
def send(obj):
    def convert(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    print(json.dumps(obj,default=convert,allow_nan=False,separators=(',',':')),flush=True)
def pools():
    np.eye(2)@np.eye(2)
    p=threadpoolctl.threadpool_info()
    assert p and all(r['num_threads']==1 for r in p)
    return p
def load(n):
    m=ModuleType(n)
    p=paths[n]
    m.__file__=str(p)
    exec(compile(p.read_bytes(),str(p),'exec'),vars(m))
    return m
def gradient_checks(x,pr,M):
    out=[]
    for role in ('upper_chord','lower_chord','web'):
        valid=np.flatnonzero(x['member_role']==role)
        i=int(valid[np.argmax(M['a'][valid])])
        for d in (.05,.35):
            u=x['T'][i];rho=x['rho'][i]
            phys=u/(1-rho*d)**2
            white=lambda q:M['W']@q.ravel()
            p=white(phys)
            baseline=pr.ref(i,d)
            hs=[1.e-4,5.e-5]
            refs=[(pr.ref(i,d+h)-pr.ref(i,d-h))/(2*h) for h in hs]
            for b,name in enumerate(('physics','0a-P','B11-S')):
                if b:
                    f,j=pr.eval(name,[i],[d])
                    j=j[0];gap=abs(f[0]-baseline[b-1]).max()
                    fds=[v[b-1] for v in refs]
                else:
                    def fwd(v):return u*v/(1-rho*v)
                    fds=[(fwd(d+h)-fwd(d-h))/(2*h) for h in hs]
                    j=phys;gap=0.
                a=white(j);jn=norm(a)
                cos=np.clip((p@a)/(norm(p)*jn),-1,1) if jn>1.e-7 else None
                for h,fd in zip(hs,fds):
                    err=norm(fd-j);limit=1.e-6+1.e-4*norm(j)
                    out.append(dict(role=role,i=i,member=M['ids'][i],d=d,branch=name,h=h,
                          original_gap_mm=gap,fd_error_mm=err,Jnorm_mm=norm(j),limit_mm=limit,
                          white_J=jn,physics_white_J=norm(p),cos=cos,angle_deg=np.degrees(np.arccos(cos)) if cos is not None else None,
                          passed=int(gap<1e-7 and err<=limit)))
    return out

def run_one(req):
    if known:
        assert set(req)=={'index','obs'}
        index=req['index']
        assert index in designated
    else:
        assert set(req)=={'obs'}
        index=None
    return solver.solve(np.array(req['obs'],dtype=float),index)

packet=json.loads(input())
paths={n:ROOT/k for n,(k,h) in packet['pins'].items()}
access=Counter();sealed=False
def hook(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    if sealed or p not in paths.values() or args[2]&(os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC):
        raise PermissionError(p)
    access[p.relative_to(ROOT).as_posix()]+=1
sys.addaudithook(hook)
for n,p in paths.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest()==packet['pins'][n][1]
before=pools()
known=packet['known']
engine=load('engine');mc=load('mc');src=load('src')
with np.load(paths['nominal'],allow_pickle=False) as data:
    x={k:data[k] for k in src.KEYS}
    M=mc.prepare(src.spec(x,packet['family'],'main'),'main','raw')
    assert M['model_id']==packet['model_id']
    C=mc.table(M,data['calibration'])
x['fixed']=np.setdiff1d(np.arange(x['xyz_m'].size),x['free'])
t=time.perf_counter()
pr=load('proxies').setup(x,load('frozen'),*(paths[q] for q in ('ops','model','w0','w1')))
setup_ms=1000*(time.perf_counter()-t)
diagnostic=packet.get('diagnostic',False)
assert type(diagnostic) is bool and (not diagnostic or known)
solver=(engine.KnownCapDiagnostic if diagnostic else engine.Solver)(M,C,pr,mc)
sealed=True
grad=gradient_checks(x,pr,M) if known and not diagnostic else []
designated={r['i'] for r in grad}
if diagnostic:
    for role in ('upper_chord','lower_chord','web'):
        v=np.flatnonzero(x['member_role']==role)
        designated.add(int(v[np.argmax(M['a'][v])]))
send(dict(grad=grad,setup_ms=setup_ms,model_id=M['model_id'],cut=C['mc']))
del packet,grad
while True:
    line=sys.stdin.readline()
    if not line or line=='end\n':break
    send(run_one(json.loads(line)))
    del line
send(dict(before=before,after=pools(),opens=access,reads_during_inference=0,
          peak_mib=psutil.Process().memory_info().peak_wset/2**20))
