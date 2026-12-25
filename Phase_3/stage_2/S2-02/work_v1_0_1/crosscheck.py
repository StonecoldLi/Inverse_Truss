"""Arithmetic verification of frozen scores, with a direct inverse and no model imports."""
import os,sys,hashlib,json,time,csv
from pathlib import Path
from datetime import datetime
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np,psutil,threadpoolctl
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
R=W.parents[3]
B=W.parent/'work'
now=lambda:datetime.now().astimezone().isoformat()
start=time.perf_counter()
stamp=now()
np.eye(2)@np.eye(2)
before=threadpoolctl.threadpool_info()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(p):return p.relative_to(R).as_posix()
rec=json.loads((W/'score_receipt.json').read_bytes())
refs={**rec['inputs'],**rec['outputs']}
access={key(W/n):sha(W/n) for n in ('crosscheck.py','score_receipt.json')}
def src(p):
    h=sha(p)
    assert h==refs[key(p)]
    access[key(p)]=h
    return p
def rows(p):
    with src(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def blob(a):return hashlib.sha256(a.astype('<f8').tobytes()).hexdigest()
cuts={(int(r['g']),r['method']):float(r['cut']) for r in rows(B/'cuts.csv')}
scores={(int(r['g']),r['method'],int(r['j'])):r for r in rows(W/'spatial.csv')}
probes={(int(r['g']),int(r['j'])):r for r in rows(W/'baseline.csv')}
aux={(int(r['g']),int(r['j'])):r for r in rows(W/'diagnostic.csv')}
out=[]
for g in range(25,55):
    with np.load(src(B/f'nominal/g{g}.npz'),allow_pickle=False) as f:
        T=f['nominalT']
        rho=f['nominalrho']
        mu=f['nominaldirections'].sum(axis=1)
        sd=np.sqrt(f['nominalcov'].diagonal())
    p=len(sd)//2
    with np.load(src(B/f'observations/g{g}.npz'),allow_pickle=False) as f:
        x=f['z0']-mu
        y=f['z1']-mu
    h=p//2
    signs=np.array([1]*h+[0]*(p-2*h)+[-1]*h,dtype=float)
    # Build the same station profile, and enforce both load-wise conditions directly.
    signs/=np.sqrt((2*h)/p)
    b=(signs[:,None]*np.array([2.,-2.])*sd[:2]).ravel()
    assert np.allclose((b/sd).reshape(p,2).sum(axis=0),0.,atol=1e-12)
    assert np.allclose(((b/sd)**2).reshape(p,2).sum(axis=0),4*p)
    H=np.kron(np.ones((p,p))/p,np.eye(2))
    I=np.eye(2*p)
    xh=x+b
    yh=y+b
    direct=(((xh/sd)@(I-H))**2).sum(axis=1)
    check=np.array([float(aux[g,j]['spatial']) for j in range(174)])
    assert np.max(abs(direct-check))<1e-8
    U=T/sd
    for m,D,precision in [('nominal',yh,I),('paired',yh-xh,I*.5),('joint',yh-xh@H,I-H/2),('z0',x,I)]:
        expected=[probes[g,j] if m=='z0' else scores[g,m,j] for j in range(174)]
        raw=np.hstack((xh,yh)) if m=='joint' else D
        assert all(blob(ar)==r['input_sha'] for ar,r in zip(raw,expected))
        V=U@precision
        a=(V*U).sum(axis=1)
        proj=(D/sd)@V.T
        cap=.8/(1-.8*rho)
        coeff=np.clip(np.divide(proj,a,out=np.zeros_like(proj),where=a*cap**2>1e-14),0.,cap)
        stat=np.max((2*proj-a*coeff)*coeff,axis=1)
        err=np.max(abs(stat-np.array([float(r['score']) for r in expected])))
        cut=cuts[g,'nominal' if m=='z0' else m]
        n_diff=sum((s>cut)!=bool(int(r['alarm'])) for s,r in zip(stat,expected))
        assert err<1e-7 and n_diff==0
        out.append(dict(g=g,task=m,n=174,decision_differences=int(n_diff),max_gap=float(err)))
dest=W/'crosscheck.csv'
with dest.open('x',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(out)
after=threadpoolctl.threadpool_info()
assert all(r['num_threads']==1 for r in before+after)
assert all(sha(R/k)==v for k,v in access.items())
meta=dict(start=stamp,end=now(),inputs=access,outputs={key(dest):sha(dest)},threads_before=before,threads_after=after,
          peak_MiB=psutil.Process().memory_info().peak_wset/2**20,seconds=time.perf_counter()-start,
          n=sum(r['n'] for r in out),decision_differences=sum(r['decision_differences'] for r in out),
          max_gap=max(r['max_gap'] for r in out))
with (W/'crosscheck_receipt.json').open('x',encoding='utf8') as f:json.dump(meta,f,ensure_ascii=False,indent=2)
print(meta['n'],meta['decision_differences'],meta['max_gap'],meta['seconds'],meta['peak_MiB'])
