"""Input-free boundary tests for the posterior partition in physics.py."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import sys
import hashlib,json,scipy
sys.path.insert(0,str(Path(__file__).resolve().parent))
assert not sys.flags.optimize and sys.flags.isolated and sys.dont_write_bytecode
import physics as frozen
import physics_compat as physics
import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp
rules={}
for n in (16,32,64,128):
    x,w=np.polynomial.legendre.leggauss(n)
    rules[n]=((1+x)/2,w/2)
env=dict(rules=rules)
a=np.array([0.,.1,5.,3.,1000.,1000.])
b=np.array([0.,-.5,2.,1.,600.,-100.])
h=np.array([.3,.7,.4,.3,0.,.1])
# Independent direct integration in d with analytically centred exponent.
def integrate(A,B,H):
    c=min(.8/(1-.8*H),max(0,B/A)) if A else 0.
    mode=c*(B-.5*A*c)
    def pdf(d):
        x=d/(1.-d*H)
        return np.exp(x*(B-.5*A*x)-mode)
    val,err=quad(pdf,0,.8,epsabs=1.e-13,epsrel=1.e-12)
    assert err<1.e-10
    return mode+np.log(val/.8)
ell=np.array([integrate(*t) for t in zip(a,b,h)])
checks=[]
def test(size,ids):
    sel=np.isin(np.arange(size),ids)
    z=physics.posterior(env,a[:size],b[:size],h[:size],None,sel)
    e=ell[:size]
    assert abs(z['logit_d']-(logsumexp(e)-np.log(size)))<1e-10
    if all(sel) or not any(sel):assert z['logit_in']==''
    else:
        expect=logsumexp(e[sel])-logsumexp(e[~sel])
        assert abs(z['logit_in']-expect)<1e-10
        assert z==frozen.posterior(env,a[:size],b[:size],h[:size],None,sel)
    print(size,ids,z['logit_d'],z['logit_in'])
    checks.append(dict(n=size,indices=ids,logit_d=z['logit_d'],logit_in=z['logit_in']))
for n in (4,6):
    for subset in ([],[0],[0,1,2],[n-2],[1,2,n-1],list(range(n))):
        test(n,subset)
D=Path(__file__).resolve().parent
receipt=dict(passed=len(checks),scipy=scipy.__version__,atol=1e-10,
    sha256={p:hashlib.sha256((D/p).read_bytes()).hexdigest() for p in ('physics.py','physics_compat.py','test_partition.py')},results=checks)
path=D/'partition.json'
if path.exists():assert json.loads(path.read_text())==receipt
else:
    with path.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2,allow_nan=False)
print('12/12')
