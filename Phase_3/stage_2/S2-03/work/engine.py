"""Exact diagonal specialization of the frozen unprojected A0 interface."""
import numpy as np, hashlib, json
from scipy.special import ndtri
import threshold as mc
assert mc.VERSION=='S2-01/A0/1.0.0'
VERSION='S2-03/1.0.0'
class Diag:
    __array_priority__=10000
    def __init__(self,x):self.diag=x
    @property
    def T(self):return self
    def __rmatmul__(self,x):return x*self.diag

def fingerprint(sp,noise):
    # Same canonical bytes as threshold.fingerprint, streaming the diagonal covariance.
    h=hashlib.sha256()
    for k in sorted(sp):
        v=sp[k]
        h.update(k.encode()+b'\0')
        if k=='cov':
            q=len(v)
            h.update(str((q,q)).encode()+b'\0')
            for start in range(0,q,64):
                s=v[start:start+64]
                mat=np.zeros((len(s),q),dtype='<f8')
                i=np.arange(len(s))
                mat[i,start+i]=s
                h.update(memoryview(mat).cast('B'))
        elif isinstance(v,np.ndarray):
            h.update(str(v.shape).encode()+b'\0')
            h.update(memoryview(np.ascontiguousarray(v,dtype='<f8')).cast('B'))
        else:h.update(json.dumps(v,ensure_ascii=False,separators=(',',':')).encode())
        h.update(b'\0')
    h.update(noise.encode())
    return h.hexdigest()
def model(sp,noise):
    assert set(sp)==mc.SPEC and sp['validated'] is True and sp['linear_axial'] is True
    assert sp['family'] in ('C1','C2','F1') and sp['loads']==('C06','W+X') and sp['support'] and sp['reference']=='paired'
    assert (sp['profile'],noise) in [('declared','declared'),('geo10','main')]
    m,q=len(sp['ids']),len(sp['channels'])
    assert q>=2 and q%2==0 and m>=4
    for k in ('channels','ids'):
        assert type(sp[k]) is tuple and len(set(sp[k]))==len(sp[k]) and all(type(t)==str and t and '|' not in t for t in sp[k])
    T,rho,D,var=[sp[k] for k in ('T','rho','directions','cov')]
    for a0,sh in [(T,(m,q)),(rho,(m,)),(D,(q,2)),(var,(q,))]:
        assert a0.dtype==np.float64 and a0.shape==sh and np.isfinite(a0).all()
    assert (D[1::2,0]==0).all() and (D[::2,1]==0).all()
    assert rho.min()>0 and rho.max()<=1+1e-10 and var.min()>=.0002-1e-16 and var.max()/var.min()<=1e12
    if noise=='main':assert np.array_equal(var,np.tile(var[:2],q//2))
    L=np.sqrt(var)
    W=1/L
    U=np.ascontiguousarray(T*W)
    a=np.einsum('ij,ij->i',U,U)
    cap=.8/(1-.8*rho)
    ok=a*cap**2>1e-14
    assert ok.any()
    return dict(version=mc.VERSION,model_id=fingerprint(sp,noise),noise=noise,projection='raw',
                ids=sp['ids'],channels=sp['channels'],loads=sp['loads'],support=sp['support'],reference='paired',
                q=q,m=m,dim=q,L=Diag(L),W=Diag(W),U=U,a=a,cap=cap,ok=ok,rho=rho,union=float(ndtri(1-.05/m)**2))
def fit_one(m,cuts,x):
    o=dict(channels=m['channels'],loads=m['loads'],support=m['support'],reference=m['reference'],
        model_id=m['model_id'],delta=x,valid=np.ones(m['q'],bool))
    v=mc.infer(m,cuts,o,'mc')
    if v['interval']:v['interval']=[min(.8,max(0.,a)) for a in v['interval']]
    return v
