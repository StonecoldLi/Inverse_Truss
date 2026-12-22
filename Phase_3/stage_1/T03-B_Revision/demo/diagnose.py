"""Standalone single-case replay. Python >=3.9 + NumPy + SciPy. No training, no truth or history imports.
Usage: python -I -B diagnose.py sample01 [path/to/observation.npz]
"""
import os
for key in ('MKL','OMP','OPENBLAS','BLIS','NUMEXPR'):os.environ[key+'_NUM_THREADS']='1'
from pathlib import Path
import sys,hashlib,json
import numpy as np
from scipy.special import logsumexp,expit
from scipy.optimize import brentq

def require(q,why):
    if not q:raise ValueError(why)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(folder,case=None):
    root=Path(folder)
    model=root/'nominal.npz';policy=json.loads((root/'policy.json').read_bytes())
    require(sha(model)==policy['template_sha256'],'mismatched nominal template')
    with np.load(model,allow_pickle=False) as src:x=dict(src)
    with np.load(Path(case) if case else root/'observation.npz',allow_pickle=False) as src:y=dict(src)
    return x,y,policy
def validate(x,y,q):
    require(set(x)=={'T','rho','member_ids','pick','sigma','axis','loads','unit'},'unexpected nominal field')
    require(set(y)=={'delta_mm','valid','sigma_mm'},'expected three observation fields only')
    m=len(x['rho']);p=len(x['pick'])
    require(x['axis'].item()=='Z' and x['unit'].item()=='mm' and list(x['loads'])==['C06','W+X'],'wrong channel metadata')
    require(m>10 and x['T'].shape==(m,p,2) and len(set(x['member_ids']))==m and len(set(x['pick']))==p,'template mismatch')
    require(np.isfinite(x['T']).all() and np.all((x['rho']>=0)&(x['rho']<=1+1e-7)),'invalid template')
    require(y['delta_mm'].shape==(1,p,2) and y['delta_mm'].dtype==np.float64 and np.isfinite(y['delta_mm']).all(),'one finite FP64 case required')
    require(y['valid'].shape==(1,p,2) and y['valid'].dtype==bool and y['valid'].all(),'no imputation in this study')
    require(y['sigma_mm'].shape==(1,2) and y['sigma_mm'].dtype==np.float64 and np.array_equal(y['sigma_mm'][0],q['sigma_mm']),'unexpected measurement error')
    require(np.all(y['sigma_mm']>=.01) and (np.array_equal(y['sigma_mm'][0],x['sigma']) or np.all(y['sigma_mm']==.01)),'unsupported scale')
    require(set(q['cuts'])=={'A0','P10','U3','M3','R3_11','R3_29','R3_47'} and all(np.isfinite(v) for v in q['cuts'].values()),'invalid thresholds')
    require(set(q['w'])=={'11','29','47'} and all(np.shape(v)==(72,) and np.all(np.isfinite(v)) for v in q['w'].values()),'invalid weights')
def select(score,k,tol=None):
    if len(score)==0:return np.empty(0,int),0
    if tol is None:tol=1e-7+1e-10*abs(score).max()
    idx=np.argsort(-score,kind='stable')
    z=-score[idx]
    j=first=0
    while j<min(k,len(idx)):
        end=int(np.searchsorted(z,z[j]+tol,side='right'))
        if not j:first=end
        if end>k:break
        j=end
    return idx[:j],first
def gauss(n):
    u,w=np.polynomial.legendre.leggauss(n)
    return (u+1)/2,w/2
quad={n:gauss(n) for n in (24,64)}
def bf(a,b,rho,cap):
    u,w=quad[24]
    peak_coeff=np.clip(np.divide(b,a,out=np.zeros_like(b),where=a>0),0.,cap)
    grad=b-a*peak_coeff
    span=96./np.maximum(np.hypot(grad,np.sqrt(96.*a))+abs(grad),1.e-100)
    ans=np.zeros((2,len(rho)))
    for side in (-np.minimum(peak_coeff,span),np.minimum(cap-peak_coeff,span)):
        v=side[:,None]*u
        c=peak_coeff[:,None]+v
        jac=1.+rho[:,None]*c
        d=c/(jac*.8)
        w1=np.exp(v*(grad[:,None]-a[:,None]*v*.5))/(jac*jac)
        ans[0]+=abs(side)*(w1@w)
        ans[1]+=abs(side)*((w1*(.1+37.8*d*(1.-d)**5))@w)
    return np.log(ans/.8)+peak_coeff*(b-.5*a*peak_coeff)
def hpd(a,b,rho):
    """Uniform prior on d. Density contours in d equal likelihood contours in c."""
    if a<1e-28:return None
    u,w=quad[64];upper=1/(1.25-rho);mode=np.clip(b/a,0,upper);s=b-a*mode
    radius=112./(np.hypot(s,np.sqrt(112.*a))+abs(s))
    left=-min(mode,radius);right=min(upper-mode,radius)
    def integ(d):
        v=d*u
        return d*(np.exp(v*(s-.5*a*v))/(1.+rho*(mode+v))**2@w)
    def bound(c):
        value=np.sqrt(s*s+2*a*c)
        lo=left if s<=0 and mode==0 else max(left,-2*c/(s+value)) if s>0 else max(left,(s-value)/a)
        hi=right if s>=0 and mode==upper else min(right,2*c/(value-s)) if s<0 else min(right,(s+value)/a)
        return lo,hi
    def obj(c):
        if c==0:return -.95
        low,high=bound(c)
        return (integ(high)-integ(low))/(integ(right)-integ(left))-.95
    X=brentq(obj,0.,max(left*(.5*a*left-s),right*(.5*a*right-s)),xtol=1e-14)
    lo,hi=bound(X)
    return [0. if lo<=-mode else (mode+lo)/(1.+rho*(mode+lo)),
            .8 if hi>=upper-mode else (mode+hi)/(1.+rho*(mode+hi))]
def diagnose(x,y,q,interval=True):
    validate(x,y,q)
    sigma=np.sqrt(2.)*y['sigma_mm'][0]
    z=(y['delta_mm'][0]/sigma).ravel()
    rho=x['rho'];ids=x['member_ids'];m=len(ids);cap=1/(1.25-rho)
    t=(x['T']/sigma).reshape(m,-1)
    a=np.einsum('ij,ij->i',t,t);b=t@z
    c=np.clip(np.divide(b,a,out=np.zeros_like(b),where=a*cap**2>1e-14),0.,cap)
    d=np.clip(c/(1.+rho*c),0.,.8)
    z0=np.linalg.norm(z);tol=1e-7+1e-10*z0
    r=np.linalg.norm(z-t*c[:,None],axis=1)
    r10=np.linalg.norm(z-t*(.1/(1-.1*rho))[:,None],axis=1)
    k10=select(-r10,10,tol)[0]
    lu,lm=bf(a,b,rho,cap)
    results={}
    def output(name,ix,n,score,valid,values=None):
        cut=float(q['cuts'][name])
        alarm=bool(score>cut and valid)
        group_ok=0<n<=3 and len(ix)>0
        first=ix[0] if n==1 and alarm and group_ok else None
        p=None if values is None else float(expit(logsumexp(values)-np.log(m)))
        rec=dict(score=float(score),threshold=cut,alarm=alarm,refusal=bool(n==0 or (alarm and not group_ok)),
            list_issued=ids[ix].tolist() if alarm and group_ok else [],
            unique_member=str(ids[first]) if first is not None else None,
            estimate=float(d[first]) if first is not None else None,
            posterior_damage_H0_vs_full_single=p)
        if name in ('U3','A0') and interval and first is not None:
            rec['HPD95_if_member_correct']=hpd(a[first],b[first],rho[first])
        results[name]=rec
    for name,ix in [('A0',np.arange(m)),('P10',k10)]:
        if not len(ix):
            output(name,ix,0,0.,False);continue
        sub,n=select(-r[ix],3,tol);low=r[ix].min()
        output(name,ix[sub],n,max(0.,z0*z0-low**2),z0-low>tol,lu if name=='A0' else None)
    gain=c*(2*b-a*c)
    def rank(name,values,bayes):
        ix,n=select(values,3)
        score=logsumexp(values[ix])-np.log(m) if len(ix) else -1.e100
        output(name,ix,n,score,len(ix) and gain.max()>1.e-14,values if bayes else None)
    rank('U3',lu,True);rank('M3',lm,True)
    tn=np.sqrt(a);zn=np.divide(b,tn,where=tn>1e-12,out=np.zeros_like(b))
    feats=np.column_stack([np.tanh(zn/3.),np.log1p(tn)/4.,d/.8,rho,np.tanh(gain/10),np.tanh((lm-lu)/3),np.tanh(lm/4),np.ones(m)])
    for seed in ('11','29','47'):
        w=np.array(q['w'][seed])
        rank('R3_'+seed,lm+np.tanh(feats@w[:64].reshape(8,8))@w[64:],False)
    return dict(scope='development_only',unit='fractional_E_loss',rods=m,points=len(x['pick']),methods=results)
if __name__=='__main__':
    if len(sys.argv) not in (2,3):raise SystemExit('Use: python -I -B diagnose.py sample01 [observation.npz]')
    print(json.dumps(diagnose(*pack(*sys.argv[1:])),ensure_ascii=False,indent=2,allow_nan=False))
