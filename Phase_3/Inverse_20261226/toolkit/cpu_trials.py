"""Vectorized numerical verification of the B detector with NumPy and SciPy.
The score function sees ONLY the nominal whitened model and differences.
Frame creation, calibration/decision and evaluation are separate functions.
"""
import hashlib
import numpy as np
from scipy.special import erf,erfcx,logsumexp
from scipy.stats import beta
from integrals import evidence
from inverse import check

def detector(model, y):
    """Return score, pre-alarm list, unique and estimable leader and d.
    Same integral, tolerance and tie convention as scorer.Model, for many rows.
    """
    check(y.shape[1]==model.T.shape[1] and np.isfinite(y).all(),'bad differences')
    b=y@model.T.T
    s=model.s
    a=s**2
    l,h=model.lo,model.hi
    m=np.clip(b/np.maximum(a,1e-300),l,h)
    u=np.abs(b-a*m)*((m==l)|(m==h))
    w=h-l
    p=m*(b-.5*a*m)
    sw=s*w
    v=u/np.maximum(np.sqrt(2.)*s,1.e-150)
    e=erfcx(v)-np.exp(-u*w-.5*sw**2)*erfcx(v+sw/np.sqrt(2.))
    middle=erf(s*(m-l)/np.sqrt(2.))+erf(s*(h-m)/np.sqrt(2.))
    z=np.sqrt(np.pi/2)*np.where(u>0,e,middle)/np.maximum(sw,1.e-150)
    tiny=sw<.001
    z[:,tiny]=1.
    check(np.all(z>0),'bad integral')
    p+=np.log(z)
    if tiny.any():
        n=len(b)
        p[:,tiny]=evidence('B',np.tile(s[tiny],n),b[:,tiny].ravel(),
                            np.tile(model.rho[tiny],n),return_moments=False)[0].reshape(n,-1)
    p+=model.log_prior
    check(np.isfinite(p).all(),'nonfinite log weights')
    k=min(4,p.shape[1])
    idx=np.argpartition(p,-k,axis=1)[:,-k:]
    z=np.take_along_axis(p,idx,axis=1)
    order=np.argsort(-z,axis=1)
    idx=np.take_along_axis(idx,order,axis=1)
    z=np.take_along_axis(z,order,axis=1)
    if k==3:z=np.column_stack((z,np.full(len(z),-np.inf)))
    score=logsumexp(z[:,:3],axis=1)
    gap=z[:,:3]-z[:,1:]>1.e-12
    length=(gap*np.arange(1,4)).max(1)
    first=idx[:,0]
    pre=np.where(np.arange(3)<length[:,None],idx[:,:3]+1,0)
    valid=gap[:,0] & (s[first]>0)
    lead=np.where(valid,first+1,0)
    c=m[np.arange(len(first)),first]
    estimate=np.where(valid,c/(1.+model.rho[first]*c),0.)
    return score,pre,lead,estimate

def submit(arch,chunks):
    parts=[]
    for i,y in enumerate(chunks):
        values=detector(arch,y)
        if i==0:
            for j in range(min(4,len(y))):
                old=arch.score(y[j],return_moments=False)
                check(np.isclose(old['score'],values[0][j],rtol=1e-10,atol=1e-10),'scalar score')
                check(set(old['pre'])==set(values[1][j])-{0},'scalar list')
                check(np.isclose((old['point'] or 0.),values[3][j],rtol=1e-9,atol=1e-10),'scalar d')
        parts.append(values)
    return tuple(np.concatenate(v) for v in zip(*parts))

def issue(scores,cal_mask):
    score,pre,lead,estimate=scores
    n=int(cal_mask.sum())
    check(n>=200,'insufficient independent calibration')
    cuts=np.sort(score[cal_mask])[[int(np.ceil(n*.96))-1,int(np.ceil(n*.995))-1]]
    alarm=score>cuts[0]
    heads=pre*alarm[:,None]
    strict=(score>cuts[1])&(lead>0)
    w=np.where(strict,lead,0)
    val=np.where(strict,estimate,0.)
    h=hashlib.sha256()
    for a in (cuts,alarm,heads,w,val):h.update(a.tobytes())
    return cuts,alarm,heads,w,val,h.hexdigest()

def interval(k,n,tail):
    return (float(beta.ppf(tail,k,n+1-k)) if k else 0.,
            float(beta.isf(tail,k+1,n-k)) if k<n else 1.)

def grade(actions,st,truth,tail):
    cuts,alarm,heads,w,val,receipt=actions
    H=st==1
    D=st==2
    nh,nd=int(H.sum()),int(D.sum())
    check(nh*nd>0,'no evaluation set')
    fa=int(alarm[H].sum())
    hits=int(np.sum(D&alarm&(heads==truth[:,None]+1).any(1)))
    lo,hi=interval(hits,nd,tail)
    al,ah=interval(fa,nh,tail)
    right=(w==truth+1)&D
    wrong=(w>0)&~right
    return dict(n_cal=int((st==0).sum()),nh=nh,nd=nd,fa=fa,hits3=hits,alpha=fa/nh,
         alo=al,ahi=ah,R3=hits/nd,lo=lo,hi=hi,tail=tail,joint=int(ah<=.05 and lo>=.8),
         correct_strict=int(right.sum()),wrong_strict=int((wrong&D).sum()),health_strict=int((wrong&H).sum()),
         threshold=float(cuts[0]),write_threshold=float(cuts[1]),action_digest=receipt)

def roster(role,counts,stream):
    """Simulation ONLY. Member and severity values do not enter detector()."""
    n=sum(counts)
    r=stream(20).integers(3,size=n)
    t=np.zeros(n,int)
    for i,name in enumerate(('upper_chord','lower_chord','web')):
        t[r==i]=stream(21,i).choice(np.flatnonzero(role==name),size=int((r==i).sum()))
    d=stream(22).uniform(.1,.25,size=n)
    st=np.repeat(np.arange(3),counts)
    d[st<2]=0.
    t[st<2]=-1
    a=stream(24).permutation(n)
    return st[a],t[a],d[a]

def sim(arch,t,d,rg,width,cols,block=192):
    """Draw standardized differences of independent averages, 2 loads.
    Use a common union of nominal physical rows for a paired comparison.
    """
    for a in range(0,len(t),block):
        j=slice(a,a+block)
        v=t[j].clip(0)
        c=d[j]/(1.-d[j]*arch.rho[v])
        y=rg.standard_normal((len(v),2,width))[:,:,cols].reshape(len(v),-1)
        yield y+arch.T[v]*c[:,None]

