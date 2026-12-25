"""Local, deterministic interface reference for S3-03 artificial fixtures only.
No case files, labels, thresholds or random state. One-based rods in external packets.
"""
import math
import numpy as np
from scipy.special import roots_legendre, logsumexp

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def bounds(rho):
    return .1/(1-.1*rho), .25/(1-.25*rho)

X,W=roots_legendre(48)
X=(X+1.)/2.
W=W/2.

def conditional(method,s,b,rho):
    """Log evidence and moments conditional on rod i. Quadrature over c.
    s = whitened template norm, b = whitened scalar product. No rod prior here.
    Limited to the audit range. Integrate to both endpoints, splitting by peak drop.
    """
    s,b,rho=map(float,(s,b,rho))
    require(method in ('B','C') and 0<=s<=1000 and abs(b)<=1.e6 and 0<=rho<=1
            and (s!=0 or b==0),'fixture domain')
    lo,hi=bounds(rho)
    a=s*s
    if b<=a*lo: center=lo
    elif b>=a*hi: center=hi
    else: center=b/a
    peak=center*(b-.5*a*center)
    slope=abs(b-a*center) if center in (lo,hi) else 0.
    sums=np.zeros(5)
    for sign,span in [(-1.,center-lo),(1.,hi-center)]:
        start=0.
        for drop in (2.,8.,24.,56.,100.,math.inf):
            if start>=span: break
            end=span
            if drop<math.inf and slope*span+.5*a*span**2>drop:
                end=2*drop/(slope+math.hypot(slope,s*math.sqrt(2.*drop)))
            v=start+(end-start)*X
            c=center+sign*v
            inv=1/(1+rho*c)
            d=c*inv
            prior=1/(hi-lo) if method=='B' else inv*inv/.15
            mass=W*(end-start)*prior*np.exp(-slope*v-.5*(s*v)**2)
            sums+=np.array([mass.sum(),mass@c,mass@(c*c),mass@d,mass@(d*d)])
            start=end
    require(sums[0]>0 and np.isfinite(sums).all(),'invalid integral')
    return dict(zip(('logz','c_mean','c_second','d_mean','d_second'),
                    map(float,[peak+math.log(sums[0]),*(sums[1:]/sums[0])])))

def score_with_moments(model,delta,method='B'):
    """Add named conditional fields to a copy of a pinned S3-02 Model's result.
    Keep original evidence, score, point, ranking and gate input untouched.
    """
    proj=model.project(delta)
    original=model.from_projection(proj,method,return_moments=True)
    n=len(model.s)
    require(model.rho.shape==proj.shape==original['logw'].shape==(n,),'roster')
    rows=[conditional(method,*args) for args in zip(model.s,proj,model.rho)]
    values={k:np.array([r[k] for r in rows]) for k in rows[0]}
    require(np.max(abs(values.pop('logz')+model.log_prior-original['logw']))<=2e-9,'evidence mismatch')
    for k in ('d_mean','d_second'):
        if original[k] is not None:
            require(np.max(abs(values[k]-original[k]))<=2e-11,'d moment mismatch')
            values[k]=original[k]
    return dict(original,**values)

def posterior(logw,p,members):
    """Conditional-damage weights include the rod prior exactly once."""
    w=np.asarray(logw,dtype=float)
    require(type(members) is int and members>0 and w.shape==(members,)
            and not np.isnan(w).any() and not np.isposinf(w).any()
            and np.isfinite(w).any() and 0<=p<=1,'full weights or prior')
    shifted=w-np.max(w)
    given=np.exp(shifted-logsumexp(shifted))
    if p==0: return 1.,np.zeros_like(w),given
    if p==1: return 0.,given.copy(),given
    odds=float(logsumexp(w))+math.log(p)-math.log1p(-p)
    h=math.exp(-float(np.logaddexp(0.,odds)))
    pi=given*math.exp(-float(np.logaddexp(0.,-odds)))
    require(abs(h+pi.sum()-1.)<=1e-12,'normalization')
    return h,pi,given

def soft(pred,p,rho,service,members):
    """Component covariance for small fixtures. No best-rod choice or state mutation."""
    h,pi,given=posterior(pred['logw'],p,members)
    M=np.asarray(service,dtype=float)
    r=np.asarray(rho,dtype=float)
    m1,m2=[np.asarray(pred.get(k),dtype=float) for k in ('c_mean','c_second')]
    require(M.ndim==2 and M.shape[0]==members and M.shape[1]>0 and
            r.shape==m1.shape==m2.shape==(members,) and np.isfinite(M).all()
            and ((r>=0)&(r<=1)).all(),'service or c moments')
    lo,hi=bounds(r)
    require(((m1>=lo-1.e-12)&(m1<=hi+1.e-12)&(m2>=m1*m1-1.e-12)&
            (m2<=(hi+lo)*m1-hi*lo+1.e-12)).all(),'infeasible c moments')
    mu=(pi*m1)@M
    # Total covariance evaluated with centered deviations, including the healthy atom.
    offset=m1[:,None]*M-mu
    between=offset.T@(pi[:,None]*offset)+h*np.outer(mu,mu)
    cov=between+M.T@((pi*np.maximum(m2-m1**2,0.))[:,None]*M)
    require(np.isfinite(cov).all(),'covariance')
    return dict(healthy=h,pi=pi,given=given,mu=mu,cov=cov)

def candidate_gain(M,mu,rho):
    """Test one specified rod against zero for the squared prediction loss."""
    m,x=np.asarray(M,dtype=float),np.asarray(mu,dtype=float)
    require(x.shape==m.shape and m.ndim==1 and 0<=rho<=1 and
            np.isfinite(m).all() and np.isfinite(x).all(),'service shape')
    norm2=float(m@m)
    if not norm2: return 0.,0.
    dot=float(m@x)
    c=float(np.clip(dot/norm2,*bounds(rho)))
    benefit=c*(2*dot-c*norm2)
    # If even the sign cannot be separated from roundoff, prefer no change.
    err=64*np.finfo(float).eps*c*(2*float(abs(m)@abs(x))+c*norm2)
    require(math.isfinite(benefit) and math.isfinite(err),'gain arithmetic')
    return (c,benefit) if benefit>err else (0.,0.)

def fixed_projection(state,service,mu,rho):
    """Only the independently permitted hard candidate can be projected.
    Return an equivalent prediction coefficient only, never a new hard decision.
    """
    j=state['write']
    if j is None: return 0.,0.
    require(type(j) is int and state['alarm'] is True and state['hold'] is None and
            state['status']=='ok' and j==state['first'] and state['issued'][:1]==[j] and
            1<=j<=len(rho)==len(service) and .1<=state['d_hat']<=.25,'not eligible')
    return candidate_gain(service[j-1],mu,rho[j-1])

def distinct_gain_for_diagnostic(gains):
    """Hypothetical multi-candidate diagnostic only. Never used to rank or publish."""
    x=np.asarray(gains,dtype=float)
    require(x.ndim==1 and x.size and np.isfinite(x).all() and (x>=0).all(),'gains')
    top=x.max()
    if top<=0: return None
    tied=np.flatnonzero(top-x<=1.e-12*top)
    return int(tied[0]+1) if len(tied)==1 else None
