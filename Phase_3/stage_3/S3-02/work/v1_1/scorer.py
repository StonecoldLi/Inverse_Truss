"""S3-02 1.1. Paired single-rod inference, no file access, randomness or labels.
Requires sibling integrals.py. Member IDs are one-based. Units must match sd.
All returned likelihoods use natural logs relative to the healthy model.
"""
import math
from fractions import Fraction
import numpy as np
from scipy.special import logsumexp
if __package__:
    from .integrals import evidence, bounded_mode
else:
    from integrals import evidence, bounded_mode

TOL = 1e-12

def _check(test, msg):
    if not test:
        raise ValueError(msg)

def rank(logw):
    """Full log weights -> raw score, pre-alarm list, unique leader, ordered tie groups."""
    x = np.asarray(logw, dtype=np.float64)
    _check(x.ndim == 1 and x.size and not np.isnan(x).any() and not np.isposinf(x).any(),
           'empty input, NaN or +inf')
    idx = np.argsort(-x,kind='stable')
    z = x[idx]
    _check(np.isfinite(z[0]), 'all zero mass')
    # Never drop members before evaluating the alarm statistic.
    score = float(logsumexp(z[:3]))
    same = z[:-1] == z[1:]
    gap = np.full(len(z)-1, np.inf)
    with np.errstate(over='ignore'):
        np.subtract(z[:-1],z[1:],out=gap,where=~same)
    end = np.flatnonzero(~same & (gap>TOL))+1
    sizes = np.diff(np.r_[0,end,len(z)])
    used = int(sizes[np.cumsum(sizes)<=3].sum())
    pre = (idx[:used]+1).tolist()
    first = pre[0] if sizes[0]==1 else None
    groups = [(idx[a:a+n]+1).tolist() for a,n in zip(np.r_[0,end],sizes)]
    return score,pre,first,groups

class Model:
    """T[i] maps unit c into nominal difference observations, e.g. (channel, load).
    With sd=None, supply both T and later observations already whitened together.
    Otherwise sd is the positive standard deviation of ONE independent frame.
    """
    def __init__(self,T,rho,role,sd=None):
        t = np.asarray(T,dtype=np.float64)
        r = np.asarray(rho,dtype=np.float64)
        roles = np.asarray(role)
        _check(t.ndim>=2 and len(t)>0 and r.shape==roles.shape==(len(t),),'model dimensions')
        _check(np.isfinite(t).all() and np.isfinite(r).all() and (r>=0).all() and
               (r<=1+1e-9).all(),'invalid nominal template/rho')
        self.shape = t.shape[1:]
        self.sigma = 1. if sd is None else float(sd)*math.sqrt(2.)
        _check(0<self.sigma<math.inf,'frame sd')
        self.T = np.ascontiguousarray(t.reshape(len(t),-1)/self.sigma)
        with np.errstate(under='ignore'):
            self.s = np.linalg.norm(self.T,axis=1)
            tiny = self.s < np.sqrt(np.finfo(float).tiny)
            if tiny.any():
                # Rowwise hypot preserves tiny nonzero templates and exact zero.
                self.s[tiny] = np.hypot.reduce(self.T[tiny],axis=1)
        self.rho = r.copy()
        labels,idx,count = np.unique(roles,return_inverse=True,return_counts=True)
        _check(len(labels)==3,'require three nonempty role classes')
        self.log_prior = -np.log(3.*count[idx.ravel()])
        self.lo = .10/(1.-.10*r)
        self.hi = .25/(1.-.25*r)

    def project(self,delta):
        delta = np.asarray(delta,dtype=np.float64)
        _check(delta.shape==self.shape and np.isfinite(delta).all(),'invalid case')
        return self.T @ (delta.ravel()/self.sigma)

    def score(self,delta,method='B',order=24,*,return_moments=True):
        """One whitelisted current-minus-healthy case. No threshold or label required."""
        return self.from_projection(self.project(delta),method,order,return_moments=return_moments)

    def from_projection(self,b,method='B',order=24,*,return_moments=True):
        _check(method in ('A','B','C'),'method')
        b = np.asarray(b,dtype=np.float64)
        loge,m1,m2 = evidence(method,self.s,b,self.rho,order=order,return_moments=return_moments)
        logw = self.log_prior+loge
        score,pre,leader,groups = rank(logw)
        point = None
        if leader is not None:
            k = leader-1
            if self.s[k]>0:
                if self.s[k] < np.sqrt(np.finfo(float).tiny):
                    i = slice(k,k+1)
                    with np.errstate(under='ignore'):
                        c = bounded_mode(self.s[i],b[i],self.lo[i],self.hi[i],self.s[i]**2)[0]
                else:
                    c = np.clip(b[k]/self.s[k]**2,self.lo[k],self.hi[k])
                point = float(np.clip(c/(1.+self.rho[k]*c),.10,.25))
        return dict(method=method,score=score,pre=pre,leader=leader,point=point,
                    groups=groups,logw=logw,log_norm=float(logsumexp(logw)),
                    d_mean=m1,d_second=m2)

def calibrate(healthy_scores,alpha=.04):
    """Calibration role only. No rounding, no dropping failures."""
    z = np.asarray(healthy_scores,dtype=np.float64)
    a = Fraction(str(alpha))
    _check(z.ndim==1 and z.size and 0<a<1 and np.isfinite(z).all(),'calibration incomplete')
    k = math.ceil((1-a)*len(z))
    tau = float(np.partition(z,k-1)[k-1])
    return dict(tau=tau,rank=k,n=len(z),equal=int(np.sum(z==tau)),above=int(np.sum(z>tau)))

def release(pred,tau,update_tau=None,*,status='ok',stage=None,confirmed=None,allow_write=True):
    """Apply frozen thresholds. stage/confirmed supplied by evaluator's receipt, not by model.
    For a failure, prior confirmed alarm wins; pre/during/missing stage cannot certify a negative.
    """
    up = tau if update_tau is None else update_tau
    _check(math.isfinite(tau) and math.isfinite(up) and up>=tau,'threshold')
    _check(status in ('ok','loc_R','mech_R','no_update','failed','over_budget'),'status')
    _check(confirmed is None or type(confirmed) is bool,'alarm receipt')
    bad = status in ('failed','over_budget')
    if bad:
        _check(stage in (None,'pre','during','post'),'stage')
        alarm = True if confirmed is True else (confirmed if stage=='post' else None)
    else:
        _check(pred is not None and math.isfinite(pred['score']),'missing prediction')
        alarm = bool(pred['score']>tau)
        _check(confirmed is None or confirmed==alarm,'conflicting alarm')
    pre = None if pred is None else pred['pre']
    issued = list(pre) if alarm and not bad and status!='loc_R' else []
    first = pred['leader'] if issued else None
    if first is not None:
        _check(len(issued)<=3 and first==issued[0] and pred['groups'][0]==[first],'leader')
    point = pred['point'] if first is not None else None
    write = None
    if allow_write and status=='ok' and first is not None and pred['score']>up and point is not None:
        _check(.10<=point<=.25 and math.isfinite(point),'amplitude')
        write = first
    return dict(status=status,alarm=alarm,pre=pre,issued=issued,first=first,write=write,
                d_hat=point if write is not None else 0.)
