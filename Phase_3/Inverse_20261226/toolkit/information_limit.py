"""Numerical necessary condition for an ideal Gaussian single-rod decision.
Use the given nominal model and mask only. Unknown frame values are ignored.
For derivation and assumptions see the accompanying Chapter 4."""
from inverse import *
from scipy.special import ndtr,ndtri
from scipy.optimize import brentq
def calc(s,r,w,G=1,bins=128):
    # w contains unconditional weights for all members and all graphs.
    cap=min(.05*G,1.);budget=.15*G;top=ndtri(cap)
    assert G in (1,10) and abs(w.sum()-1)<1.e-10 and np.all(s>=0)
    def D(d):return s[:,None]*d/(1-r[:,None]*d)
    def seek(dist,L,niter):
        # The optimizer only chooses tangency points. Final checks use full 128-bin derivatives.
        lo=np.full(len(r),-10.);hi=np.full(len(r),top)
        base=-.5*dist**2
        for _ in range(niter):
            z=(lo+hi)*.5
            e=w*np.exp(np.maximum(base-dist*z[:,None],-150)).mean(1)
            dir=e>L
            lo=np.where(dir,z,lo);hi=np.where(dir,hi,z)
        return lo
    sample=D(.10+.15*((np.arange(12)+.5)/12+.5/bins))
    def excess(k):return ndtr(seek(sample,np.exp(k),17)).sum()-budget
    L=np.exp(brentq(excess,-29.,18.,xtol=1.e-6)) if excess(-29)>0 else 1.e-13
    d=.10+.15*np.arange(1,bins+1)/bins
    E=D(d)
    z=seek(E,L,22)
    q=ndtr(z).clip(0,cap)
    # F is increasing & concave in q, and increasing in d. Right endpoints and
    # an arbitrary tangent support give an upper bound even for an inexact multiplier.
    value=w*ndtr(E+z[:,None]).mean(1)
    derivative=w*np.exp(-E*(.5*E+z[:,None])).mean(1)
    upper=L*budget+np.sum(value-derivative*q+np.maximum(derivative-L,0)*cap)
    q0=q*min(1.,budget/(q.sum()+1.e-13));z0=ndtri(q0)
    lower=np.dot(w,ndtr(D(d-.15/bins)+z0[:,None]).mean(1))
    # A simple genie knows the rod, ignores the list cap, and may spend the whole
    # type-I budget for every rod. This independent looser bound is a numerical check.
    loose=np.dot(w,ndtr(E+top).mean(1))
    assert lower<=min(upper,loose)+1.e-8 and np.isfinite(upper) and q0.sum()<=budget+1.e-9
    bound=min(1.,min(upper,loose)+1.e-7)
    return dict(relaxed_lower=max(0.,lower-1.e-7),upper=bound,lambda_dual=L,relax_width=bound-lower+1.e-7,loose=loose,n_bins=bins,excludes=int(bound<.8))

def run(model,rows):
    s=Structure(model)
    a,_=s.channels([dict(z,current=0.,healthy=0.) for z in rows])
    q=calc(a.s,a.rho,np.exp(a.log_prior),G=1)
    return dict(**q,members=len(a.s),readings=reading_count(rows),alpha=.05,target=.8,
                conclusion='ruled out under assumptions' if q['excludes'] else 'inconclusive',
                assumption='single rod, uniform d in 0.10 to 0.25, three equally likely roles, independent Gaussian whitened paired channels')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('mask',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();v=run(read(a.model),csv_in(a.mask))
    if a.out:save(a.out,v)
    else:print(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.tolist()))
