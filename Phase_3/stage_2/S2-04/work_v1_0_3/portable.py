"""Portable checks for replay of fixed records. No tolerance for file hashes or decisions."""
import math
def require_pools(info):
    if not info or not any(q.get('user_api')=='blas' for q in info):
        raise ValueError('BLAS not observed')
    if any(q.get('num_threads')!=1 for q in info):
        raise ValueError('not single threaded')
def reconcile(mid,half,rho,lo_saved,hi_saved):
    """Confirm the legacy numbers, then preserve them except at an exact physical endpoint."""
    eps=1e-12
    if not all(map(math.isfinite,(mid,half,rho))) or half<=0 or 1-.8*rho<=0:
        raise ValueError('ill-conditioned input')
    cap=.8/(1-.8*rho)
    l,h=mid-half,mid+half
    if min(abs(l),abs(h),abs(h-cap),abs(l-cap))<=eps:
        raise ValueError('boundary classification unresolved')
    if l>cap or h<0:
        if lo_saved!='' or hi_saved!='':raise ValueError('empty status mismatch')
        return '','',None,0.,0
    lo,hi=float(lo_saved),float(hi_saved)
    c0=max(0.,l);c1=min(h,cap)
    x,y=c0/(1+rho*c0),c1/(1+rho*c1)
    gap=max(abs(x-lo),abs(y-hi))
    if not all(map(math.isfinite,(lo,hi))) or gap>eps or not 0<=lo<=hi:
        raise ValueError('not the original physical interval')
    if h>cap:
        if hi not in (.8,math.nextafter(.8,0.),math.nextafter(.8,1.)):
            raise ValueError('saturated endpoint differs by more than one ULP')
        upper=.8
    else:
        if hi>.8:raise ValueError('unsaturated endpoint exceeds domain')
        upper=hi
    return lo,upper,int(h>cap),gap,int(x!=lo or y!=hi)
