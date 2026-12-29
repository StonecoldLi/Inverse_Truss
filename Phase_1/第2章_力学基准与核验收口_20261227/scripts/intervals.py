"""Audit one fixed truth tube over a *continuous* reduction interval, using line-segment geometry.
Both axes use finite c_i(d), not d. Inputs are metres. Counts are design screens only.
"""
from mechanics import *

def band(u,v,ylo,yhi,r,xlo,xhi):
    """Return the closure of {x in [xlo,xhi] : dist(u*x, v*[ylo,yhi]) < r}.
    Nonempty bands have positive length here. Convexity implies one interval per rival.
    """
    vv=v@v
    t=(u@v)/vv if vv>0 else 0.
    pieces=[(xlo,xhi,u,ylo*v)]
    if t>0:
        pieces=[(xlo,min(xhi,ylo/t),u,ylo*v),
                (max(xlo,ylo/t),min(xhi,yhi/t),u-v*t,0*v),
                (max(xlo,yhi/t),xhi,u,yhi*v)]
    spans=[]
    for l,h,p,q in pieces:
        if h<=l:continue
        if p@p==0:
            if norm(q)<r:spans.append((l,h))
            continue
        mid=(p@q)/(p@p)
        rem=q-p*mid
        t2=r*r-rem@rem
        if t2<=0:continue
        wid=np.sqrt(t2/(p@p))
        a,b=max(l,mid-wid),min(h,mid+wid)
        if a<b:spans.append((a,b))
    if not spans:return None
    for x,y in zip(spans,spans[1:]):assert abs(x[1]-y[0])<3e-12
    return spans[0][0],spans[-1][-1]

def sweep(s,sigma):
    q,*_=equivalent(s)
    picks=[('Z','-',s.z)]+[('XY'[h],s.dof(s.z[i]),np.r_[np.delete(s.z,i),q[h]]) for h in range(2) for i in range(len(s.z))]
    xlow=.10/(1-.10*s.rho);xhigh=.25/(1-.25*s.rho)
    lo,hi=xlow[7],xhigh[7]
    c2d=lambda x:x/(1+s.rho[7]*x)
    boundary=CT*sigma
    bands=[];results=[];points=[]; checks=[]
    for layout,drop,sel in picks:
        T=s.template(sel);u=T[:,7];intervals=[]
        other=np.delete(np.arange(s.m),7)
        assert norm(u*lo)>boundary
        for j in other:
            z=band(u,T[:,j],xlow[j],xhigh[j],boundary,lo,hi)
            if z:
                a,b=z;intervals.append((a,b,j+1))
                bands.append(dict(plan=layout,remove=drop,competitor=j+1,d_from=c2d(a),d_to=c2d(b),
                    include_lower=int(a==lo),include_upper=int(b==hi)))
                for p in (a,b):
                    dv,_=fit(s,T,u*p,7)
                    if lo<p<hi:assert abs(dv[j]/sigma-CT)<2.e-9
                    else:assert dv[j]<=boundary+1.e-15
        bounds=sorted(set([lo,hi]+[v for a,b,j in intervals for v in (a,b)]))
        # Test the midpoint of every cell of the analytic partition globally, and the active rivals.
        for a,b in zip(bounds,bounds[1:]):
            x=(a+b)/2
            dv,_=fit(s,T,u*x,7)
            assert {j for y,z,j in intervals if y<x<z}==set(np.flatnonzero(dv<boundary)+1)
        union=[]
        for a,b,j in sorted(intervals):
            if not union or a>union[-1][1]+1e-12:union.append([a,b])
            else:union[-1][1]=max(b,union[-1][1])
        passed=[];last=lo
        for a,b in union:
            if a>last:passed.append((c2d(last),c2d(a)))
            last=b
        if last<hi:passed.append((c2d(last),c2d(hi)))
        assert len(passed)==(0 if layout=='Z' else 1)
        p,q0=passed[0] if passed else (None,None)
        results.append(dict(plan=layout,remove=drop,truth=8,admissible_from=p,admissible_to=q0,
             rival_count_ever_below=len(intervals),rival_ids=' '.join(map(str,sorted(j for a,b,j in intervals))) or '-'))
        # Sample points for a display and independent direct stiffness reassembly.
        for d in [.10,.125,.15,.175,.20,.225,.25]:
            x=d/(1-s.rho[7]*d)
            dv,loss=fit(s,T,u*x,7);j=int(dv.argmin())
            assert (dv[j]>=boundary)==any(a-1e-12<=d<=b+1e-12 for a,b in passed)
            points.append(dict(plan=layout,remove=drop,truth=8,d=d,nearest=j+1,fit_d=loss[j],Dmin=dv[j]/sigma,
             Dh=norm(u*x)/sigma,passed=int(dv[j]>=boundary),hard_ids=' '.join(map(str,np.flatnonzero(dv<boundary)+1)) or '-'))
            if layout!='Z' and d in [.10,.25]:
                U=s.direct(i=7,d=d)[0];V=s.direct(i=j,d=loss[j])[0]
                ref=norm((U-V)[s.free[sel],0]);err=abs(ref-dv[j])
                assert err<1e-14
                checks.append(dict(plan=layout,remove=drop,d=d,rival=j+1,d_fit=loss[j],gap_reassembled_um=ref*1e6,err_m=err))
    return bands,results,points,checks


def example_curve(s,sigma):
    """Curves for the same removed station (403-Z), not a new layout selection procedure."""
    q,*_=equivalent(s)
    z=s.z[s.z!=s.row(403,2)]
    assert len(z)==20
    tables={tag:s.template(sel) for tag,sel in [('Z',s.z),('X',np.r_[z,q[0]]),('Y',np.r_[z,q[1]])]}
    values=[]
    for d in np.linspace(.10,.25,301):
        a=dict(d=d)
        for code,T in tables.items():
            y=T[:,7]*d/(1-s.rho[7]*d)
            gap,c=fit(s,T,y,7);j=gap.argmin()
            a.update({code+'_D':gap[j]/sigma,code+'_nearest':j+1,code+'_fit_d':c[j],code+'_D_healthy':norm(y)/sigma})
        values.append(a)
    return values

