"""Observation contract, bounded axial likelihood and full-library ranking. No labels or third load."""
from driver import pin_a,split,sha,read,duration
import time, numpy as np
from scipy.special import logsumexp,expit
clock=time.perf_counter
fields={'delta_mm','valid','sigma_mm'}
roles=['upper_chord','lower_chord','web']
geom='xyz_m connectivity member_ids member_role fixed free area_m2 E_Pa length_m force pick base T rho sigma'.split()
def strict(y,x):
    if set(y)!=fields:raise ValueError('observation fields')
    a,v,s=[y[k] for k in ('delta_mm','valid','sigma_mm')]
    if a.ndim!=3 or a.shape[1:]!=(len(x['pick']),2) or not len(a) or a.dtype!=np.float64 or not np.isfinite(a).all():raise ValueError('shape or nonfinite')
    if v.shape!=a.shape or v.dtype!=np.bool_ or not v.all():raise ValueError('unsupported missingness in frozen package')
    if s.shape!=(len(a),2) or s.dtype!=np.float64 or not np.all((s==.01).all(1)|(s==x['sigma']).all(1)):raise ValueError('sigma')
    return y
def graph(g):
    with np.load(pin_a('registry/'+g+'.npz'),allow_pickle=False) as v:x={k:v[k] for k in geom}
    m=len(x['member_ids']);f=x['free'];p=x['pick']
    assert m==len(set(x['member_ids']))==int(split[g]['members'])==len(x['rho']) and set(x['member_role'])==set(roles)
    assert x['T'].shape==(m,len(p),2) and len(set(p))==len(p)==int(np.ceil(sum(f%3==2)*.1))
    assert np.max(x['rho'])<=1+1e-7 and np.min(x['rho'])>0 and np.all(np.isin(3*p+2,f))
    return x
def load_y(g,x,group='replay'):
    assert group=='replay' or (int(g)<25 and group in ('fit_delta','clean_delta'))
    with np.load(pin_a(group+'/'+g+'.npz'),allow_pickle=False) as z:return strict(dict(z),x)
def obs(v,j):
    sc=np.sqrt(2.)*v['sigma_mm'][j]
    return (v['delta_mm'][j]/sc).ravel(),sc
def signal(x,sc):
    t=(x['T']/sc).reshape(len(x['T']),-1)
    return t,np.einsum('ij,ij->i',t,t)
def project(a,b,rho):
    cap=1/(1.25-rho)
    unc=np.divide(b,a,out=np.zeros_like(b),where=a*cap**2>1e-14)
    c=np.clip(unc,0.,cap)
    return c,np.clip(c/(1.+rho*c),0.,.8),c*(2*b-c*a),unc/cap
def groups(merit,k,tol=None):
    """Descending score, no ID tie break across budget."""
    if not len(merit):return np.empty(0,int),0
    if tol is None:tol=1e-7+1e-10*np.max(abs(merit))
    order=np.argsort(-merit,kind='stable')
    seq=-merit[order];j=0;first=0
    while j<min(k,len(order)):
        r=np.searchsorted(seq,seq[j]+tol,side='right')
        if not j:first=int(r)
        if r>k:break
        j=r
    return order[:j],first
def ranked(t,y,rho,limit=None):
    ids=np.arange(len(rho)) if limit is None else np.asarray(limit,int)
    if not len(ids):return ids,0,np.array([]),0.,False,0,0.
    z=np.linalg.norm(y);tol=1e-7+1e-10*z
    tt=t[ids];a=np.einsum('ij,ij->i',tt,tt);b=tt@y
    c,d,g,u=project(a,b,rho[ids])
    r=np.linalg.norm(y-c[:,None]*tt,axis=1)
    picked,n=groups(-r,3,tol)
    return ids[picked],n,d[picked],float(max(z*z-r.min()**2,0)),bool(z-r.min()>tol),int(sum(u>1)),float(max(0,u.max()))
def simple10(t,y,rho):
    s=t*(.1/(1-.1*rho))[:,None]
    return groups(-np.linalg.norm(s-y,axis=1),10,1e-7+1e-10*np.linalg.norm(y))[0]
def sexp(v):return '|'.join(map(str,v))
def row(x,name,top,n,d,score,valid,ms,screen=None,prob='',clipped='',over='',**kw):
    ids=x['member_ids']
    assert 0<=len(top)<=3 and len(top)==len(set(top)) and np.isfinite(score) and all(0<=q<=.8 for q in d)
    if n==1:assert len(top) and len(d)
    if screen is not None:assert set(top)<=set(screen)
    return dict(method=name,group_n=int(n),top=sexp(ids[top]),amplitudes=sexp(d),
        first=ids[top[0]] if n==1 else '',rate=float(d[0]) if n==1 else '',score=float(score),
        tol_ok=int(valid),ms=ms,screen='' if screen is None else sexp(ids[screen]),
        candidates=len(ids) if screen is None else len(screen),prob=prob,clipped=clipped,over=over,**kw)
def refit(x,name,t,y,idx,prep=0.):
    tic=clock()
    top,n,d,s,v,cl,over=ranked(t,y,x['rho'],idx)
    return row(x,name,top,n,d,s,v,prep+duration(tic),idx,clipped=cl,over=over)
rules={}
for order in (12,16,20,24,32,40,48,64,80,96,128):
    a,w=np.polynomial.legendre.leggauss(order)
    rules[order]=((a+1)/2,w/2)
def density(d,mix):
    if mix=='U':return np.ones_like(d)
    assert mix=='M'
    q=d/.8
    return .1+.9*42.*q*(1.-q)**5
def evidence(a,b,rho,n=24):
    """Return log evidence over the physical amplitude with U and mixture prior M.
    Integrate in the exact coefficient c, split at its constrained mode, and include the Jacobian.
    Width chosen at loss of 48 natural log units; also supports repeated offline simulations."""
    u,w=rules[n]
    upper=1/(1.25-rho)
    mode=np.clip(np.divide(b,a,out=np.zeros_like(b),where=a>0),0.,upper)
    slope=b-a*mode
    span=96/np.maximum(np.hypot(slope,np.sqrt(96*a))+abs(slope),1.e-100)
    parts=(-np.minimum(mode,span),np.minimum(upper-mode,span))
    peak=mode*(b-.5*a*mode)
    uni=np.zeros_like(peak);mix=np.zeros_like(peak)
    for step in parts:
        x=step[:,None]*u; cc=mode[:,None]+x
        den=1.+rho[:,None]*cc
        z=np.exp(x*(slope[:,None]-.5*a[:,None]*x))/(den*den)
        uni+=abs(step)*(z@w)
        mix+=abs(step)*((z*density(cc/den,'M'))@w)
    assert np.all((uni>0)&(mix>0))
    return peak+np.log(uni/.8),peak+np.log(mix/.8)
def prior(x):
    cats=x['member_role']
    z=np.empty(len(cats))
    for r in roles:z[cats==r]=1./(3.*sum(cats==r))
    assert abs(z.sum()-1)<1.e-12
    return np.log(z*len(cats))
def actions(x,name,logR,estimates,prep,allscore=False,physical_prob=None):
    tic=clock();m=len(logR);pick,n=groups(logR,3);k10,_=groups(logR,10)
    total=logsumexp(logR)-np.log(m)
    # Benefit of the issued list per unit of false-alarm cost under the model.
    s=total if allscore else logsumexp(logR[pick])-np.log(m) if len(pick) else -1.e100
    p=expit(total) if physical_prob is None else physical_prob
    c,d,g,u=estimates
    out=row(x,name,pick,n,d[pick],s,len(pick)>0 and np.max(g)>1.e-14,prep+duration(tic),prob=p,
            clipped=int(sum(u>1)),over=max(0.,float(max(u))),rank10=sexp(x['member_ids'][k10]))
    return out,k10
def controls(v,x):
    """Point cycle within each known load. No cross-case statistics."""
    return np.roll(v.reshape(-1,2),1,axis=0).ravel()
def feature(a,b,rho,lu,lm):
    c,d,g,u=project(a,b,rho)
    t=np.sqrt(a);z=np.divide(b,t,out=np.zeros_like(b),where=t>1.e-12)
    return np.column_stack((np.tanh(z/3.), np.log1p(t)/4.,d/.8,rho,
        np.tanh(g/10),np.tanh((lm-lu)/3),np.tanh(lm/4),np.ones_like(d)))
def attach(rows,g,j,seed=0,fold=-1):
    for r in rows:r.update(g=g,row=j,seed=seed,eval_fold=fold)
    return rows
