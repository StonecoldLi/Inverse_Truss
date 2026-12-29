"""Continuous uniform d, event common to all d of one bar. No draws or labels."""
from config import *
from plans import families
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
def norm(M,c):
    # Loads and rows are stacked in separate blocks.
    return np.linalg.norm(M.N[:,c.ld]*c.scale,axis=1)*np.linalg.norm(H(M,c,M.V)/c.sig[:,None],axis=0)/np.sqrt(2)
def choices(f):
    p=dict(cyl=85,sphere=40,flat=15,truss=25)[f]
    sets=dict(vertical=dict(pct=p,axes='Z',sd=1.25/(np.sqrt(3.) if f=='cyl' else 1)),xyz35={},xyz100=dict(pct=100))
    for level in [10,50,100]:sets['xyz100_sd'+str(level)]=dict(pct=100,sd=level)
    if f=='cyl':
        sets['P_opt']=dict(arm='P_opt')
        for eta in [.1,.3]:sets['corr'+str(round(eta*100))]=dict(axes='Z',pct=85,sd=1.25*np.sqrt((1+2*eta)/3))
    return sets
def main():
    rows=[];fam=[];tim=time.time()
    dump(OUT/'audit/information_start.json',dict(code=sha(__file__),plan=sha(DIR/'plans/15.md'),sources={g:sha(OUT/f'models/g{g}.npz') for gs in families.values() for g in gs}))
    for f,gs in families.items():
        allspec=choices(f);data={k:[] for k in allspec}
        for g in gs:
            M=model(g)
            for name,k in allspec.items():
                c=config(M,k);s=norm(M,c)
                if g==gs[0]:assert np.allclose(s,np.linalg.norm(template(M,c),axis=1),rtol=1e-11,atol=1e-12)
                data[name].append((s,M.rho,M.w))
                cost=c.cost*(3 if f=='cyl' and (name=='vertical' or name.startswith('corr')) else 1)
                rows.append(dict(family=f,g=g,design=name,cost=cost,**calc(s,M.rho,M.w)))
            print(g,'t',round(time.time()-tim,2),flush=True);del M
        for name,q in data.items():
            s,r,w=map(np.concatenate,zip(*q))
            sel=[z for z in rows if z['design']==name and z['family']==f]
            u=calc(s,r,w/len(q),G=len(q))
            fam.append(dict(family=f,design=name,**u,graphs_excluded=sum(v['excludes'] for v in sel),min_upper=min(v['upper'] for v in sel),max_upper=max(v['upper'] for v in sel)))
            print(name,'family upper',u['upper'],'excluded',fam[-1]['graphs_excluded'],flush=True)
        tab(OUT/'tables/ceilings.csv',rows);tab(OUT/'tables/ceilings_mixed.csv',fam)
    print('finished',len(rows),len(fam))
if __name__=='__main__':main()
