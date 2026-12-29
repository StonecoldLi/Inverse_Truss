"""Known finite changes: direct equilibrium, reanalysis, tangent and interaction controls."""
from bridge import *
def ratios(y,r):
    return np.divide(y,r,out=np.full_like(y,np.nan),where=r>0)
def compare(Y0,T,P,S,record=None):
    """All absolute errors retained, relative errors undefined for zero references."""
    rows=[]
    for j,(a,b,c) in enumerate(zip(T,P,Y0)):
        er=norm(b-a,axis=1);ref=norm(a,axis=1);mag=norm(b,axis=1)
        good=ref>np.maximum(norm(c,axis=1)*1.e-9,LIMIT[j])
        rel=ratios(er,ref)
        cos=ratios((a*b).sum(1),ref*mag)
        q='uNR'[j]
        rows.append({q+'0':norm(c,axis=1),q+'_norm':ref,q+'_active':good.astype(int),
             q+'_abs':er,q+'_max_abs':abs(b-a).max(1),q+'_rel':rel,q+'_cos':cos})
    du=T[0][:,S];a=P[0][:,S]
    k=abs(du).argmax(1);j=np.arange(len(du))
    loc=du[j,k];v=a[j,k]
    rows.append(dict(sta_ref_um=loc*1e6,sta_hat_um=v*1e6,sta_maxerr_um=abs(du-a).max(1)*1e6,sta_norm_um=norm(du,axis=1)*1e6,sta_index=k))
    return {k:v for r in rows for k,v in r.items()}
def unbatch(rows,w,keys,info,arm):
    for i,name in enumerate(keys):
        rows.append(dict(**info,key=name,method=arm,**{q:v[i] for q,v in w.items()}))
def analytic(x,ic,tot,sysd,I,DF):
    kd,Kd,lu=sysd
    a=ic.B[I].toarray()
    grads=[]
    for t,i in enumerate(I):
        rhs=a[t,:,None]*(ic.k[i]*(a[t]@tot[0].T))[None]+DF[t][:,ic.f].T
        du=lu.solve(np.asfortranarray(rhs))
        dn=kd[:,None]*(ic.B@du);dn[i]-=ic.k[i]*(a[t]@tot[0].T)
        dr=ic.Bc.T@dn-DF[t][:,ic.c].T
        grads.append([du.T,dn.T,dr.T])
    return [np.stack(a) for a in zip(*grads)]
def tangent_check(x,ic,I,d,gamma,total,sy,keys,info,rs):
    a=ic.jacobian(I,d,gamma)
    T=np.stack([np.outer(gamma,source(x,[i],np.ones(1))) for i in I])
    b=analytic(x,ic,total,sy,I,T)
    for j,i in enumerate(I):
        for h in [.0001,.00001]:
            sides=[]
            for sign in (-1.,1.):
                dc=d.copy();dc[j]+=sign*h
                df=np.outer(gamma,source(x,I,dc))
                # Full reassembly and solve at both offsets, then difference of increments.
                z=refactor_change(x,ic.F,ic.B,ic.Bc,ic.k,ic.Y,I,dc,df)[0]
                sides.append(z)
            cen=[(v-u)/(2*h) for u,v in zip(*sides)]
            for ell,name in enumerate(keys):
                r=dict(**info,member=int(i+1),key=name,h=h)
                for q,s,u,v in zip('uNR',a,b,cen):
                    ref=norm(u[j,ell]);r[q+'_ref']=ref
                    r[q+'_inf_abs']=norm(s[j,ell]-u[j,ell]);r[q+'_fd_abs']=norm(v[ell]-u[j,ell])
                rs.append(r)
def run(out,smoke=False):
    assert_fresh(out)
    start=clock();rev=[];diff=[];rows=[];bounds=[]
    for g in (['G25','G49','G54','G100'] if smoke else BR):
        x=bridge(g,True)
        F,keys,gamma=loading(x,g)
        ic=Influence(x,F,idxset(x,g),weight=WEIGHT if gamma.any() else None)
        est,mu,minp=lower_bound(ic.K)
        cb=ErrorBound(x,F,ic.B,ic.Bc,ic.k,mu,ic.Y)
        S=stations(x,g)
        rev.append(dict(**context(g),est=est,mu=mu,minp=minp,maxr0=max(cb.r0),nc=cb.nc,min_rho=min(ic.S.diagonal()),max_rho=max(ic.S.diagonal())))
        for shp,slot,I,w in patterns(x,g):
            for lev in LEVELS:
                info=metadata(x,g,shp,slot,I,w,lev);d=w*lev
                df=np.outer(gamma,source(x,I,d))
                a,total,sy=refactor_change(x,F,ic.B,ic.Bc,ic.k,ic.Y,I,d,df)
                p=ic.delta(I,d,gamma);tot=minus(total,ic.Y)
                for arm,pred in [('influence',p),('subtract',tot),('tangent',ic.delta(I,d,gamma,'tangent'))]+(
                         [('separate',ic.delta(I,d,gamma,'separate'))] if len(I)>1 else []):
                    m=compare(ic.Y,a,pred,S)
                    unbatch(rows,m,keys,info,arm)
                for arm,pred in [('influence',p),('tangent',ic.delta(I,d,gamma,'tangent'))]:
                    e=cb.estimate(pred,I,d,df);w1=dict(r0=cb.r0,rD=e[3])
                    for q,h,v,ref,small in zip('uNR',e,pred,a,LIMIT):
                        m0=norm(v,axis=1)
                        w1[q+'_b']=h;w1[q+'_true']=norm(v-ref,axis=1)
                        w1[q+'_relcap']=ratios(h,m0-h)
                        w1[q+'_ok']=(w1[q+'_true']<=h+small*1e-3).astype(int)
                    unbatch(bounds,w1,keys,info,arm)
                if shp=='four' and lev==.1:tangent_check(x,ic,I,d,gamma,total,sy,keys,info,diff)
        print(g,round(clock()-start,2),len(rows),flush=True)
    for name,z in [('states',rows),('residual',bounds),('eigen',rev),('jacobian',diff)]:table(out/(name+'.csv'),z)
    for q in 'uNR':
        for a in ['influence','subtract']:
            rs=[r for r in rows if r['method']==a]
            z=[r for r in rs if r[q+'_active']]
            print(q,a,len(rs),len(z),max(col(z,q+'_rel')),max(col(rs,q+'_abs')))
        print(q,'bounds anomalies',sum(1-col(bounds,q+'_ok')))
    provenance(out/'environment.json',[__file__,ENGINE/'reanalysis.py',ROOT/'experiments/bridge.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--smoke',action='store_true')
    a=cli.parse_args();run(a.out,a.smoke)

