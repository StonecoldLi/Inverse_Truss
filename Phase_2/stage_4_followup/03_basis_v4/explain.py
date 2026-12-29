"""Post-freeze analysis of the ONE Ritz family. Exact moments require 54 extra FE solves and are not a surrogate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from physical import *
from measures import numeric,vrel,GROUPS
def energy(dU,K):
    return np.sqrt(np.maximum(0,np.einsum('ij,ji->i',dU,K@dU.T)))
def study():
    rows=[];checks=[]
    for r in devbook():
        t=r['tag'];x,ids,keys,Y=devget(r);f=x['free'];F=x['F'];G=F[:,f];U=Y[0]
        B,C,k,K=sys0=system(x)
        _,phi=shapes(x);Q=orth(phi)
        V4=build_basis(x,sys0,'V4');parallel=Q.T@V4;assert np.linalg.matrix_rank(parallel)==54
        lu=factor(K);Z=lu.solve(Q)
        # Limit of the constrained quadratic minimization, assuming full moment rank.
        fixed=Z@np.linalg.solve(Q.T@Z,parallel)
        assert relative(Q.T@fixed,parallel)<1e-8
        approx=load(BAS/'responses'/t/'V64_0.npz')
        a=vals(approx)
        exactlim=ritz(x,F,Z,*sys0)
        same=ritz(x,F,fixed,*sys0)
        res=max(relative(q,h) for q,h in zip(same,exactlim))
        assert res<1e-8
        proj=Q@(Q.T@G.T);dist=norm(G.T-proj,axis=0)/norm(G,axis=1)
        # Compare e = ||u - uV||_K/||u||_K to the K^{-1} distance to the load moments.
        bound=energy(U-exactlim[0],K)/energy(U,K)
        current=energy(U-a[0],K)/energy(U,K)
        sep=energy(a[0]-exactlim[0],K)/energy(U,K)
        d=vrel(a[1]/np.sqrt(k),Y[1]/np.sqrt(k))
        assert abs(d-current).max()<1e-9
        R=G.T-K@exactlim[0].T
        dual=np.sqrt(np.maximum(0,(R*lu.solve(R)).sum(0)))/energy(U,K)
        assert np.max(np.abs(dual-bound))<1e-8
        active=K@exactlim[0].T
        move=relative(Q@(Q.T@active),active)
        assert move<1e-8
        limit=numeric(Y,exactlim);a64=numeric(Y,a)
        for j,key in enumerate(keys):
            rows.append(dict(**meta(t),key=key,slot=j,projection_distance=dist[j],energy_limit=bound[j],energy_64=current[j],
                finite_distance=sep[j],E_limit=limit['E'][j],E_64=a64['E'][j],N_limit=limit['N'][j],N_64=a64['N'][j]))
        checks.append(dict(tag=t,rank=np.linalg.matrix_rank(parallel),condition=np.linalg.cond(parallel),
            residual_alignment=move,energy_check=abs(d-current).max(),dual_check=np.max(abs(dual-bound)),equivalence=res))
    table(BAS/'moments.csv',rows);table(BAS/'moments_checks.csv',checks)
    stats=[]
    for name,ii in GROUPS.items():
        g=[r for r in rows if r['slot'] in ii]
        stats.append(dict(group=name,n=len(g),**{k:np.mean([r[k] for r in g]) for k in list(g[0])[6:]}))
    table(BAS/'moments_groups.csv',stats)
    print('rank',set(q['rank'] for q in checks),'kappa',max(q['condition'] for q in checks))
    for q in stats:
        if q['group'] in ['template','coeff','snow','wind','patch','point']:print(q['group'],*[round(float(z),6) for z in list(q.values())[2:]])
if __name__=='__main__':study()
