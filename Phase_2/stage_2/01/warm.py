"""Optional 01.5 CPU C06 probe, with the same assembled Kff and diagonal preconditioner."""
from predict import *
from Phase_2.src.p2_mechanics import sparse_fe as fe, sensitivity as sens
from scipy.sparse.linalg import splu
import time

def verify(m,g):
    f,c=m['free'],m['fixed']
    B=m['B']
    K=m['K'][f][:,f].tocsc()
    load=g['F'][32].ravel()
    state=fe.solve(m,{'C06':load})['C06']
    j=g['members'][0]
    member=g['ids'][0]
    for q in Q:
        need(relative(state[q] if q=='N' else state[q][f if q=='u' else c],g[q][32],q)['rel']<1e-12,'C06')
    tangent,_=sens._tangent(m,state,member,'M')
    kp=tangent['k_prime']
    dn=tangent['N']
    dy=[tangent['u'],dn,(B.T@dn)[c]]
    rng=np.random.default_rng(CFG["seed"])
    z=[rng.normal(size=y.shape)/np.linalg.norm(g[q][32]) for y,q in zip(dy,Q)]
    lhs=sum(v@w for v,w in zip(dy,z))
    zn=z[1]+B[:,c]@z[2]
    rhs=z[0]+B[:,f].T@(m['axial_stiffness']*zn)
    adj=splu(K).solve(rhs,trans='T')
    direct=kp*(B@state['u'])
    right=zn@direct-adj@(B[:,f].T@direct)
    adj_error=abs(lhs-right)/max(abs(lhs),abs(right),1.e-14)
    need(adj_error<=1.e-8,'adjoint')
    col=B[j,:][:,f]
    dk=(col.T@col)*kp[j]
    values={}
    for d in [0.,.0005,.001,.002]:
        u=np.zeros_like(load)
        u[f]=splu((K+d*dk).tocsc()).solve(load[f])
        n=(m['axial_stiffness']+d*kp)*(B@u)
        values[d]=[u[f],n,(B.T@n-load)[c]]
    errors=[]
    for h in [.001,.0005]:
        v=[(4*(a-b)-(s-b))/(2*h) for a,b,s in zip(values[h],values[0.],values[2*h])]
        errors.append(max(rel(a,b,max(CFG["signal"][k],.001*np.linalg.norm(g[Q[k]][32]))/.1)
                          for k,(a,b) in enumerate(zip(v,dy))))
    need(errors[1]<=min(1.e-5,max(.8*errors[0],1.e-7)),'FE_stencil')
    return K.tocsr(),load[f],dict(member=member,adj_lhs=lhs,adj_rhs=right,adj_rel=adj_error,
                        fd_coarse=errors[0],fd_fine=errors[1])

def solve(K,f,inv,u):
    norm=np.linalg.norm(f)
    need(norm>0,'nonzero_force')
    r=f-K@u
    start=np.linalg.norm(r)/norm
    p=inv*r
    rz=r@p
    curve=[]
    for it in range(1,5001):
        v=K@p
        cur=p@v
        need(cur>0 and np.isfinite(cur),'pcg_curvature')
        a=rz/cur
        u+=a*p
        r-=a*v
        residual=np.linalg.norm(K@u-f)/norm
        if it in (2,5,10,20):
            curve.append((it,residual))
        if residual<=1e-6: break
        z=inv*r
        next_rz=z@r
        p=z+(next_rz/rz)*p
        rz=next_rz
    return dict(it=it,start_residual=start,residual=residual,converged=residual<=1.e-6,
                **{'res_'+str(n):v for n,v in curve})

@torch.no_grad()
def main():
    deterministic(CFG['seed'])
    sel=read('selection.json')
    name=sel['healthy']
    net,_=restore(name,sel['locked'][name],'cpu')
    rows=[]
    timings=[]
    for role,tag in [('T','s00_H'),('T','s06_H'),('R','s08_H')]:
        g=load(role,seats=[tag])[tag]
        model=Pilot(role)._model(g['seat'])
        m=fe.build(model['geometry'],model['seat'])
        K,f,check=verify(m,g)
        inv=1/K.diagonal()
        need(inv.min()>0,'preconditioner')
        us={}
        for repeat in range(-2,10):
            for method in (['zero','net'] if repeat%2 else ['net','zero']):
                st=time.perf_counter()
                if method=='zero':
                    u=np.zeros_like(f)
                else:
                    x=features(g,'cpu')
                    F=torch.tensor(g['F'][32],dtype=torch.float32)
                    u=net(single(x,F,torch.zeros_like(x['rigid'])))[0].numpy().astype(float)
                init=time.perf_counter()
                result=solve(K,f,inv,u)
                end=time.perf_counter()
                us[method]=(u,result)
                if repeat>=0:
                    timings.append(dict(tag=tag,start=method,repeat=repeat,init_ms=(init-st)*1000,
                                        pcg_ms=(end-init)*1000,total_ms=(end-st)*1000))
        for method,(u,result) in us.items():
            ufull=np.zeros(3*g['nodes'])
            ufull[m['free']]=u
            n=m['axial_stiffness']*(m['B']@ufull)
            R=(m['B'].T@n-g['F'][32].ravel())[m['fixed']]
            sub=[r for r in timings if r['tag']==tag and r['start']==method]
            rows.append(dict(tag=tag,bars=g['bars'],arm=name,start=method,**check,**result,
                  **{q:relative(v,g[q][32],q)['rel'] for q,v in zip(Q,(u,n,R))},
                  **{k:np.median([r[k] for r in sub]) for k in ('init_ms','pcg_ms','total_ms')}))
            print(tag,method,result['it'],rows[-1]['total_ms'],flush=True)
    table('warm_start.csv',rows)
    table('warm_timings.csv',timings)

if __name__=='__main__': main()
