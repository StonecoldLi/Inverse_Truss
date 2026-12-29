"""Quadratic fit on the 130 authorized training examples. No evaluation truth access."""
from common import *
from graph_filter import GraphFilter
from enrich import lowband
from train import features
from spectrum import cheb_weights,Fr,monomial,bern
from scipy.optimize import minimize
from fractions import Fraction
N=24
CUT=.04
LIM=.005
def family():
    m=np.arange(1,N+1)
    v=1./np.cosh(m*np.arccosh((2.+CUT)/(2.-CUT)))
    W=np.zeros((N,N))
    for n in m:W[n-1,:n]=cheb_weights(n,CUT)
    return W,v
def estimate(G):
    W,v=family()
    T=np.column_stack([W,-np.ones(N)])
    H=T@G@T.T
    # pre-scale all quadratic coordinates to make residual bounds equal
    e=v[-1]/v;cap=(LIM-1.e-7)/v[-1]
    H=.5*(H+H.T)*(e[:,None]*e)/H[-1,-1]
    def f(z):return z@(H@z)
    x0=np.zeros(N);x0[-1]=1.
    cons=({'type':'eq','fun':lambda z:e@z-1.,'jac':lambda z:e},
          {'type':'ineq','fun':lambda z:cap-z.sum(),'jac':lambda z:-np.ones(N)})
    z=minimize(f,x0,jac=lambda z:2*H@z,bounds=[(0.,None)]*N,constraints=cons,
               method='SLSQP',options=dict(maxiter=2000,ftol=1.e-14))
    assert z.success,z.message
    a=e*z.x;a=np.maximum(a,0.);a/=sum(a)
    # Deterministic first-order optimality gap. Feasible vertices have one or two active indices.
    pts=[]
    for i in np.flatnonzero(v<=cap*v[-1]):
        y=np.eye(N)[i]
        pts.append(y)
        for j in np.flatnonzero(v>cap*v[-1]):
            mix=(cap*v[-1]-v[i])/(v[j]-v[i])
            pts.append(y*(1-mix)+np.eye(N)[j]*mix)
    zz=a/e
    gap=float(((zz-np.array(pts)/e)@(2*H@zz)).max())
    assert gap<5e-6 and a@v<=LIM
    fixed=W[-1];w=a@W
    h=G[:-1,:-1];y=G[:-1,-1];ridge=1.e-12*np.trace(h)/N
    ols=np.linalg.solve(h+ridge*np.eye(N),y)
    def loss(u):
        r=np.r_[u,-1.]
        return r@G@r
    result=dict(n=N,cut=CUT,budget=LIM,weights=w,mix=a,bounds=v,triangle=a@v,standard=fixed,unconstrained=ols,
           loss=loss(w),standard_loss=loss(fixed),ols_loss=loss(ols),iterations=z.nit,optimality_gap_scaled=gap)
    return result
def proof(weights,parts=128):
    p=monomial(weights)
    q=[(1 if j==0 else 0)-v+(p[j-1] if j else 0) for j,v in enumerate(p)]
    res=[]
    for i in range(parts):
        l=Fr(-1)+Fr(49*i,25*parts);r=Fr(-1)+Fr(49*(i+1),25*parts)
        # theta in [-1,24/25], lambda=1-theta in [0.04,2]
        co=bern(q,l,r)
        res.append(dict(part=i,left=float(l),right=float(r),low=float(min(co)),high=float(max(co)),
                 checked=int(max(map(abs,co))<=Fr(1,200))))
    assert r==Fr(24,25)
    return res
def run(out):
    assert_fresh(out)
    start=clock();logs=[];G=[];p=INPUT/'train'
    for i,r in enumerate(read(p/'index.csv')):
        t=r['tag'];x=load(p/(t+'.npz'),r['input_sha256'])
        assert t.startswith('train_') and len(x['F'])==12
        y,sy=exact(x,return_lu=True)
        basic=GraphFilter(x,'none',sy[:4])
        op,h=lowband(basic,CUT)
        assert h['covered']
        M,err=features(op,x['F'],N,y);G.append(M)
        logs.append(dict(tag=t,**h,check=err))
        if i%10==9:print(i+1,round(clock()-start,2),flush=True)
    assert len(G)==130
    np.savez_compressed(out/'moments.npz',moments=np.stack(G),tags=np.array([r['tag'] for r in logs]))
    table(out/'structures.csv',logs)
    a=estimate(np.mean(G,axis=0))
    proofrows=[]
    for name in ['weights','standard','unconstrained']:
        for h in proof(a[name]):proofrows.append(dict(arm=name,**h))
        a[name+'_bern_abs']=max(max(abs(q['low']),abs(q['high'])) for q in proofrows if q['arm']==name)
    table(out/'certificate.csv',proofrows)
    dump(out/'bounded.json',a)
    print({k:v for k,v in a.items() if np.isscalar(v)},flush=True)
    assert a['weights_bern_abs']<=LIM
    provenance(out/'environment.json',[__file__,p/'index.csv',out/'bounded.json',ENGINE/'graph_filter.py',ENGINE/'enrich.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

