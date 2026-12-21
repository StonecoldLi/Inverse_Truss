"""No updates. Independent Kff, node-space residual and four-layer gate checks."""
from potential import *
from explicit_b import audit as explicit_supervision

def rel(x,y):
    return norm(x-y)/max(1e-14,norm(y))
def inner_product(x,y):return (x*y).sum(1)

def check(t,seed):
    W=h.start(seed)
    x,FF,targets=h.fetch(t)
    keys=['C06','W+X','S300','W450','L_patch_1','L_point_2']
    I=np.array([b.keys.index(k) for k in keys])
    F=FF[I];Y={q:targets[q][I] for q in Q}
    Z=b.load(h.cache_path(t))
    T=b.load(path(t))
    G=b.graph(x)
    k=x['E_Pa']*x['area_m2']/x['length_m']
    _,_,K=b.o.matrix(x,k=k)
    ff=F[:,x['free']]
    d=np.maximum(np.sum(ff*ff,axis=1)*45./np.mean(x['E_Pa']*x['area_m2']),1e-12)
    assert np.array_equal(d,T['den'][I])
    def apply(u):return (K@u.T).T
    def pi(u):return inner_product(u,.5*apply(u)-ff)
    def gap(v):return .5*inner_product(v,apply(v))
    y=Y['u']
    exact=pi(y)
    assert (exact<0).all()
    zero=np.zeros_like(y)
    assert (pi(zero)==0).all() and (pi(-y)>0).all() and (pi(y*.5)<0).all()
    L0,base,P0,e=explicit_supervision(W,x,F,Y)
    u=P0[0]
    pure,grad,raw=potential(W,Z,T,I)
    # Physical adjoint from independent Kff at the complete prediction.
    code=b.o.code(G,F)
    g=G['g']
    layer=np.tanh(g@W[3]).reshape(4,16)
    gates=1+.5*layer
    loc=b.features(x,F,gates=gates)[0]
    jac=[]
    for j in range(4):
        other=gates.copy();other[j]=1
        jac.append(b.features(x,F,gates=other)[0])
    def adj(dU):
        hidden,raw0,s=b.o.encode(W,code,g)
        dw2=hidden.T@(dU@G['U'])
        dh=(dU@G['U'])@W[2].T
        dl=np.einsum('ki,jkil->jl',dU,np.stack(jac))*W[4]
        return [code.T@(dh*(1+s)),np.outer(g,(dh*raw0*(1-s*s)).sum(0)),dw2,
                np.outer(g,(.5*dl*(1-layer*layer)).ravel()),np.einsum('ki,kil->l',dU,loc)]
    true=adj((apply(u)-ff)/d[:,None]/len(I))
    alt=adj(apply(u-y)/d[:,None]/len(I))
    direct=pi(u)
    shift=gap(u-y)
    cmp=dict(raw_diff=rel(raw,direct),FE_diff=rel(T['exact'][I],exact),
             shifted_diff=rel(raw-T['exact'][I],shift),normalized_diff=rel(pure,np.mean(direct/d)),
             grad_diff=max(rel(a,c) for a,c in zip(grad,true)),
             shift_grad_diff=max(rel(a,c) for a,c in zip(grad,alt)))
    # Test the constant shift and negative sign also away from the initial network.
    for probe in [zero,.5*y,-y,y]:
        assert np.max(abs(pi(probe)-exact-gap(probe-y))/abs(exact))<1e-10
    # Use all four settings on the identical supervised objective, no Adam step.
    for lam in GRID:
        dg,log=combined(W,Z,T,I,lam)
        assert abs(log[3]-(L0+lam*np.mean(direct/d)))<1e-10
        assert max(rel(v,a+lam*c) for v,a,c in zip(dg,base,true))<1e-9
    assert max(cmp.values())<1e-9,cmp
    finite=[]
    # Full parameter-block central derivatives against explicit potential, not the cached Gram.
    L=b.features(x,F)[0]
    for j,idx in enumerate(WIDS):
        direction=grad[j]/norm(grad[j])
        vals=[]
        for m in (-1,1):
            wp=W.copy();wp[j]=W[j]+m*1e-6*direction
            pred,_=h.predict(x,G,F,wp,L)
            vals.append(np.mean(pi(pred[0])/d))
        analytic=(grad[j]*direction).sum()
        numeric=(vals[1]-vals[0])/2e-6
        error=rel(numeric,analytic)
        assert error<1e-5,(t,idx,error)
        finite.append(dict(tag=t,seed=seed,parameter='w'+str(idx),analytic=analytic,numeric=numeric,relative=error))
    detail=[]
    for i,key in enumerate(keys):
        detail.append(dict(tag=t,seed=seed,key=key,Fc_N=norm(F[i,x['fixed']]),Ff_N=norm(ff[i]),den_J=d[i],
            raw_J=raw[i],explicit_J=direct[i],FE_J=exact[i],half_FE_J=pi(y*.5)[i],negative_FE_displacement_J=pi(-y)[i],
            gap_J=raw[i]-T['exact'][I[i]],shifted_J=shift[i],normalized_pi=raw[i]/d[i],
            exact_total_at_lambda_01=.1*exact[i]/d[i]))
    # External load at a single restrained DOF. Response is known analytically, no FE solve.
    R=np.zeros_like(F[:1]);R[0,x['fixed'][0]]=-1000.
    C=dict(z=b.o.code(G,R),g=G['g'][None])
    Tc,note=potential_stats(x,R,zero[:1])
    val,dg,r=potential(W,C,Tc,np.array([0]))
    pred,res=h.predict(x,G,R,W)
    assert note['floor_hits']==1 and Tc['den'][0]==FLOOR_J
    assert not any(np.any(q) for q in [pred[0],pred[1],pred[2]+R[:,x['fixed']],res,r,*dg]) and val==0.
    constrained=dict(tag=t,seed=seed,dof0=x['fixed'][0],Fc_N=-1000,R_N=pred[2][0,0],
                    den_J=Tc['den'][0],u_norm=norm(pred[0]),N_norm=norm(pred[1]),free=norm(res),
                    pi_J=r[0],grad_norm=magnitude(dg))
    return dict(tag=t,seed=seed,L0=L0,pi_scaled=pure,grad_L0=magnitude(base),grad_pi=magnitude(grad),**cmp),detail,finite,constrained

def run():
    tags=roster()[1]
    assert sha(P/'potential.py')==js(P/'plan.json')['source']
    # First pilot tag in each nonempty family-by-scale stratum. No fitting.
    sample=list(dict.fromkeys(t.split('_')[1]+'_'+t.split('_')[2] for t in tags))
    rows=[];cases=[];derivatives=[];tests=[]
    for j,label in enumerate(sample):
        t=next(t for t in tags if f'_{label}_' in t)
        r,c,f,p=check(t,seeds[j%3])
        rows.append(r);cases+=c;derivatives+=f;tests.append(p)
    for file,data in [('audit.csv',rows),('sign.csv',cases),('gradients.csv',derivatives),('constrained.csv',tests)]:
        table(P/file,data)
    assert all(r['exact_total_at_lambda_01']<0 for r in cases)
    assert len(cases)==6*len(rows)
    files=['potential.py','audit062.py','plan.json','pilot_roster.csv','pilot_order.npz','cache_pilot.csv',
           'audit.csv','sign.csv','gradients.csv','constrained.csv']
    gate=dict(passed=True,updates=0,graphs=len(rows),loads=len(cases),fd_max=max(r['relative'] for r in derivatives),
        checks={k:max(r[k] for r in rows) for k in rows[0] if k.endswith('_diff')},
        sha256={k:sha(P/k) for k in files})
    dump(P/'gate.json',gate)
    print({k:v for k,v in gate.items() if k!='sha256'})
if __name__=='__main__':run()
