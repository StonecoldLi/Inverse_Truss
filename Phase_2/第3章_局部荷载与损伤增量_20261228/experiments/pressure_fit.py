"""O. Fixed count of training right-hand sides. No development targets used.
Each factor is varied independently. The polynomial is the only learned object.
"""
from common import *
from bounded_fit import GraphFilter,lowband,features,estimate,family,proof,N,CUT,LIM
from scipy.optimize import minimize,linprog
from functools import lru_cache
SEED=262812
ANALYSIS=('old','mix')
def local(x,rng):
    p=x['xyz_m'];e=x['connectivity'];j=x['member_role']
    free=np.zeros_like(p,dtype=bool)
    free.ravel()[x['free']]=True
    ok=free.all(1)
    top=e[j=='upper_chord'];bottom=e[j=='lower_chord']
    a,b=np.unique(top),np.unique(bottom)
    adj=top[ok[top].all(1)]
    F=np.zeros((4,len(p),3))
    F[0,rng.choice(a[ok[a]])]=rng.standard_normal(3)
    i,k=adj[rng.integers(len(adj))]
    F[1,i]=rng.standard_normal(3);F[1,k]=-F[1,i]
    F[2,rng.choice(b[ok[b]]),:2]=rng.standard_normal(2)
    F[3,rng.choice(np.flatnonzero(ok),8,replace=False)]=rng.standard_normal((8,3))
    F*=1000./norm(F,axis=2).sum(1)[:,None,None]
    assert np.allclose(norm(F,axis=2).sum(1),1000.,rtol=0.,atol=1.e-10)
    assert ((norm(F,axis=2)>0).sum(1)==[1,2,1,8]).all() and not F[:,~free].any()
    return F.reshape(4,-1)
def critical(op,F,Y):
    # Critically compressed bars are fixed from the reference for each training load.
    y=Y[1];base,g=op.setup(F[:,op.f].T.copy())
    init=op.map(base,F)[1]
    indices=[pressure(yy,yy)[0] for yy in y];assert min(map(len,indices))>0
    i=np.repeat(np.arange(len(y)),list(map(len,indices)));j=np.concatenate(indices)
    norm0=np.sqrt(np.bincount(i,weights=y[i,j]**2))[i];assert (norm0>0).all()
    D=np.empty((N+1,len(i)))
    D[-1]=(y[i,j]-init[i,j])/norm0
    for k,z in enumerate(op.terms(g,N)):D[k]=((op.B@op.finish(z)).T[i,j]*op.k[j])/norm0
    w=.85**np.arange(N)
    m=op.predict(F,w)[1]
    err=abs(norm((m[i,j]-y[i,j])/norm0)**2-norm(D[:-1].T@w-D[-1])**2)
    assert err<1.e-9
    return D@D.T/len(y),len(j),err
def moments(out):
    assert_fresh(out)
    rng=np.random.default_rng(SEED)
    start=clock();p=INPUT/'train';bank=[];rows=[];extra={};loads=[]
    for r in read(p/'index.csv'):
        t=r['tag'];assert t.startswith('train_')
        x=load(p/(t+'.npz'),r['input_sha256'])
        assert list(x['keys'])==['C06','W+X','D','S400','S600','W350','S_half','Lr','L_patch_1','L_patch_2','L_point_1','L_point_2']
        F=x['F'];add=extra[t]=local(x,rng)
        for i,u in enumerate(add):
            for k in np.flatnonzero(norm(u.reshape(-1,3),axis=1)>0):
                loads.append(dict(tag=t,pattern=['upper','dipole','lower','eight'][i],node_index0=k,
                             Fx_N=u[3*k],Fy_N=u[3*k+1],Fz_N=u[3*k+2]))
        output,sy=exact(x,F,True)
        op,h=lowband(GraphFilter(x,'none',sy[:4]),CUT)
        assert h['covered']
        vv=[]
        for kind,f in zip(ANALYSIS,(F,np.vstack((F[:4],add,F[8:])))):
            target=output if kind=='old' else from_u(x,f,sy[-1].solve(f[:,op.f].T.copy()).T,*sy[:3])
            a,err=features(op,f,N,target)
            b,n,er=critical(op,f,target)
            vv.append([a,b])
            rows.append(dict(tag=t,kind=kind,n_loads=len(f),n_critical=n,full_check=err,critical_check=er,**h))
        bank.append(vv)
        if len(bank)%10==0:print(t,round(clock()-start,1),flush=True)
    assert len(bank)==len(extra)==130
    table(out/'structures.csv',rows);table(out/'applied.csv',loads)
    np.savez_compressed(out/'newloads.npz',**extra)
    np.savez_compressed(out/'matrices.npz',G=np.stack(bank),tags=list(extra))
    provenance(out/'environment.json',[__file__,INPUT/'train/index.csv',ENGINE/'graph_filter.py',ENGINE/'measures.py',out/'matrices.npz',out/'newloads.npz'])
    print('training only',len(bank),len(extra)*4,len(loads),flush=True)
@lru_cache(None)
def constraints(parts=128):
    # Build Bernstein coefficients of T_j(s), s in [-1,1], degree-elevated to 24.
    # Multiplication by s (a linear polynomial) is done before degree elevation.
    left=-1.+2.*np.arange(parts)/parts;right=left+2./parts
    def mul(v,l=1.,r=1.):
        j=np.arange(v.shape[1]+1);b=j/(len(j)-1)
        y=np.zeros((len(v),len(j)))
        y[:,:-1]=np.broadcast_to(l,(len(y),))[:,None]*v*(1.-b[:-1])
        y[:,1:]+=np.broadcast_to(r,(len(y),))[:,None]*v*b[1:]
        return y
    arr=[np.ones((parts,1)),np.column_stack((left,right))]
    while len(arr)<N+1:arr.append(2*mul(arr[-1],left,right)-mul(mul(arr[-2])))
    lifted=[]
    for v in arr:
        while v.shape[1]<N+1:v=mul(v)
        lifted.append(v)
    B=np.stack(lifted,axis=-1)
    for x in [0.,.32,.5,1.]:
        B1=B
        for _ in range(N):B1=B1[:,:-1]*(1.-x)+B1[:,1:]*x
        assert abs(B1[:,0]-np.polynomial.chebyshev.chebvander(left*(1.-x)+right*x,N)).max()<3.e-10
    return B.reshape(-1,N+1)
def direct(G):
    # r(lambda)=sum z_i * v_24 * T_i((1.02-lambda)/.98), including the constant term.
    W,v=family()
    W=np.vstack((np.zeros(N),W));v=np.r_[1.,v]
    T=np.column_stack((W,-np.ones(N+1)))
    H=T@G@T.T
    e=v[-1]/v;const=(LIM-1.e-7)/v[-1]
    H=.5*(H+H.T)*np.outer(e,e)/H[-1,-1]
    A=constraints()
    grad=lambda z:2*H@z
    f=lambda z:z@(H@z)
    z0=np.eye(N+1)[-1]
    assert max(abs(A@z0))<const
    # Add all violated inequalities at each round, then check the full set.
    Q=np.concatenate([A,-A]);active=set();last=z0
    for step in range(60):
        cons=[dict(type='eq',fun=lambda z: e@z-1.,jac=lambda z:e)]
        if active:
            B=Q[sorted(active)]
            cons.append(dict(type='ineq',fun=lambda z:const-B@z,jac=lambda z:-B))
        ans=minimize(f,last,jac=grad,constraints=cons,method='SLSQP',options=dict(ftol=1.e-13,maxiter=2000))
        assert ans.success,ans.message
        z=last=ans.x
        bad=np.flatnonzero(Q@z>const+1.e-9)
        if not len(bad):break
        active.update(bad.tolist())
    assert abs(e@z-1.)<1.e-9 and (abs(A@z).max()<=const+1.e-9)
    lp=linprog(grad(z),A_ub=Q,b_ub=np.full(len(Q),const),A_eq=e[None,:],b_eq=[1.],bounds=(None,None),method='highs-ds')
    assert lp.success
    gap=grad(z)@z-lp.fun
    a=e*z;a/=sum(a)
    w=a@W
    assert gap<5e-5
    return dict(weights=w,iterations=int(ans.nit),optimality_gap_scaled=gap,rounds=step+1,active=len(active),
                min_eig=np.linalg.eigvalsh(H).min(),mix=a)
def fit(out,path):
    assert_fresh(out)
    m=load(path/'matrices.npz')
    assert m['G'].shape==(130,2,2,25,25)
    coeff={};proofrows=[];fitrows=[]
    def check(arm,w,mix=None,setting=None,**args):
        cert=proof(w)
        peak=max(max(abs(q['low']),abs(q['high'])) for q in cert)
        assert peak<=LIM and all(u['checked'] for u in cert)
        for q in cert:proofrows.append(dict(arm=arm,**q))
        row=dict(arm=arm,bern_peak=peak)
        if setting is not None:row.update(setting)
        if mix is not None:row['negative_mix']=int((np.array(mix)<0).sum())
        for key in ('iterations','rounds','active','optimality_gap_scaled','min_eig'):
            if key in args:row[key]=args[key]
        r=np.r_[w,-1.]
        for j,g in enumerate(ANALYSIS):
            for k,label in enumerate(('full','critical')):
                row[g+'_'+label]=r@G[j,k]@r
        fitrows.append(row);coeff[arm]=dict(weights=w,bern_peak=peak,mix=mix)
        print(arm,peak,flush=True)
    G=m['G'].mean(0)
    check('standard',family()[0][-1])
    for j,g in enumerate(ANALYSIS):
        for k,loss in enumerate(('avg','bar')):
            M=G[j,:k+1].mean(0)
            for mode,solver in [('convex',estimate),('direct',direct)]:
                label='_'.join([g,loss,mode])
                data=solver(M)
                check(label,data.pop('weights'),setting=dict(load=g,loss=loss,bound=mode),**data)
    assert len(coeff)==9
    dump(out/'coefficients.json',coeff)
    table(out/'fit.csv',fitrows);table(out/'certificate.csv',proofrows)
    provenance(out/'environment.json',[__file__,path/'matrices.npz',Path(__file__).with_name('bounded_fit.py'),Path(__file__).with_name('spectrum.py'),out/'coefficients.json'])
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--stage',choices=['moments','fit'],required=True)
    c.add_argument('--out',required=True,type=Path)
    c.add_argument('--matrices',type=Path,default=RES/'pressure_matrices')
    a=c.parse_args()
    if a.stage=='moments':moments(a.out)
    else:fit(a.out,a.matrices)

