"""Pre-update gate. Verify input receipts, FE recovery, primal and adjoint in SI units."""
from hard06 import *
from explicit_b import audit
from prepare_b import prerequisites

def relative(a,c):
    return norm(a-c)/max(norm(c),1e-14)

def validate_cache():
    receipts=read(B/'cache_checks.csv')
    assert [r['tag'] for r in receipts]==b.tr+b.sel
    assert sum(int(r['count']) for r in receipts if r['view']=='train')==6500
    assert sum(int(r['count']) for r in receipts if r['view']=='select')==612
    for r in receipts:
        assert sha(cache_path(r['tag']))==r['stats_sha']
        assert sha(A/'slots'/(r['tag']+'.csv'))==r['slots_sha']
        assert all(float(r[k])<1e-10 for k in ('FE_N','FE_R','FE_free'))
    return receipts

def audit_one(t,s):
    W=start(s)
    x,F0,Y0=fetch(t)
    keys=['C06','W+X','S300','W450','L_patch_1','L_point_2']
    I=np.array([b.keys.index(k) for k in keys])
    F=F0[I]
    Y={q:y[I] for q,y in Y0.items()}
    Z={k:v[I] for k,v in b.load(cache_path(t)).items()}
    actual,grad=loss(W,Z,np.arange(len(I)))
    target,adj,P,e=audit(W,x,F,Y)
    raw,_=stats(x,F,Y)
    e2=errors(W,raw)
    a,_=coeff(W,raw['z'],raw['g'])
    G=b.graph(x)
    L=b.features(x,F)[0]
    H,_=predict(x,G,F,W,L)
    Hfull=b.prediction(x,G,F,b.init(s,G,True))
    # The forward displacement of full B11 at its initial weights must be identical.
    control=relative(H[0],Hfull[0])
    assert control<1e-10
    cross=2*np.einsum('bi,bqij,bj->bq',a[:,:54],raw['M'][:,:,:54,54:],a[:,54:])
    # Compare predicted fields after propagation through the three augmented bases.
    _,An,Kcf,_=mechanics(x)
    U=np.concatenate([np.broadcast_to(G['U'],(len(F),*G['U'].shape)),L],axis=2)
    allU=np.einsum('bik,bk->bi',U,a)
    Fc=F[:,x['fixed']]
    reconstructed=[allU,(An@allU.T).T,(Kcf@allU.T).T-Fc]
    denom=norm(Y['R'],axis=1)
    wrong=lambda p,d:float(np.max(abs(norm(p-Y['R'],axis=1)/d-e[:,2])))
    probes=dict(cross_removed_max_sq=float(abs(cross).max()),Fc_omitted=wrong(P[2]+Fc,denom),
                Fc_twice=wrong(P[2]-Fc,denom),wrong_denom=wrong(P[2],norm(Y['R']+Fc,axis=1)))
    # A nonzero difference is required for the negative controls.
    assert all(v>1e-10 for v in probes.values()) and norm(Fc[0])>0
    checks=dict(loss_rel=relative(actual,target),channel_rel=relative(e2,e),shared_u=control)
    for j,q in enumerate(Q):
        checks[q+'_pred']=relative(H[j],P[j])
        checks[q+'_from_columns']=relative(reconstructed[j],P[j])
    for i,u,v in zip(WIDS,grad,adj):
        checks[f'w{i}_grad']=relative(u,v)
    assert max(checks.values())<1e-9,(t,s,checks)
    return dict(tag=t,seed=s,keys='|'.join(keys),C06_Fc_N=norm(Fc[0]),C06_R_N=denom[0],
                C06_RplusFc_N=norm(Y['R'][0]+Fc[0]),cached=actual,explicit=target,**checks,**probes,
                **{f'cross_{q}_max_abs':np.max(abs(cross[:,j])) for j,q in enumerate(Q)})

def fd(seed):
    W=start(seed)
    ids=order(seed)[0]
    rows=[b.load(cache_path(b.tr[k//50])) for k in ids]
    Z={q:np.stack([x[q][k%50] for x,k in zip(rows,ids)]) for q in rows[0]}
    I=np.arange(16)
    val,grads=loss(W,Z,I)
    tests=[]
    for j,i in enumerate(WIDS):
        d=grads[j]/norm(grads[j])
        test=[]
        for scale in [-1.,1.]:
            V=[w.copy() for w in W]
            V[j]+=d*(scale*1.e-6)
            test.append(loss(V,Z,I)[0])
        numeric=(test[1]-test[0])/2.e-6
        ref=np.sum(grads[j]*d)
        err=relative(numeric,ref)
        assert err<1e-5,(seed,i,err)
        tests.append(dict(seed=seed,parameter=i,step=0,loss=val,analytic=ref,numeric=numeric,relative=err))
    return tests

def selection_check():
    V=assemble(b.sel)
    W=start(11)
    cached=errors(W,V)
    direct=[]
    for t in b.sel:
        x,F,Y=fetch(t)
        p,_=predict(x,b.graph(x),F,W)
        direct.append(np.stack([norm(a-Y[q],axis=1)/np.maximum(norm(Y[q],axis=1),f)
                                 for q,a,f in zip(Q,p,floors)],axis=1))
    direct=np.concatenate(direct)
    assert direct.shape==cached.shape==(612,3)
    diff=np.max(abs(cached-direct)/np.maximum(1,direct))
    assert diff<1e-10
    return diff

if __name__=='__main__':
    prerequisites()
    validate_cache()
    q=[audit_one(sorted(t for t in b.tr if t.startswith(f'train_{family}_S{scale}_'))[0],seeds[(i+scale-1)%3])
       for i,family in enumerate(('C1','C2','F1')) for scale in (1,2,3)]
    tests=[r for s in seeds for r in fd(s)]
    v=selection_check()
    table(B/'explicit_checks.csv',q)
    table(B/'gradient_fd.csv',tests)
    fields=['hard06.py','explicit_b.py','prepare_b.py','audit_b.py','cache_checks.csv','plan_b.json',
            'initial.csv','gradient_fd.csv','explicit_checks.csv']
    gate=dict(passed=True,updates=0,scope='06.1B',samples=len(q),loads=len(q)*6,valid=612,
              validation_max=v,loss_max=max(r['loss_rel'] for r in q),
              grad_max=max(r[f'w{i}_grad'] for i in WIDS for r in q),
              fd_max=max(r['relative'] for r in tests),sha256={k:sha(B/k) for k in fields})
    dump(B/'gate_b.json',gate)
    print({k:x for k,x in gate.items() if k!='sha256'})

