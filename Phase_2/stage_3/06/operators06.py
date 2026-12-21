"""Locked 06.1A: reconstruct archived B11 and compare truss recovery paths."""
from base06 import *
from svd06 import fit
from engineering06 import collect

def diff(p,t,floor=1e-12):
    return norm(p-t,axis=-1)/np.maximum(norm(t,axis=-1),floor)

def get_batch(t,keys):
    view=b.train if t in b.tr else b.dev
    if t in b.tr:
        assert t in {r['tag'] for r in read('train_sample.csv')} and keys==templates
    x=view.inputs(t,keys);ids=view.ids(t)
    assert set(keys)<=set(templates+inner)
    y=view.targets(t,keys)
    if t in b.sel:
        for a,other in ((x,b.select.inputs(t,keys)),(ids,b.select.ids(t)),(y,b.select.targets(t,keys))):
            assert all(np.array_equal(a[k],other[k]) for k in other)
    return x,ids,[y[q] for q in Q]

def mechanics(x):
    # Reverse both the end order and direction. Extension stays tensile-positive.
    xyz=x['xyz_m'];j,i=x['connectivity'].T
    l=norm(xyz[j]-xyz[i],axis=1);axis=(xyz[j]-xyz[i])/l[:,None]
    assert np.allclose(l,x['length_m'],rtol=1e-13,atol=0)
    k=x['E_Pa']*x['area_m2']/l
    c,f=x['fixed'],x['free']
    columns=np.concatenate((3*i[:,None]+np.arange(3),3*j[:,None]+np.arange(3)),1)
    B=sp.coo_matrix((np.c_[-axis,axis].ravel(),(np.repeat(np.arange(len(i)),6),columns.ravel())),
                    shape=(len(i),xyz.size)).tocsr()
    assert np.array_equal(np.sort(np.r_[f,c]),np.arange(xyz.size)) and np.all(k>0)
    An=sp.diags(k)@B[:,f]
    return k,An,B[:,c].T@An,B[:,f].T@An

def direct(x,G,F,W,L):
    # All gates are graph-only. Check their action on each column before readout.
    layer=1+.5*np.tanh(G['g']@W[5]).reshape(4,16)
    assert np.array_equal(layer,b.gate(W,G['g'])[0][0])
    product=layer.prod(0)
    gated=b.features(x,F,gates=layer)
    explicit=b.prediction(x,G,F,W,features0=gated,explicit=True)
    pred=b.prediction(x,G,F,W,features0=L)
    h=b.o.encode(W,b.o.code(G,F),G['g'])[0]
    global_coeff=[h@w for w in W[2:5]]
    coeff=[np.column_stack((a,np.tile(w*product,(len(F),1)))) for a,w in zip(global_coeff,W[6:])]
    discrepancies={}
    for j,q in enumerate(Q):
        den=np.maximum(norm(gated[j],axis=1),1e-12)
        discrepancies[q+'_gate_col']=np.max(norm(gated[j]-L[j]*product,axis=1)/den,axis=1)
        discrepancies[q+'_explicit']=diff(explicit[j],pred[j],floors[j])
    return pred,coeff,discrepancies

def metrics(Y,P):
    out={}
    for i,(q,y,p,floor) in enumerate(zip(Q,Y,P,floors)):
        d=norm(y,axis=1);err=norm(p-y,axis=1)
        e=err/np.maximum(d,floor)
        cent=norm(y-y.mean(1)[:,None],axis=1)
        ok=(cent>0)&(np.ptp(y,axis=1)>0)
        r2=np.full(len(y),np.nan);r2[ok]=1-(err[ok]/cent[ok])**2
        hit=(d>floor)&(e<=.02)
        out.update({q:e,q+'_abs':err,q+'_RMSE':err/np.sqrt(y.shape[1]),q+'_near':(d<=floor).astype(int),
            q+'_hit2':hit.astype(int),q+'_hit99':(r2>=.99).astype(int),q+'_joint':(hit&(r2>=.99)).astype(int),
            q+'_undefined_R2':(~ok).astype(int)})
    v=np.array([out[q] for q in Q])
    out.update(E=v.mean(0),MS=(v*v).mean(0))
    return out

def recover(x,F,Y,P,ops):
    k,An,Kcf,Kff=ops
    c=x['fixed'];f=x['free']
    den_f=np.maximum(norm(F[:,f],axis=1),1e-12)
    def mapped(u):
        return [u,(An@u.T).T,(Kcf@u.T).T-F[:,c]],(Kff@u.T).T-F[:,f]
    base,rb=mapped(Y[0])
    raw,rb0=b.o.recover(x,k,F,Y[0])
    H,rh=mapped(P[0])
    ref,r0=b.o.recover(x,k,F,P[0])
    assert np.array_equal(P[0],H[0])
    # Original direct-head balance depends on the predicted displacement only.
    _,rd=mapped(P[0])
    assert np.array_equal(rh,rd)
    checks=dict(FE_N=diff(base[1],Y[1],1e-6),FE_R=diff(base[2],Y[2],1.),
        FE_endpoint_N=diff(raw[1],Y[1],1e-6),FE_endpoint_R=diff(raw[2],Y[2],1.),
        FE_free=norm(rb,axis=1)/den_f,FE_endpoint_free=norm(rb0,axis=1)/den_f,
        recovered_N_cross=diff(H[1],ref[1],1e-6),recovered_R_cross=diff(H[2],ref[2],1.),
        free_cross=norm(rh-r0,axis=1)/np.maximum(den_f,norm(r0,axis=1)),
        u_change=diff(H[0],P[0]),free_change=norm(rh-rd,axis=1)/den_f)
    assert all(np.isfinite(v).all() and v.max()<1e-10 for v in checks.values()),{k:v.max() for k,v in checks.items()}
    stats={}
    for method,Z,r in [('direct',P,rd),('recovered',H,rh)]:
        a=metrics(Y,Z)
        a.update(equil=norm(r,axis=1)/den_f,constitutive=diff(Z[1],H[1],1e-6),reaction=diff(Z[2],H[2],1.))
        stats.update({method+'_'+k:v for k,v in a.items()})
    assert all(np.isfinite(v).all() for v in stats.values())
    return H,dict(**stats,**checks)

def spaces(G,L,Fc,Y,i,ops):
    # Divisors come from u, N, R, never the shifted reaction target.
    _,An,Kcf,_=ops
    X=[np.column_stack((G[q],L[j][i])) for j,q in enumerate('UNT')]
    U=X[0]; V=[U,An@U,Kcf@U]
    assert [m.shape[1] for m in X]==[70,96,52]
    ref=[a[i] for a in Y]; T=[ref[0],ref[1],ref[2]+Fc]
    d=[max(norm(y),f) for y,f in zip(ref,floors)]
    y=np.concatenate([a/v for a,v in zip(T,d)])
    M=np.vstack([a/v for a,v in zip(V,d)])
    return X,M,y,T,d

def projection(G,L,Fc,Y,i,ops):
    X,M,y,T,d=spaces(G,L,Fc,Y,i,ops)
    info=dict(Fc_norm=norm(Fc),shifted_R_norm=norm(T[-1]))
    for q,m,a,v,f,r in zip(Q,X,T,d,floors,Y):
        info.update(fit(m/v,a/v,q))
        info[q+'_norm']=norm(r[i]);info[q+'_den']=v;info[q+'_near']=int(norm(r[i])<=f)
        info[q+'_min_error12']=np.sqrt(info[q+'_sq12'])
        if info[q+'_near']:info[q+'_over2']=0
    info.update(fit(M,y,'J',3))
    info['J_near']=int(any(info[q+'_near'] for q in Q))
    if info['J_near']:info['J_over2']=0
    info['direct_min_MS12']=np.mean([info[q+'_sq12'] for q in Q])
    return info,(X,M,y,T,d)

def compare_space(P,H,coef,i,Fc,sys0,info,record):
    X,M,y,T,d=sys0
    for j,q in enumerate(Q):
        out=X[j]@coef[j][i]
        free_pred=out-Fc if q=='R' else out
        record[q+'_reconstruct']=norm(free_pred-P[j][i])/d[j]
        record[q+'_target_check']=abs(norm(out-T[j])/d[j]-record['direct_'+q])
    a=coef[0][i]
    record['joint_reconstruct']=norm(M@a-np.concatenate([H[0][i]/d[0],H[1][i]/d[1],(H[2][i]+Fc)/d[2]]))
    r=M@a-y
    record['joint_sq_check']=abs(r@r/3-record['recovered_MS'])
    errors=[record[q+'_'+suffix] for q in Q for suffix in ['reconstruct','target_check','gate_col','explicit']]
    record['space_max']=max(*errors,record['joint_reconstruct'],record['joint_sq_check'])
    assert record['space_max']<=1e-10,record['space_max']
    for q in (*Q,'J'):
        actual=record['recovered_MS'] if q=='J' else record['direct_'+q]**2
        record[q+'_actual_sq']=actual
        for cutoff in (10,12,14):
            gap=actual-info[f'{q}_sq{cutoff}']
            record[f'{q}_gap{cutoff}']=gap
            assert gap>=-1e-9,(q,cutoff,gap)
        info[f'{q}_actual_sq_{record["seed"]}']=actual

