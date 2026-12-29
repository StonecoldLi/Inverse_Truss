"""In-memory multi-load forward engine, signed envelopes and deterministic review flags."""
from model_io import *
from measures import numeric,pressure,vrel
def weights(method,seed=11):
    if method in ('gnn','learned'):
        grp=NET if method=='gnn' else BAS
        path=grp/f'net_{seed}.pt'
        require(jread(grp/f'run_{seed}.json')['sha']==sha(path),'Model checksum mismatch')
        if method=='gnn':
            from graphnet import getmodel
            return getmodel(path)
        from physical import restore
        return restore(path)
    if method=='b11':
        return [q[199].copy() for _,q in sorted(load(S/f'03/runs/B11_{seed}.npz').items()) if _.startswith('w') and _[1:].isdigit()]
    require(method in ('fe','v4','v64'),'Unknown method')
    return None
def solve(x,method,net):
    if method=='fe':return LinearFE(x).solve(x['F'])
    if method=='gnn':
        from graphnet import predict
        return predict(net,x)
    if method=='b11':
        # Comparison only, legacy environment required. Never used to process external inputs.
        if str(S/'03') not in sys.path:sys.path.insert(0,str(S/'03'))
        import model03 as m
        return m.prediction(x,m.graph(x),x['F'],net)
    from physical import predict_basis
    return predict_basis({'v4':'V4','v64':'V64','learned':'Learned'}[method],net,x,x['F'])
def coverage(x):
    out=[];ed=x['connectivity'];p=x['xyz_m'];m=len(ed);n=len(p)
    if not (336<=m<=1792 and 98<=n<=479):out.append('SIZE')
    roles=x['member_role'];upper=np.unique(ed[roles=='upper_chord']);lower=np.unique(ed[roles=='lower_chord'])
    if not len(upper) or not len(lower) or set(roles)!=set(['upper_chord','lower_chord','web']) or len(np.intersect1d(upper,lower)) or len(upper)+len(lower)!=n:
        out.append('TOPOLOGY')
    else:
        mask=np.zeros(p.size,dtype=bool);mask[x['fixed']]=True
        A=(p[:,:2]-p[:,:2].min(0))/np.maximum(np.ptp(p[:,:2],axis=0),1e-12)
        a,b=A.T
        X=np.isclose(a,0,atol=1e-9,rtol=0)|np.isclose(a,1,atol=1e-9,rtol=0)
        Y=np.isclose(b,0,atol=1e-9,rtol=0)|np.isclose(b,1,atol=1e-9,rtol=0)
        corner=X&Y
        supports=[np.stack(c,axis=1) for c in [(corner,corner,corner),((a<1e-9)&(b<1e-9),Y,Y),(corner,corner,X|Y)]]
        if not any(np.array_equal(M,mask.reshape(n,3)) for M in supports):out.append('SUPPORT')
    if not np.allclose(x['E_Pa'],206e9,rtol=1e-6):out.append('MATERIAL')
    return out
def audit_response(case,Y,method):
    # Evaluate both equilibrium expressions and constitutive consistency independently.
    x=case.x;F=case.C@x['F'];B,k=axial(x);bf=B[:,x['free']];bc=B[:,x['fixed']]
    Uf,N,R=Y;Ff=F[:,x['free']];Fc=F[:,x['fixed']]
    reconstructed=(bf@Uf.T).T*k
    resN=vrel((bf.T@N.T).T,Ff,1e-6)
    resU=vrel((bf.T@reconstructed.T).T,Ff,1e-6)
    constitutive=vrel(N,reconstructed,1e-6);reaction=vrel(R,(bc.T@N.T).T-Fc,1.)
    Z=np.zeros_like(F);Z[:,x['free']]=Uf
    z=np.abs(Z[:,2::3]);peak=z.max(1)
    uid=case.ids['node_ids'];mids=case.ids['member_ids']
    near=z>=peak[:,None]-np.maximum(1e-12,1e-8*peak)[:,None]
    sel=np.where(near,uid[None],np.iinfo(uid.dtype).max).argmin(1)
    cases=dict(peak_abs_mm=peak*1e3,peak_node_id=uid[sel],peak_signed_mm=Z[np.arange(len(F)),3*sel+2]*1e3,
        peak_ties=near.sum(1),residual_direct=resN,residual_recovered=resU,constitutive=constitutive,reaction=reaction,
        free_force_N=norm(Ff,axis=1),work_J=(Ff*Uf).sum(1),active_nodes=(np.abs(F.reshape(len(F),-1,3)).max(2)>1e-8).sum(1))
    flags=coverage(x);approx=method!='fe'
    if case.state:flags.append('STIFFNESS_CHANGE')
    priority=np.zeros(len(mids),bool);eligible=[];critical=[]
    for j,row in enumerate(N):
        neg=np.flatnonzero(row<0);q=neg[np.argsort(row[neg],kind='stable')[:int(np.ceil(.10*len(neg)))]]
        priority[q]=True;critical.append(q)
    for s,key in [(1,'T'),(-1,'C')]:
        sign=s*N;idx=sign.argmax(0);mag=sign.max(0);present=mag>0
        tol=np.maximum(1e-6,1e-8*abs(mag))
        nclose=(sign>=mag-tol).sum(0)
        k=int(np.ceil(.05*present.sum()))
        priority[np.argsort(-mag,kind='stable')[:k]]=True
        eligible.append(dict(s=key,value_kN=np.maximum(mag,0)/1e3,signed_peak_kN=mag/1e3,index=idx,positive=present,ties=nclose))
        cases['max_'+key+'_kN']=np.maximum(sign.max(1),0)/1e3
        cases['max_'+key+'_id']=np.where(sign.max(1)>0,mids[sign.argmax(1)],0)
    env={p['s']:p for p in eligible}
    if case.state:priority[case.state['index']]=True
    require(all(np.isfinite(q).all() for q in [*Y,*cases.values()]),'Nonfinite output')
    return dict(cases=cases,priority=priority,env=env,flags=flags,approximate=approx,critical=critical)
def run_case(case,method='fe',net=None,base=None,check=False):
    details={};delta=healthy=None
    if case.state and base is None:raise ValueError('Supply corresponding nominal model for increments')
    if case.state and method=='fe':
        handle=LinearFE(base.x);healthy=handle.solve(base.x['F'])
        pred,delta,details=handle.single(base,case,healthy)
    else:
        pred=solve(case.x,method,net)
        if case.state:
            healthy=solve(base.x,method,net)
            delta=[p-h for p,h in zip(pred,healthy)]
    Y=combine(case.C,pred)
    audit=audit_response(case,Y,method)
    ref=None
    if check:
        # Independent full load-by-load reassembly, also for changed models.
        ref=exact(case.actual())
        a=numeric(ref,Y)
        audit['cases'].update({'error_'+q:a[q] for q in ('u','N','R','E','joint','u_r2','N_r2','R_r2')})
        audit['cases']['B_kN']=np.array([pressure(v,w)[2][0] for v,w in zip(ref[1],Y[1])])
    if delta is not None:delta=combine(case.C,delta)
    return Y,delta,audit,details,ref
