"""Prior-only design. No actual locations, response samples, stream IDs or scores."""
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu

def build(g,x):
    with np.load(C/f'registry/{g}.npz',allow_pickle=False) as f:
        xyz,ends,free,E,A0,F,ids=[f[n] for n in ('xyz_m','connectivity','free','E_Pa','area_m2','force','node_ids')]
    h=xyz[ends[:,1]]-xyz[ends[:,0]]
    l=np.linalg.norm(h,axis=1)
    h/=l[:,None]
    m=len(l)
    b=csr_matrix((np.column_stack([-h,h]).ravel(),(3*ends[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,free]
    k=E*A0/l
    K=(b.T@diags(k)@b).tocsc()
    factor=splu(K)
    u=factor.solve(F.reshape(2,-1).T[free])
    N=k[:,None]*(b@u)
    Q=np.empty((m,m))
    z_lookup={a:i for i,a in enumerate(ids)}
    z_ix=np.searchsorted(free,[3*z_lookup[j]+2 for j in x['nodes']])
    eps_z=0.
    for i in range(0,m,64):
        ix=slice(i,i+64)
        V=factor.solve(b[ix].T.toarray(order='F'))
        Q[:,ix]=b@V
        eps_z=max(eps_z,np.max(abs(V[z_ix].T[:,:,None]*N[ix,None,:]*1000-x['T'][ix])))
    sym=np.max(abs(Q-Q.T))
    assert eps_z<1.e-6 and sym<1.e-11
    assert np.max(abs(k*np.diag(Q)-x['rho']))<1.e-8
    Q*=1.e6/l[:,None] # selected gauge x candidate; multiply candidate force for each load
    mid={i:j for j,i in enumerate(x['ids'])}
    original=np.array([mid[v['member']] for v in gauges if v['g']==g])
    with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
        Eref=f['E']
    eps_e=float(np.max(abs(Q[original].T[:,:,None]*N[:,None,:]-Eref)))
    assert eps_e<1.e-4 and len(set(original))==int(x['p'])
    return Q,N,original,ids[ends],dict(g=g,rods=m,free_z=len(x['nodes']),max_z_mm=eps_z,max_e_ue=eps_e,symmetry=sym)
def write_npz(dest,**arrays):
    buffer=io.BytesIO()
    np.savez(buffer,**arrays)
    save(dest,buffer.getvalue())
def do_axdesign():
    for sub in ('templates','distances'):(X/sub).mkdir(exist_ok=True)
    stats=[];stations=[];union=[];cost=[];hashes={};order=positions()
    labels=['axRandom','axGain','mixGain','axGain2','mixGain2','addAx','zGain2','paired']
    for g in graphs:
        t=tms();x=nominal(g)
        p=int(x['p']);n=len(x['nodes']);m=len(x['ids'])
        Q,N,old,ends,check=build(g,x)
        stats.append(check)
        t1=tms()
        weights=class_prior(x['role'])
        e=np.square(Q)
        e*=(np.sum(N*N,axis=1)/50.)*(.25/(1-.25*x['rho']))**2
        z=matrix(x)
        zone=np.arange(p)
        rand=np.random.default_rng([50511,int(g)]).permutation(m)[:p]
        ax=np.array(greedy(e,weights,2*p)[0])
        mix=np.array(greedy(np.vstack([z,e]),weights,2*p)[0])
        gain=np.array(greedy(e/(1+z[:p].sum(axis=0)),weights,p)[0])
        # Code 0..n-1 for Z stations, n..n+m-1 for axial gauges.
        sel=[rand+n,ax[:p]+n,mix[:p],ax+n,mix,np.r_[zone,gain+n],order[g]['gain'][:2*p],np.r_[zone,old+n]]
        assert all(len(seq)==len(set(seq))==(p if j<3 else 2*p) for j,seq in enumerate(sel))
        U=np.unique(np.concatenate([seq[seq>=n]-n for seq in sel]))
        for i,j in enumerate(U):
            union.append(dict(g=g,index=i,slot=j,member=x['ids'][j],end1=ends[j,0],end2=ends[j,1],sd_ue=5.))
        for name,seq in zip(labels,sel):
            for k,slot in enumerate(seq):
                is_z=slot<n
                stations.append(dict(g=g,condition=name,rank=k+1,kind='Z' if is_z else 'axial',slot=slot if is_z else slot-n,
                    id=x['nodes'][slot] if is_z else x['ids'][slot-n],end1='' if is_z else ends[slot-n,0],end2='' if is_z else ends[slot-n,1]))
        # The scorer may inspect D0 summaries. No truth or sample index in this stage.
        powers={name:z[seq[seq<n]].sum(axis=0)+e[seq[seq>=n]-n].sum(axis=0) for name,seq in zip(labels,sel)}
        powers.update(axFull=e.sum(axis=0),bothFull=e.sum(axis=0)+z.sum(axis=0))
        ratio=.4*(1-.25*x['rho'])/(1-.1*x['rho'])
        D={key:np.sqrt(v)[:,None]*np.column_stack([ratio,np.ones(m)]) for key,v in powers.items()}
        t2=tms()
        pp=X/'templates'/f'{g}.npz'
        write_npz(pp,ids=x['ids'],rho=x['rho'],role=x['role'],p=x['p'],sigma=x['sigma'],nodes=x['nodes'],
            U=U,Q=Q[U],N=N,old=old)
        write_npz(X/'distances'/f'{g}.npz',**D)
        hashes[g]=sha(pp)
        cost.append(dict(g=g,prepare_ms=t1-t,selection_ms=t2-t1,archive_ms=tms()-t2))
        if int(g)%5==4:print(g,'p',p,'m',m,'union',len(U),flush=True)
        del Q,e,D,x,z,powers
    table(X/'design_checks.csv',stats);table(X/'stations.csv',stations);table(X/'union.csv',union)
    table(log/'cost.csv',cost)
    dump(X/'templates.json',dict(plan=sha(X/'plan.md'),code=sha(X/'design.py'),design=sha(X/'stations.csv'),
        input=sha(X/'union.csv'),templates=hashes,distances={g:sha(X/'distances'/f'{g}.npz') for g in graphs}))
