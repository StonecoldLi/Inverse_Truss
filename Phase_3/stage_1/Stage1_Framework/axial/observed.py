"""Synthetic data generator. No estimator, score selection or choice of gauges here."""
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def do_axprep():
    directory=X/'measured';directory.mkdir(exist_ok=True)
    receipt=json.loads((X/'templates.json').read_bytes())
    assert receipt['input']==sha(X/'union.csv')
    records=[];hashes={};time_rows=[]
    lookup={(v['g'],v['row']):v for v in rows(A/'truth.csv')}
    streams={(v['g'],v['row']):v for v in rows(A/'streams.csv')}
    assert set(lookup)==set(streams) and len(lookup)==1200
    for g in graphs:
        start=tms()
        pp=X/'templates'/f'{g}.npz'
        assert receipt['templates'][g]==sha(pp)
        with np.load(pp,allow_pickle=False) as f:
            ids,U,pts,old,Q,N,rho=[f[n] for n in ('ids','U','p','old','Q','N','rho')]
        p=int(pts);m=len(ids)
        with np.load(C/f'registry/{g}.npz',allow_pickle=False) as f:
            xyz,conn,area,E,rest,F=[f[s] for s in ('xyz_m','connectivity','area_m2','E_Pa','fixed','force')]
        with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
            orig=f['strain'];rid=f['row']
        m2i={a:i for i,a in enumerate(ids)}
        assert [m2i[q['member']] for q in gauges if q['g']==g]==old.tolist()
        active=np.searchsorted(U,old)
        assert np.array_equal(U[active],old)
        ij=xyz[conn[:,1]]-xyz[conn[:,0]]
        L=np.sqrt(np.sum(ij*ij,axis=1))
        unit=ij/L[:,None]
        dof=(conn[:,:,None]*3+np.arange(3)).reshape(len(L),6)
        v=np.column_stack((-unit,unit))
        local=np.einsum('na,nb,n->nab',v,v,area*E/L)
        I=np.repeat(dof,6,axis=1).ravel()
        J=np.tile(dof,(1,6)).ravel()
        keep=np.ones(xyz.size,bool);keep[rest]=False
        load=F.reshape(2,-1).T[keep]
        def solve(factor):
            K=coo_matrix(((local*factor[:,None,None]).ravel(),(I,J)),shape=(xyz.size,xyz.size)).tocsr()
            K=K[keep][:,keep].tocsc()
            u=np.zeros((xyz.size,2))
            u[keep]=spsolve(K,load,permc_spec='COLAMD',use_umfpack=False)
            resid=max(np.linalg.norm(K@u[keep]-load,axis=0)/np.linalg.norm(load,axis=0))
            assert resid<1.e-8
            eps=np.einsum('ij,ijk->ik',v[U],u[dof[U]])/L[U,None]
            return eps*1.e6,resid
        ref,ref_res=solve(np.ones(m))
        result=[]
        for j,r in enumerate(rid):
            i=(g,str(r));hist=streams[i];stream=int(hist['stream'])
            q=lookup[i]
            terms=[(m2i[q[s]],float(q[d])) for s,d in [('member','d'),('member2','d2')] if q[s]]
            factors=np.ones(m)
            for rod,d in terms:factors[rod]=1-d
            cur,rr=solve(factors) if terms else (ref,ref_res)
            target=cur-ref
            est_err=''
            if len(terms)==1:
                rod,d=terms[0]
                est=Q[:,rod,None]*N[rod]*d/(1-rho[rod]*d)
                est_err=max(abs(est-target).ravel())
                assert est_err<1.e-4
            z=np.random.default_rng([50512,int(g),stream]).standard_normal((2,m,2))[:,U,:]
            old_z=np.random.default_rng([40403,int(g),stream]).standard_normal((2,p,2))
            assert hashlib.sha256(old_z.tobytes()).hexdigest()==hist['strain']
            z[:,active,:]=old_z
            y=(cur+5*z[1])-(ref+5*z[0])
            err=float(np.max(abs(y[active]-orig[j])))
            assert err<1.e-4
            y[active]=orig[j]
            result.append(y)
            records.append(dict(g=g,row=r,stream=stream,group=hist['group'],residual=rr,old_points=p,new_points=len(U)-p,
                old_max_delta_ue=err,vs_template_max_ue=est_err,noise_sha=hashlib.sha256(z.tobytes()).hexdigest()))
        out=directory/f'{g}.npz'
        bfr=io.BytesIO()
        np.savez(bfr,row=rid,U=U,delta_ue=np.array(result))
        save(out,bfr.getvalue())
        hashes[g]=sha(out)
        time_rows.append(dict(g=g,ms=tms()-start))
        if int(g)%5==4:print(g,'generated',len(records),flush=True)
    assert len(set(v['noise_sha'] for v in records))==660
    assert all(len({q['noise_sha'] for q in records if q['group']==v['group']})==1 for v in records)
    table(X/'generation.csv',records)
    table(log/'cost.csv',time_rows)
    dump(X/'observed.json',dict(n=1200,streams=660,templates=sha(X/'templates.json'),measured=hashes,
        source=sha(X/'observed.py'),generation=sha(X/'generation.csv')))
