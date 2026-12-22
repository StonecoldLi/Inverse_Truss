"""Counterfactual load-direction removal, proposal only. No label or fold access."""
def channel(spec):
    if set(spec)!={'delta_mm','valid','sigma_mm'}:raise ValueError('unapproved field')
    return api['validate'](spec)
def remove(v,u):
    result=v-u*(np.sum(v*u,axis=-2)/np.sum(u*u,axis=0))[...,None,:]
    assert np.max(abs(np.sum(result*u,axis=-2))/np.sum(u*u,axis=0))<1e-10
    return result
def main():
    global api
    api=dict(np=np)
    execute(T/'core.py',api)
    res=[]
    for g in range(25,55):
        with np.load(checked(T/f'cache/{g}.npz'),allow_pickle=False) as x:
            p=int(x['p']);rows0=x['row'];u=x['base'];sigma=x['sigma']
            h=x['rho'];ids=x['ids'];w=x['T'][:,:p]
            assert u.shape==(p,2) and w.shape==(len(h),p,2) and np.isfinite(w).all() and np.all(np.sum(u*u,axis=0)>0)
            labels=['geo10','support','loadplus','loadminus','section','drift','unknown']
            for projected in (False,True):
                a=remove(w,u) if projected else w
                t=(a/(np.sqrt(2)*sigma)).reshape(len(h),-1).copy(order='C')
                norm=np.einsum('ij,ij->i',t,t)
                for label in labels:
                    delta=x['delta'][:,:p] if label=='geo10' else x[label]
                    assert delta.shape==(40,p,2) and np.all(np.isfinite(delta))
                    for key,z in zip(rows0,delta):
                        obs=remove(z,u) if projected else z
                        y=channel(dict(delta_mm=obs,valid=np.ones((p,2),dtype=bool),sigma_mm=sigma))
                        b=t@y;c,d=api['coef'](norm,b,h);length=np.linalg.norm(y)
                        direct=label=='geo10' and not projected
                        rr=np.linalg.norm(y-t*c[:,None],axis=1) if direct else np.sqrt(np.maximum(0,length**2+c*(norm*c-2*b)))
                        v,_=api['rank'](rr,d,length,np.arange(len(h)),ids)
                        res.append(dict(g=g,row=int(key),condition=label,projected=int(projected),
                            **{k:v[k] for k in ['score','tol_ok','top','first','group_n','failed']}))
    assert len(res)==16800
    table('proposals',res)
    out=dict(conditions=7,rows=len(res),sha=dig(D/'tables/proposals.csv'),code=dig(D/'project.py'),core=dig(T/'core.py'),plan=dig(D/'plan.md'))
    dump(D/'tables/submitted.json',out)
    return out
