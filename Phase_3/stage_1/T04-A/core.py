def validate(obs):
    assert set(obs)=={'delta_mm','valid','sigma_mm'}
    y,w,s=(obs[k] for k in ['delta_mm','valid','sigma_mm'])
    assert y.dtype==np.float64 and y.ndim==2 and y.size and y.shape==w.shape and w.dtype==bool and w.all()
    assert s.shape==(y.shape[1],) and s.dtype==np.float64 and np.min(s)>0 and np.isfinite(s).all() and np.isfinite(y).all()
    return (y/(np.sqrt(2)*s)).ravel()
def namesof(items):return '|'.join(map(str,items))
def rank(r,d,z,idx,ids):
    order=np.argsort(r);values=r[order];ends=[0];tol=1e-7+1e-10*z
    while ends[-1]<min(len(r),10):
        ends.append(int(np.searchsorted(values,values[ends[-1]]+tol,side='right')))
    def take(cap):return order[:max(i for i in ends if i<=cap)]
    group=ends[1] if len(order) else 0
    selected=take(3);top=ids[idx[selected]];dd=d[selected]
    best=values[0] if len(order) else z
    return dict(score=float(max(z*z-best**2,0.)),group_n=group,tol_ok=int(z-best>tol),
        top=namesof(top),amplitudes=namesof(dd),first=top[0] if group==1 else '',rate=float(dd[0]) if group==1 else '',
        candidates=len(r),screen=namesof(ids[idx]) if len(idx)<len(ids) else '',failed=0),take(10)
def coef(a,b,h):
    cap=.8/(1-.8*h)
    u=np.divide(b,a,where=a*cap**2>1e-14,out=np.zeros_like(b))
    c=u.clip(0,cap)
    return c,(c/(1+h*c)).clip(0,.8)
def pack(T,h):
    return (T,np.einsum('ij,ij->i',T,T),h,np.arange(len(h)))
def fit(y,tem,ids,exact=False):
    T,a,h,idx=tem
    t=tic();z=np.linalg.norm(y)
    b=T@y;c,d=coef(a,b,h)
    r=np.linalg.norm(y-T*c[:,None],axis=1) if exact else np.sqrt(np.maximum(0,z*z+c*(a*c-2*b)))
    out,_=rank(r,d,z,idx,ids)
    out['ms']=elapsed(t)
    t=tic();cf=.1/(1-.1*h)
    rr=np.linalg.norm(y-T*cf[:,None],axis=1) if exact else np.sqrt(np.maximum(0,z*z+cf*(a*cf-2*b)))
    simple,k=rank(rr,np.full(len(idx),.1),z,idx,ids)
    simple['ms']=elapsed(t)
    t=tic();b1=T[k]@y;c1,d1=coef(a[k],b1,h[k])
    p,_=rank(np.linalg.norm(y-T[k]*c1[:,None],axis=1),d1,z,k,ids)
    p['ms']=simple['ms']+elapsed(t)
    return {'A0':out,'Simple':simple,'P10':p},b
def replay():
    out=[]
    for g in graphs:
        x=load(A/f'registry/{g}.npz');o=load(A/f'replay/{g}.npz')
        assert set(o)=={'delta_mm','valid','sigma_mm'}
        m=len(x['rho']);p=len(x['pick'])
        views={}
        for j in range(len(o['valid'])):
            obs={k:v[j] for k,v in o.items()}
            y=validate(obs);s=obs['sigma_mm']
            assert len(y)==2*p and (np.array_equal(s,x['sigma']) or np.all(s==.01))
            if tuple(s) not in views:views[tuple(s)]=pack((x['T']/(np.sqrt(2)*s)).reshape(m,-1),x['rho'])
            result,_=fit(y,views[tuple(s)],x['member_ids'],True)
            for method,r in result.items():out.append(dict(g=g,row=j,method=method,**r))
    table('replay.csv',out)
    dump('submitted.json',dict(n=len(out),sha=sha('replay.csv'),code=sha('core.py'),time=now()))
    return obj('submitted.json')
