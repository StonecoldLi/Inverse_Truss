"""Case-wise physical fit. Never read labels or pair groups. T03-B uniform prior, quadrature in coefficient space."""
from scipy.optimize import brentq
rules={}
for n in [16,32,64,128,256]:
    xx,ww=np.polynomial.legendre.leggauss(n);rules[n]=((1+xx)/2,ww/2)
def interval(fun,left,right,mode,den):
    z,w=rules[64]
    def integral(t):
        dx=t*z
        return t*(fun(dx)@w)
    target=np.array([.025,.975])*den+integral(-left)
    def root(v):
        return brentq(lambda s:integral(s)-v,-left,right,xtol=1.e-14,rtol=1.e-14)
    return np.array([root(a) for a in target])+mode
def posterior(a,b,h,first):
    upper=.8/(1-.8*h);m=len(h)
    c=np.clip(np.divide(b,a,where=a>0,out=np.zeros_like(b)),0,upper)
    peak=c*(b-.5*a*c);der=b-a*c
    rad=96/np.maximum(1e-100,np.sqrt(der**2+96*a)+abs(der))
    left=np.minimum(c,rad);right=np.minimum(upper-c,rad)
    def area(order,ix):
        z,w=rules[order];tot=0
        for r in [-left[ix],right[ix]]:
            dc=r[:,None]*z
            u=np.exp(dc*(der[ix,None]-.5*a[ix,None]*dc))/(1+h[ix,None]*(c[ix,None]+dc))**2
            tot=tot+abs(r)*(u@w)
        return tot
    den=area(16,slice(None))
    ix=np.arange(m);maxerr=0.
    for n in (32,64,128):
        val=area(n,ix)
        err=abs(np.log(den[ix]/val));den[ix]=val
        maxerr=max(maxerr,float(np.max(err[err<=1e-7],initial=0)))
        ix=ix[err>1e-7]
        if not len(ix):break
    assert not len(ix) and np.all(den>0)
    prob=expit(logsumexp(peak+np.log(den/.8))-np.log(m))
    lo=hi=''
    if first is not None:
        i=first
        f=lambda z:np.exp(z*(der[i]-.5*a[i]*z))/(1+h[i]*(c[i]+z))**2
        bound=interval(f,left[i],right[i],c[i],den[i])
        lo,hi=bound/(1+h[i]*bound)
        assert 0<=lo<hi<=.8000001
    return prob,lo,hi,maxerr
def rows_out(r,g,j,name,met,cost,dim,ptime,prob=None,used=''):
    pr,lo,hi,err=prob if prob is not None else ['']*4
    return dict(g=g,row=int(j),condition=name,method=met,**r,prob=pr,lo=lo,hi=hi,quad_err=err,prob_ms=ptime,
          dim=dim,valid_modes=used,trigger=0,**cost)
def costs(points,current,health,nload=2,frames=2,hload=None,hframes=None,strain=0,dynamic=0):
    return dict(points=points,current=current,health=health,sensors=points+strain,loads=nload,frames=frames,
        health_loads=nload if hload is None else hload,health_frames=frames if hframes is None else hframes,
        strain_gauges=strain,dynamic_sessions=dynamic)
def conditions(x):
    p=int(x['p']);n=len(x['nodes']);s=x['sigma'];T=x['T'];y=x['delta'];m=len(T)
    def scale(v):return np.sqrt(2)*v
    def emit(name,v,t,sd,cost):
        assert v.ndim==3 and v.shape[1:]==t.shape[1:] and v.shape[2]==len(sd)
        assert sd.min()>0 and np.all(np.isfinite(v)) and np.all(np.isfinite(t))
        return name,(v/scale(sd)).reshape(len(y),-1),np.ascontiguousarray((t/scale(sd)).reshape(m,-1)),cost
    for name,perm in [('geo',np.arange(n)),('rand',x['rand'])]:
        for percent in [1,5,10,25,50,100]:
            count=(n*percent+99)//100;idx=perm[:count]
            yield emit(f'{name}{percent:02d}',y[:,idx],T[:,idx],s,costs(count,count*2,count*2))
    yield emit('budget12',y[:,:12,:1],T[:,:12,:1],s[:1],costs(12,12,12,1,1))
    yield emit('budget6x2',y[:,:6],T[:,:6],s,costs(6,12,12))
    for key in ['repeat','repeat_ind']:
        shared=key=='repeat';sd=s[0]
        cov=sd**2*np.array([[2,int(shared)],[int(shared),2]])
        inv=np.linalg.inv(np.linalg.cholesky(cov))
        assert np.allclose(inv@cov@inv.T,np.eye(2),atol=1e-12)
        v=np.stack([y[:,:6,0],x[key][:,:6]],axis=-1)
        a=np.repeat(T[:,:6,:1],2,axis=2)
        z=v@inv.T;t=a@inv.T
        assert np.allclose(z[:,:,1],(v[:,:,1]-.5*shared*v[:,:,0])/(np.sqrt(1.5 if shared else 2)*sd))
        assert np.allclose(t[:,:,1],(1-.5*shared)*a[:,:,0]/(np.sqrt(1.5 if shared else 2)*sd))
        yield ('repeat_shared' if shared else key),z.reshape(len(y),12),t.reshape(m,12),costs(6,12,6 if shared else 12,1,2,1,1 if shared else 2)
    for label in ['fix01','fix05','fix20','prop01','prop05','prop20','loadplus','loadminus','section','support','drift']:
        sd=x.get(label+'_sd',s)
        if label=='prop05' and (s>.01).all():
            assert np.allclose(sd,s,rtol=1e-12);sd=s
        yield emit(label,x[label],T[:,:p],sd,costs(p,2*p,2*p))
    yield emit('nominal',x['nominal'],T[:,:p],s/np.sqrt(2),costs(p,2*p,0,2,2,0,0))
    def nuisance(v):
        u=x['base'];coef=np.sum(v*u,axis=1)/np.sum(u*u,axis=0)
        out=v-coef[:,None,:]*u
        assert np.max(abs(np.sum(out*u,axis=1))/np.sum(u*u,axis=0))<1e-10
        return out
    yield emit('unknown',nuisance(x['unknown']),nuisance(T[:,:p]),s,costs(p,2*p,2*p))
    v=np.concatenate((y[:,:p]/scale(s),x['strain']/scale(5)),axis=1)
    t=np.concatenate((T[:,:p]/scale(s),x['E']/scale(5)),axis=1)
    yield 'strain',v.reshape(len(y),-1),t.reshape(m,-1),costs(p,4*p,4*p,strain=p)
def cache_load(g):
    meta=obj(f'cache/{g}.json')
    assert meta['sha']==sha(f'cache/{g}.npz')
    return load(f'cache/{g}.npz')
def static(g):
    x=cache_load(g);ids=x['ids'];rho=x['rho'];byid={k:i for i,k in enumerate(ids)}
    out=[];prep=[]
    t=tic()
    for name,obs,T,cost in conditions(x):
        tem=pack(T,rho);a=tem[1];p0=elapsed(t)
        assert len(obs)==40 and T.shape==(len(rho),obs.shape[1])
        prep.append(dict(g=g,condition=name,prep_ms=p0,dim=T.shape[1],sigma_floor=int((x['sigma']==.01).sum()),**cost))
        for j,y in zip(x['row'],obs):
            assert np.isfinite(y).all()
            res,b=fit(y,tem,ids,exact=name in ('geo10','fix01','prop05'))
            for method,r in res.items():
                pr=None;dtp=''
                if name=='unknown':
                    r.update(rate='',amplitudes='')
                elif method=='A0':
                    t=tic();pr=posterior(a,b,rho,byid.get(r['first']));dtp=elapsed(t)
                out.append(rows_out(r,g,j,name,method,cost,len(y),dtp,pr))
        t=tic()
    return out,prep
def predict():
    return execute('pred',static)
def modal():
    local('joint.py')
    return execute('dyn',dynamic)
def execute(folder,fn):
    summary=[]
    for g in graphs:
        path=Path(f'{folder}/{g}.csv')
        if path.with_suffix('.json').exists():
            assert sha(path)==obj(path.with_suffix('.json'))['sha'];continue
        t=tic();v,c=fn(g)
        table(path,v);table(f'{folder}/{g}_prep.csv',c)
        info=dict(g=g,rows=len(v),time=now(),sha=sha(path),cache=sha(f'cache/{g}.npz'),seconds=tic()-t,
            code={k:sha(k) for k in ['core.py','experiment.py','inference.py']+(['joint.py'] if folder=='dyn' else [])})
        if folder=='dyn':info['modes']=sha(f'modal/data/{g}.npz')
        dump(path.with_suffix('.json'),info);summary.append(g);print(g,len(v),round(tic()-t,2),flush=True)
    return summary
