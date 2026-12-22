"""Simulator and one-case policy functions. Executed only through run.py."""
clock=time.perf_counter
policies=['active','random','repeat']
permissions=['independent','shared','restricted']
graphs=[str(g) for g in range(25,55)]
node_weights={}
for k in (16,32,64,128):
    x,w=np.polynomial.legendre.leggauss(k)
    node_weights[k]=((x+1)*.5,w*.5)

def assemble(g):
    t0=clock()
    names,nodes,T,rho,sigma,p=read_cache(g,['ids','nodes','T','rho','sigma','p'])
    p=int(p);m=len(names);n=len(nodes);q=(n+4)//5
    assert len(set(nodes))==n and len(set(names))==m and T.shape==(m,n,2)
    assert np.isfinite(T).all() and (rho>0).all() and (rho<1+1.e-7).all() and rho.shape==(m,)
    assert sigma.shape==(2,) and (sigma>=.01-1.e-15).all() and p==(n+9)//10 and 0<p<q<=n
    matrix=np.ascontiguousarray((T[:,:p,:]/(np.sqrt(2)*sigma)).reshape(m,-1))
    obj0=dict(m=m,p=p,n=n,q=q,names=names,nodes=nodes,rho=rho,sigma=sigma,
              T=T[:,:,0],matrix=matrix,a=np.einsum('ij,ij->i',matrix,matrix))
    return obj0,elapsed(t0)

def prepare():
    rng=np.random.default_rng(4042026)
    output=[]
    for g in graphs:
        row,delta,p,sigma=read_cache(g,['row','delta','p','sigma'])
        p=int(p)
        assert len(row)==len(set(row))==40 and delta.shape[0]==40 and delta.shape[2]==2
        for k in np.argsort(row):
            d=delta[k,:p,:].copy()
            assert d.shape==(p,2) and np.isfinite(d).all()
            output.append(dict(g=g,row=int(row[k]),delta=json.dumps(d.tolist(),separators=(',',':')),valid='1'*(p*2),
                               sigma_C06=sigma[0],sigma_WX=sigma[1],u=rng.random()))
    csvout('initial',output)
    return dict(initial=len(output),seed=4042026)

def raw(r):
    return np.asarray(json.loads(r['delta'])),np.array([float(r['sigma_C06']),float(r['sigma_WX'])]),np.asarray(list(r['valid'])).astype(int)

def observe(x,reading):
    d,sigma,valid=reading
    p=x['p']
    assert (sigma==x['sigma']).all() and d.shape==(p,2) and valid.shape==(2*p,) and (valid==1).all()
    assert np.isfinite(d).all()
    y=(d/(np.sqrt(2)*sigma)).reshape(-1)
    return x['a'],x['matrix']@y,float(y@y)

def proj(x,stats):
    a,b,yy=stats
    h=x['rho']
    limit=.8/(1.-.8*h)
    c=np.divide(b,a,out=np.zeros_like(a),where=a*limit**2>1.e-14)
    nclip=int((c>limit).sum());mx=float((c/limit).max(initial=0))
    c=np.clip(c,0,limit)
    dist2=yy-c*(2.*b-a*c)
    assert dist2.min()>-1.e-7*max(1.,yy)
    r=np.sqrt(np.maximum(dist2,0.))
    val=np.sqrt(yy)
    tol=1.e-7+1.e-10*val
    order=np.argsort(r)
    rs=r[order]
    ends=[];k=0
    while k<min(len(order),3):
        k=int(np.searchsorted(rs,rs[k]+tol,side='right'))
        ends.append(k)
    top=order[:max([0]+[k for k in ends if k<=3])]
    d=np.clip(c[top]/(1.+h[top]*c[top]),0.,.8)
    unique=ends[0]==1
    names=x['names'][top]
    rec=dict(score=float(max(0.,yy-r[order[0]]**2)),group_n=ends[0],tol_ok=int(val-rs[0]>tol),
             top='|'.join(names),first=names[0] if unique else '',amplitudes='|'.join(str(v) for v in d),
             rate=d[0] if unique else '',candidates=len(order),clipped=nclip,uncapped_max=mx,failed=0)
    return rec,top,c[top]

def integrate(x,stats,first):
    """Uniform d in [0,.8], equal prior per rod and healthy:damaged=1:1.
    Independent numerical implementation using the coefficient c, mode-centered."""
    a,b,_=stats
    h=x['rho'];lim=.8/(1.-.8*h)
    center=np.clip(np.divide(b,a,out=np.zeros_like(a),where=a>0),0.,lim)
    peak=center*(b-.5*a*center)
    slope=b-a*center
    radius=96/np.maximum(np.sqrt(slope*slope+96*a)+np.abs(slope),1.e-99)
    left=-np.minimum(center,radius)
    right=np.minimum(lim-center,radius)
    def values(order):
        t,w=node_weights[order]
        total=np.zeros_like(h)
        for length in (left,right):
            z=length[:,None]*t
            density=np.exp(z*(slope[:,None]-.5*z*a[:,None]))/(1.+h[:,None]*(center[:,None]+z))**2
            total+=abs(length)*(density@w)
        return total
    prev=values(16)
    for order in (32,64):
        curr=values(order)
        err=float(np.abs(np.log(prev/curr)).max())
        if err<=1.e-7:break
        prev=curr
    assert err<=1.e-7 and (curr>0).all()
    prob=expit(logsumexp(peak+np.log(curr/.8))-np.log(len(h)))
    out=dict(prob=prob,integral_error=err,order=order,lo='',hi='',interval_error='')
    if first is None:return out
    i=int(first)
    def part(delta,n=order):
        t,w=node_weights[n]
        dc=delta[:,None]*t
        return delta*(np.exp(dc*(slope[i]-.5*a[i]*dc))/(1.+h[i]*(center[i]+dc))**2@w)
    ps=np.array([.025,.975])
    target=ps*curr[i]+part(left[i:i+1])[0]
    lo=np.full(2,left[i]);hi=np.full(2,right[i])
    for _ in range(43):
        mid=(lo+hi)*.5
        pos=part(mid)
        lo,hi=np.where(pos<target,mid,lo),np.where(pos>=target,mid,hi)
    delta=(lo+hi)*.5
    sol=part(np.array([left[i],right[i],*delta]),order*2)
    cdf=(sol[2:]-sol[0])/(sol[1]-sol[0])
    rate=center[i]+delta
    rate=np.clip(rate/(1.+h[i]*rate),0.,.8)
    assert abs(cdf-ps).max()<=1.e-7 and rate[0]<rate[1]
    out.update(lo=rate[0],hi=rate[1],interval_error=float(abs(cdf-ps).max()))
    return out

def decide(x,top,coefs,permission,strategy,u):
    # Action selection receives no candidate readings or metadata.
    p=x['p'];n=x['n'];q=x['q']
    repeat=strategy=='repeat'
    pool_end=q if permission=='restricted' else n
    count=p if repeat else pool_end-p
    shared=repeat and permission!='independent'
    assert count>0 and 0<=u<1
    left=0 if repeat else p
    if strategy=='random':
        return p+int(u*count),count,'',False
    values=x['T'][top,left:left+count]*coefs[:,None]
    span=values.max(axis=0,initial=0.)-values.min(axis=0,initial=0.)
    gain=span/(np.sqrt(6 if shared else 2)*x['sigma'][0])
    best=int(np.argmax(gain))
    return left+best,count,float(gain[best]),shared

def choose():
    initial=table(W/'initial.csv')
    requests=[];base=[];cost=[]
    ntrigger=0
    for g in graphs:
        x,ms=assemble(g)
        for r in (rr for rr in initial if rr['g']==g):
            t0=clock();reading=raw(r);obs=observe(x,reading)
            pred,top,coefs=proj(x,obs)
            trig=int(pred['score']>4. and pred['tol_ok']);ntrigger+=trig
            base_ms=elapsed(t0)
            t=clock()
            prob=integrate(x,obs,top[0] if pred['group_n']==1 else None)
            base.append(dict(g=g,row=r['row'],permission='base',strategy='base',trigger=trig,p=x['p'],n=x['n'],q=x['q'],
                             **pred,**prob,initial_ms=base_ms,choice_ms=0.,refit_ms=0.,ms=base_ms,prob_ms=elapsed(t)))
            for per in permissions:
                for strat in policies:
                    chosen=-1;site='';spread='';count=0;shared=False;choice=0.
                    if trig:
                        t=clock()
                        chosen,count,spread,shared=decide(x,top,coefs,per,strat,float(r['u']))
                        site=x['nodes'][chosen]
                        choice=elapsed(t)
                    requests.append(dict(g=g,row=r['row'],permission=per,strategy=strat,trigger=trig,node=site,
                                    index=chosen,pool=count,z_span=spread,shared=int(shared),choice_ms=choice))
        cost.append(dict(g=g,phase='choose',prep_ms=ms,m=x['m'],n=x['n'],p=x['p'],q=x['q']))
    assert len(base)==1200 and len(requests)==10800
    csvout('starts',base)
    csvout('requests',requests)
    csvout('choices_prep',cost)
    return dict(triggers=ntrigger,requests=len(requests),baseline=len(base),requested_readings=9*ntrigger)

def reveal():
    # Simulator reads only the signed order list, not the prediction table.
    req=table(W/'requests.csv')
    out=[]
    worst=0.
    for g in graphs:
        row,nodes,p,delta,rep,ind=read_cache(g,['row','nodes','p','delta','repeat','repeat_ind'])
        p=int(p);n=len(nodes);q=(n+4)//5
        pos={str(v):i for i,v in enumerate(row)}
        assert rep.shape==ind.shape==(40,p)
        for r in (z for z in req if z['g']==g):
            k=int(r['index']);i=pos[r['row']]
            v=''
            if r['trigger']=='1':
                assert nodes[k]==r['node']
                if r['strategy']=='repeat':
                    assert 0<=k<p
                    v=ind[i,k] if r['permission']=='independent' else rep[i,k]
                else:
                    assert p<=k<(q if r['permission']=='restricted' else n)
                    v=delta[i,k,0]
                assert np.isfinite(v)
                worst=max(worst,abs(v))
            else:assert k==-1 and not r['node']
            out.append(dict(**r,extra_delta=v))
    assert len(out)==len(req)
    csvout('revealed',out)
    return dict(supplied=sum(r['extra_delta']!='' for r in out),max_abs_mm=worst)

def augment(x,reading,stats,k,measured,shared):
    a,b,yy=stats
    new=float(measured)
    hs=x['sigma'][0]
    assert np.isfinite(new)
    if shared:
        assert k<x['p']
        s=np.sqrt(1.5)*hs
        extra=(new-.5*reading[0][k,0])/s
        t=.5*x['T'][:,k]/s
    else:
        extra=new/(np.sqrt(2)*hs)
        t=x['T'][:,k]/(np.sqrt(2)*hs)
    return a+t*t,b+t*extra,yy+extra*extra

def spot(x,reading,k,measured,shared,pred):
    # Independent direct residual norms and 2x2 Cholesky check.
    z=(reading[0]/(np.sqrt(2)*x['sigma'])).ravel()
    sig=x['sigma'][0]
    if shared:
        C=sig**2*np.array([[2.,1.],[1.,2.]])
        L=np.linalg.cholesky(C)
        delta=np.stack([reading[0][k,0],measured])
        add=np.linalg.solve(L,delta)[1]
        col=np.linalg.solve(L,np.repeat(x['T'][:,k][None,:],2,axis=0))[1]
    else:
        add=measured/(np.sqrt(2)*sig);col=x['T'][:,k]/(np.sqrt(2)*sig)
    matrix=np.column_stack((x['matrix'],col))
    y=np.r_[z,add]
    a=(matrix**2).sum(1)
    lim=.8/(1-.8*x['rho'])
    fit=np.clip(np.divide(matrix@y,a,out=np.zeros_like(a),where=a*lim**2>1.e-14),0.,lim)
    r=np.linalg.norm(y-matrix*fit[:,None],axis=1)
    idx=r.argmin()
    score=max(0.,float(y@y)-r[idx]**2)
    assert pred['group_n']!=1 or x['names'][idx]==pred['first']
    assert abs(pred['score']-score)<1.e-7
    return abs(pred['score']-score)

def submit():
    initial=table(W/'initial.csv')
    starts=table(W/'starts.csv')
    lookup={(x['g'],x['row']):x for x in starts}
    req=table(W/'revealed.csv')
    output=starts.copy();count=0;errors=[];checks=[];cost=[]
    for g in graphs:
        x,ms=assemble(g)
        obs={r['row']:raw(r) for r in initial if r['g']==g}
        seen=set()
        for r in (z for z in req if z['g']==g):
            new=lookup[g,r['row']].copy()
            assert new['trigger']==r['trigger']
            new.update(permission=r['permission'],strategy=r['strategy'])
            if r['trigger']=='1':
                reading=obs[r['row']]
                k=int(r['index']);v=float(r['extra_delta']);shared=r['shared']=='1'
                t=clock()
                stats=augment(x,reading,observe(x,reading),k,v,shared)
                pred,top,_=proj(x,stats)
                refit=elapsed(t);t=clock()
                prob=integrate(x,stats,top[0] if pred['group_n']==1 else None)
                new.update(**pred,**prob,refit_ms=refit,choice_ms=r['choice_ms'],prob_ms=elapsed(t),
                           ms=refit+float(new['initial_ms'])+float(r['choice_ms']))
                count+=1
                arm=(r['permission'],r['strategy'])
                if arm not in seen:
                    e=spot(x,reading,k,v,shared,pred)
                    checks.append(dict(g=g,row=r['row'],permission=arm[0],strategy=arm[1],cholesky_shared=int(shared),error=e))
                    errors.append(e);seen.add(arm)
            output.append(new)
        cost.append(dict(g=g,phase='submit',prep_ms=ms,m=x['m'],n=x['n'],p=x['p'],q=x['q']))
    assert len(output)==12000 and count==9*sum(int(r['trigger']) for r in starts)
    csvout('predictions',output)
    csvout('spot',checks)
    csvout('refit_prep',cost)
    return dict(rows=len(output),additional_fits=count,spot=len(checks),max_score_diff=max(errors))
