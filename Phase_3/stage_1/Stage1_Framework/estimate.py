"""Development comparison. estimate_one takes only a nominal dictionary and one anonymous observation."""
def projection(v,u):
    den=np.sum(u*u,axis=0)
    assert np.min(den)>0
    a=np.sum(v*u,axis=-2)/den
    return v-u*np.expand_dims(a,axis=-2)
def enrich(g,x):
    with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
        for k in ['base','E','fix01_sd']:x[k]=f[k]
    assert np.array_equal(x['fix01_sd'],np.array([.01,.01]))
    these=[v for v in gauges if v['g']==g]
    assert [int(v['rank']) for v in these]==list(range(1,int(x['p'])+1))
    assert all(float(v['sd_microstrain'])==5. and v['member'] in x['ids'] for v in these)
    x['gauges']=tuple('axial/'+v['member']+'/'+v['start']+'/'+v['end'] for v in these)
    return x
def extra(x,name):
    # Raw load deviations use the same unadjusted design; projected models are
    # applied identically without knowledge of the simulated size or direction.
    return x['sigma'] if name!='fix01' else x['fix01_sd']
def designs(x,order):
    p=int(x['p']);n=len(x['nodes'])
    for name,idx in nesting(order,n):yield name,idx,'delta',False
    for name,label,pr in [('fix01','fix01',False),('strain','strain',False),('loadplus','loadplus',False),
        ('loadminus','loadminus',False),('opp','unknown',False),('projbase','delta',True),
        ('projplus','loadplus',True),('projminus','loadminus',True),('projopp','unknown',True)]:
        yield name,np.arange(p),label,pr

def nominal_view(x,name,idx,proj):
    s=extra(x,name)
    m=len(x['rho'])
    assert len(set(map(int,idx)))==len(idx)
    t=x['T'][:,idx,:]
    if proj:t=projection(t,x['base'])
    scale=np.tile(s,(len(idx),1))
    if name=='strain':
        t=np.concatenate((t,x['E']),axis=1)
        scale=np.vstack((scale,np.full(scale.shape,5.)))
    assert scale.min()>0 and np.all(np.isfinite(t))
    U=np.ascontiguousarray((t/(math.sqrt(2)*scale)).reshape(m,-1))
    a=np.einsum('ij,ij->i',U,U)
    role=class_prior(x['role'])
    h=x['rho']
    ds=np.array([.1,.25,.5,.8])[:,None]
    c=ds/(1-ds*h[None,:])
    return dict(ids=x['ids'],scale=scale,U=U,a=a,h=h,cap=.8/(1-.8*h),
                amps=ds,c=c,cost=.5*c*c*a[None,:],logclass=np.log(role),uniform=-math.log(m),
                nloc=len(idx),projection=x['base'] if proj else None,
                physical_ids=tuple(x['nodes'][idx])+(x['gauges'] if name=='strain' else ()))

def observations(g):
    # Adapter for pre-generated paired readings. No ingestion of member labels, loads differences or truth.
    with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
        return {k:f[k] for k in ('row','delta','fix01','strain','loadplus','loadminus','unknown')}
def sample(full,j,idx,label,tem):
    if label=='delta':v=full['delta'][j,idx,:]
    elif label=='strain':v=np.vstack((full['delta'][j,idx,:],full['strain'][j]))
    else:v=full[label][j]
    return dict(delta=v,sd=tem['scale'].copy(),valid=np.ones_like(v,dtype=bool),nodes=tem['physical_ids'],loads=('C06','WX'))
def pack(tem,obs):
    if not isinstance(obs,dict) or set(obs)!={'delta','sd','valid','nodes','loads'}:raise ValueError('unexpected keys')
    x,s,w=[obs[k] for k in ('delta','sd','valid')]
    if not all(isinstance(z,np.ndarray) for z in (x,s,w)):raise ValueError('array required')
    if x.dtype!=np.float64 or s.dtype!=np.float64 or w.dtype!=bool or x.shape!=s.shape or w.shape!=s.shape:raise ValueError('schema')
    if not np.array_equal(s,tem['scale']) or not w.all() or not np.isfinite(x).all():raise ValueError('invalid measurements')
    if obs['nodes']!=tem['physical_ids'] or obs['loads']!=('C06','WX'):raise ValueError('alignment')
    if tem['projection'] is not None:x=projection(x,tem['projection'])
    return (x/(math.sqrt(2)*s)).ravel()

def shortlist(loss,tol):
    # All complete tie groups that fit in 3. A tie for third can shorten the list.
    order=np.argsort(loss,kind='stable')
    ranked=loss[order]
    b=0;group=0
    while b<3:
        end=int(np.searchsorted(ranked,ranked[b]+tol,side='right'))
        if b==0:group=end
        if end>3:break
        b=end
    return order[:b],group,order[:3]
def candidate(tem,score,ok,top,nfirst,est):
    assert len(top)<=3 and len(top)==len(est) and np.isfinite(score)
    return dict(score=float(score),tol_ok=int(ok),group_n=nfirst,top='|'.join(tem['ids'][top]),
        amplitudes='|'.join(map(str,est)),first=tem['ids'][top[0]] if nfirst==1 else '',
        rate=est[0] if nfirst==1 else '',failed=0)
def continuous(tem,b,y,z,exact):
    a=tem['a'];h=tem['h'];cap=tem['cap']
    w=np.divide(b,a,where=a*cap**2>1.e-14,out=np.zeros_like(b)).clip(0,cap)
    r=np.linalg.norm(y-tem['U']*w[:,None],axis=1) if exact else np.sqrt(np.maximum(0,z*z+w*(a*w-2*b)))
    tol=1e-7+1.e-10*z
    top,num,s=shortlist(r,tol)
    d=(w[top]/(1+h[top]*w[top])).clip(0,.8)
    return candidate(tem,max(0.,z*z-r[s[0]]**2),z-r[s[0]]>tol,top,num,d)
def masses(tem,b,label):
    k=4 if label=='Class4' else 2
    logL=tem['c'][:k]*b-tem['cost'][:k]
    if k==2:mix=np.logaddexp(logL[0],logL[1])
    else:mix=np.logaddexp.reduce(logL,axis=0)
    values=mix-math.log(k)+(tem['uniform'] if label=='Mass2' else tem['logclass'])
    tol=1e-10+1.e-12*abs(values.max())
    top,n,s=shortlist(-values,tol)
    # LR for the "alarmed AND one of <=3 rods is right" event under this prior.
    # Retain a finite score for over-budget ties, with refusal in the separate output step.
    logscore=np.logaddexp.reduce(values[s])
    est=(np.exp(logL[:,top]-mix[None,top])*tem['amps'][:k]).sum(axis=0)
    return candidate(tem,logscore,True,top,n,est)
def estimate_one(tem,obs,exact=False):
    t=tms()
    y=pack(tem,obs)
    b=tem['U']@y
    z=np.linalg.norm(y)
    common=tms()-t
    out={};cost={}
    for method in methods:
        t=tms()
        out[method]=continuous(tem,b,y,z,exact) if method=='A0' else masses(tem,b,method)
        cost[method]=common+tms()-t
    return out,cost
def do_predict():
    orders=positions()
    proposals=[];timing=[];prep=[];total=0
    for g in graphs:
        t=tms()
        x=enrich(g,nominal(g));full=observations(g)
        assert len(full['row'])==len(set(full['row']))==40
        load=tms()-t
        for name,idx,label,proj in designs(x,orders[g]):
            t=tms()
            tem=nominal_view(x,name,idx,proj)
            prep.append(dict(g=g,condition=name,load_ms=load,view_ms=tms()-t))
            for j,row in enumerate(full['row']):
                obs=sample(full,j,idx,label,tem)
                pred,ms=estimate_one(tem,obs,name in ('geo10','fix01'))
                for meth,v in pred.items():
                    last=dict(g=g,row=row,condition=name,method=meth)
                    proposals.append(dict(**last,n_candidates=len(x['ids']),points=len(idx),current=obs['delta'].size,baseline=obs['delta'].size,**v))
                    timing.append(dict(**last,ms=ms[meth]))
            del tem
        del full,x
        if int(g)%5==4:print('finished',g,len(proposals),flush=True)
    assert len(proposals)==30*40*27*4
    table(R/'proposal.csv',proposals)
    table(log/'timing.csv',timing)
    table(log/'preparation.csv',prep)
    inputs={n:sha(R/n) for n in ['plan.md','config.json','layout.py','placement.csv','layout.json','split.csv','estimate.py']}
    dump(R/'submitted.json',dict(inputs=inputs,rows=len(proposals),sha256=sha(R/'proposal.csv')))
