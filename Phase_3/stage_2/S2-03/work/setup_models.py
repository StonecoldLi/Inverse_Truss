def registry(i):
    return sources.read_registry(src(R,f'registry/{i}.npz'))
def configlist():
    for noise in ['main']+rules['precision']:
        for arm in rules['base']:
            if noise=='main' or arm!='geo':yield 10,arm,noise
    for r in rules['rates'][1:]:
        for arm in rules['rates_only']:yield r,arm,'main'
def get_design(i):
    stage='pilot' if i in (35,44,53) else 'design'
    v=arrays(get(stage,i,'operator.npz'))
    layouts={tuple([int(k.split('_')[0]),k.split('_')[1]]):value for k,value in v.items() if '_' in k}
    return v['G'],v['N'],v['mu'],v['sigma'],layouts,obj(get(stage,i,'stats.json'))
def noise_value(name,f,Sd):
    if name=='main':return Sd
    if name=='mid':return np.sqrt(Sd*.01)
    if name=='fixed':return np.full_like(Sd,.01)
    assert name=='equal'
    return np.broadcast_to(Sd[f%3==2][0],Sd.shape)
def bundle(i,x,G0,N,mu,sd,lays):
    seen={}
    info=[]
    free=x['free']
    for rate,arm,noise in configlist():
        if (rate,arm) not in lays:continue
        raw=lays[rate,arm]
        idx=np.sort(raw)
        sigma=noise_value(noise,free,sd)[idx]
        name=cfg(rate,arm,noise)
        signature=hashlib.sha256(idx.astype('<i8').tobytes()+sigma.astype('<f8').tobytes()).hexdigest()
        if signature not in seen:seen[signature]=(name,raw if arm=='geo' else idx)
        ref,channels=seen[signature]
        info.append(dict(cfg=name,rate=rate,arm=arm,noise=noise,ref=ref,signature=signature,
                         slots=channels,order=raw,sigma=noise_value(noise,free,sd)[channels]))
    return info
def make_spec(i,x,G0,N,mu,r):
    if r['arm']=='geo':
        m=sources.spec(x,split[i]['family'],'main')
        m['cov']=m['cov'].diagonal().copy()
        return m,'main'
    idx=r['slots']
    n=2*len(idx)
    D=np.zeros((n,2))
    D[::2,0],D[1::2,1]=mu[idx].T
    free=x['free']
    dof=free[idx]
    labels=tuple(str(x['node_ids'][k//3])+'/'+ 'XYZ'[k%3]+'/'+l for k in dof for l in ('C06','W+X'))
    T=(G0[:,idx,None]*N[:,None,:]).reshape(len(N),n)
    return dict(profile='declared',ids=tuple(map(str,x['member_ids'])),channels=labels,family=split[i]['family'],
            loads=('C06','W+X'),T=np.ascontiguousarray(T),rho=x['rho'],directions=D,cov=2*r['sigma'].ravel()**2,
            reference='paired',support=hashlib.sha256(free.astype('<i8').tobytes()).hexdigest(),
            linear_axial=True,validated=True),'declared'
