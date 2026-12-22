"""No case truth, no response-level selection and no access to old predictions."""
fields=('g row method score group_n tol_ok candidates screen prob top first rate amplitudes lo hi ms seed eval_fold '
  'pair_first pair_rates pair_count pair_group clipped uncapped_max prob_ms convergence order interval_error prob_scope '
  'nom_n nom_screen cap_short fallback tail_prob mass_at_k proposal_ms refit_ms remapped amplitude_change screen_groups').split()
def text(values):return '|'.join(str(v) for v in values)
def ids_of(s):return [] if not s else s.split('|')
def graph(g):
    keys='connectivity xyz_m length_m area_m2 E_Pa fixed force member_ids pick T rho sigma base'.split()
    if int(g)<25 and stage=='base':keys+=['alt_T','alt_base','alt_rho']
    with np.load(old('registry/'+g+'.npz'),allow_pickle=False) as x:q={k:x[k] for k in keys}
    with np.load(old('replay/'+g+'.npz'),allow_pickle=False) as p:
        check(v:=dict(p),len(q['pick']),q['sigma'])
    need(np.all(q['rho']<1+1e-7) and np.all(q['rho']>0) and q['member_ids'].dtype.kind=='U',g)
    return q,v
def cache(x):
    # Only two predeclared scales. No statistics computed from case population.
    m=len(x['rho']);views={}
    for s in (x['sigma'],np.full(2,.01)):
        if tuple(s) in views:continue
        t=(x['T']/(np.sqrt(2)*s)).reshape(m,-1)
        s10=t*(.1/(1-.1*x['rho']))[:,None]
        ss=np.einsum('ij,ij->i',t,t)
        views[tuple(s)]=(t,s10,ss)
    return views
def item(v,j,cache):
    d=v['delta_mm'][j]
    scale=np.sqrt(2)*v['sigma_mm'][j]
    z=(d/scale).ravel()
    return z,scale,cache[tuple(v['sigma_mm'][j])]
def decoded(g,j,meth,names,f,screen=None,seed=0,fold=-1):
    q=dict(g=g,row=j,method=meth,score=float(f['score']),group_n=int(f['group']),
        tol_ok=int(f['gap']>1.e-7+1.e-10*f['d0']),candidates=len(names) if screen is None else len(screen),
        screen='' if screen is None else text(names[screen]),seed=seed,eval_fold=fold)
    valid=f['top']>=0
    idx=f['top'][valid];rates=f['d'][valid]
    q.update(top=text(names[idx]),amplitudes=text(rates),first=names[idx[0]] if q['group_n']==1 else '',
             rate=rates[0] if q['group_n']==1 else '')
    need(len(np.unique(idx))==len(idx)<=3 and np.all((rates>=0)&(rates<=.8)) and np.isfinite(q['score']),q)
    return q
def project_info(x,y,tem,indices):
    t,s10,ss=tem
    rho=x['rho'];a=t[indices];s=ss[indices]
    b=a@y
    h=rho[indices]
    bound=.8/(1-.8*h)
    uncapped=np.divide(b,s,out=np.zeros_like(s),where=s*bound**2>1.e-14)
    clip=dict(clipped=int(np.sum(uncapped>bound)),uncapped_max=float(np.max(uncapped/bound,initial=0.)))
    c=np.clip(uncapped,0,bound)
    d=np.clip(c/(1+h*c),0.,.8)
    r=np.linalg.norm(y-a*c[:,None],axis=1)
    fitted=rank(r,d,np.linalg.norm(y),indices)
    return fitted,clip
def single(g,j,meth,x,y,tem,idx=None,seed=0,fold=-1,nom_ms=0.):
    rho=x['rho'];m=len(rho);names=x['member_ids'];t=tem[0]
    start=clock()
    sl=np.arange(m) if idx is None else idx
    fit,clip=project_info(x,y,tem,sl)
    q=decoded(g,j,meth,names,fit,idx,seed,fold)
    q.update(clip)
    q.update(proposal_ms=nom_ms,refit_ms=elapsed(start))
    q.update(ms=nom_ms+q['refit_ms'])
    return q,fit
def integrated(q,fit,x,y,tem,idx=None):
    # Top index is a physical bar index. Map it to the requested shortlist.
    i=fit['top'][0] if fit['group']==1 else None
    m=len(x['rho'])
    if idx is not None and i is not None:i=int(np.flatnonzero(idx==i)[0])
    sl=slice(None) if idx is None else idx
    v,marg=marginal(tem[0][sl],x['rho'][sl],y,i,m)
    q.update(**marg,prob_scope='all' if idx is None else 'conditional')
    return v
def simple(g,j,x,y,tem):
    start=clock()
    z=np.linalg.norm(y)
    names=x['member_ids'];r=np.linalg.norm(y-tem[1],axis=1)
    order,e=complete(r,10,1.e-7+1.e-10*z)
    take=lambda cap:order[:max([0]+[k for k in e if k<=cap])]
    idx=take(10)
    f=rank(r,np.full(len(r),.1),z,np.arange(len(r)))
    q=decoded(g,j,'Simple',names,f)
    q.update(ms=elapsed(start),screen_groups=text(k for k in e if k<=10))
    return q,idx
def a1(g,j,x,v):
    start=clock()
    names=x['member_ids']
    f=fit1(x,v['delta_mm'][j:j+1],v['sigma_mm'][j])
    gap=np.sqrt(f['health_loss'][0])-np.sqrt(f['damage_loss'][0])
    d0=np.linalg.norm(v['delta_mm'][j]/(np.sqrt(2)*v['sigma_mm'][j]))
    q=decoded(g,j,'A1',names,dict(score=f['score'][0],d0=d0,gap=gap,group=f['group'][0],top=f['top'][0],d=f['d'][0]))
    q.update(ms=elapsed(start))
    return q
def base():
    out=[];cost=[];peak=0.;qerr=0.;p10=0;proof=0
    for g in graphs:
        start=clock()
        x,v=graph(g)
        read_ms=elapsed(start)
        start=clock()
        views=cache(x)
        cache_ms=elapsed(start)
        n=len(v['delta_mm']);m=len(x['rho'])
        allv=np.empty((n,m),dtype=float)
        start=clock()
        for j in range(n):
            y,sc,tem=item(v,j,views)
            p,f=single(g,j,'A0',x,y,tem)
            allv[j]=integrated(p,f,x,y,tem)
            s,idx=simple(g,j,x,y,tem)
            a,h=single(g,j,'P10',x,y,tem,idx,nom_ms=s['ms'])
            integrated(a,h,x,y,tem,idx)
            a.update(tail_prob=loss_tail(allv[j],idx))
            out.extend([p,s,a])
            peak=max(peak,p['convergence'],a['convergence'])
            qerr=max(qerr,p['interval_error'] or 0.,a['interval_error'] or 0.)
            if int(g)<25:out.append(a1(g,j,x,v))
            p10+=len(idx)
            if f['group']==1 and f['top'][0] in idx:
                need(p['first']==a['first'] and abs(p['score']-a['score'])<=1e-6,'P10 truncation')
                proof+=1
        cost.append(dict(g=g,rows=n,rods=m,prep_read_ms=read_ms,scale_template_ms=cache_ms,
                         compute_ms=elapsed(start),evidence_cells=m*n,a1_profiles=n*m*78 if int(g)<25 else 0))
        b=io.BytesIO();np.save(b,allv,allow_pickle=False);bind('evidence/'+g+'.npy',b.getvalue())
        print('base',g,round(cost[-1]['compute_ms']/1000,2),flush=True)
    need(len(out)==6211*3+3775,'base count')
    table('cost_base.csv',cost)
    table('base.csv',out,fields)
    return dict(records=len(out),integrated=sum(q['evidence_cells'] for q in cost),p10=p10,checks=proof,
        max_log_error=peak,max_CDF_error=qerr)
