"""T04-B fixed probability map, decision rule and one-fold fit. No truth in predict_one."""
FIELDS='score group_n tol_ok top first failed candidates logit_d logit_in'.split()
def fit_one(batch,xcol,ycol):
    usable=[r for r in batch if r[xcol]!='']
    x=np.array([float(r[xcol]) for r in usable])
    y=np.array([float(r[ycol]) for r in usable])
    assert np.isfinite(x).all() and set(y)<={0,1}
    ident=np.array([1.,0.])
    def objective(ab):
        z=ab[0]*x+ab[1]
        diff=expit(z)-y
        reg=ab-ident
        return np.logaddexp(0,(1-2*y)*z).sum()+reg@reg/2,np.array([diff@x,diff.sum()])+reg
    sol=minimize(objective,ident,jac=True,method='L-BFGS-B',bounds=[(0,None),(None,None)],
                 options=dict(ftol=1e-14,gtol=1e-9,maxiter=1000,maxls=100))
    a,b=map(float,sol.x)
    grad=sol.jac.copy()
    if a==0:grad[0]=min(grad[0],0.)
    kkt=float(np.max(abs(grad)))
    assert sol.success and a>=0 and kkt<1e-5,(sol,kkt)
    return dict(a=a,b=b,n=len(x),events=int(y.sum()),fixed=len(batch)-len(x),
                objective=float(sol.fun),identity=float(objective(ident)[0]),kkt=kkt,steps=int(sol.nit))
def mapped(coef,x):
    return coef['a']*x+coef['b'] if np.isfinite(x) else x
def learn(batch):
    d=[r for r in batch if r['target']=='1']
    assert len(d)==120 and len(batch)==240
    p=fit_one(batch,'logit_d','target')
    q=fit_one(d,'logit_in','in_list')
    support=sorted(float(expit(mapped(q,float(r['logit_in'] or r['boundary'])))) for r in d)
    return dict(p=p,q=q,q_cut=support[5],q_rank=6,below=sum(x<support[5] for x in support))
def decision(row,cut,q,limit):
    fail=bool(int(row['failed']))
    above=float(row['score'])>cut
    alarm=not fail and above and bool(int(row['tol_ok']))
    size=int(row['group_n'])
    abstain=not fail and (size==0 or (alarm and (size>3 or not row['top'])))
    low=alarm and q<limit
    refuse=abstain or low
    show=alarm and not refuse
    issued=show and size==1 and bool(row['first'])
    return dict(cut=cut,above=int(above),alarm=int(alarm),structural=int(abstain),low=int(low),refusal=int(refuse),
                emit=int(show),issued=int(issued),final_top=row['top'] if show else '',final_first=row['first'] if issued else '')
def features(r):return {k:r[k] for k in FIELDS}
def predict_one(row,m,matched_cut):
    if type(row)!=dict or set(row)!=set(FIELDS):raise ValueError('illegal feature set')
    ld=float(row['logit_d'])
    n=int(row['candidates'])
    ls=row['top'].split('|') if row['top'] else []
    if (len(ls)>min(3,n) or n<=0 or len(set(ls))!=len(ls) or (row['first'] and row['first'] not in ls)
        or int(row['group_n'])<0 or int(row['tol_ok']) not in (0,1) or int(row['failed']) not in (0,1)
        or not np.isfinite([ld,float(row['score'])]).all()):raise ValueError('invalid prediction')
    if not ls:li=-np.inf
    elif len(ls)==n:li=np.inf
    else:
        li=float(row['logit_in'])
        if not np.isfinite(li):raise ValueError('invalid odds')
    z=dict(trigger=0,actions=0,extra_reads=0,q_cut=m['q_cut'])
    for name,x,y in (('raw_',ld,li),('cal_',mapped(m['p'],ld),mapped(m['q'],li))):
        p=float(expit(x))
        q=float(expit(y))
        outside=float(expit(-y))
        vals=dict(logit_d=x,logit_in=y,d=p,search_in=p,search_joint_out=0.,search_out_given_d=0.,
                  joint_in=p*q,joint_out=p*outside,out_given_d=outside,restricted=float(expit(x+log_expit(y))))
        vals['in']=q
        z.update({name+k:v for k,v in vals.items()})
    z.update(decision(row,m['cuts']['geo10'],q,m['q_cut']))
    z.update({'matched_'+k:v for k,v in decision(row,matched_cut,q,m['q_cut']).items()})
    return z
