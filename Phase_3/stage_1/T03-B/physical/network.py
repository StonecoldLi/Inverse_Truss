"""Read only frozen B nominations. Dynamic diagnostics and equal-budget joint fits."""
def proposal_net(r,lookup):
    tic=clock()
    ids=np.array([lookup[k] for k in ids_of(r['order50'])],int)
    cumulative=np.array([float(k) for k in ids_of(r['mass50'])])
    k10=int(r['k10'])
    ends=set([0]+[int(k) for k in ids_of(r['ends10'])])
    need(len(ids)==len(cumulative)<=50 and len(set(ids))==len(ids) and np.all(np.diff(cumulative)>=-1.e-7)
        and (len(ids)==0 or 0<=cumulative[0]<=cumulative[-1]<=1+1.e-5),'B proposal')
    need(max(ends)==k10 and k10<=min(10,len(ids)),r)
    for target in (95,99):
        k=int(r['k'+str(target)])
        need(0<=k<=len(ids) and ((k and cumulative[k-1]>=target/100-1.e-6)
            or (k==0 and (not len(ids) or cumulative[-1]<target/100+1.e-6))),('complete target groups',r))
    return ids,cumulative,ends,float(r['ms'])+elapsed(tic)
def joint_fit(g,j,meth,x,y,tem,idx,seed,fold,nom_ms,mat,sc):
    q,_=single(g,j,meth,x,y,tem,idx,seed,fold,nom_ms)
    tic=clock()
    names=x['member_ids']
    k=len(idx)
    q.update(pair_count=k*(k-1)//2,pair_group=0)
    if k>=2:
        ab=idx[np.column_stack(np.triu_indices(k,1))]
        res,rates=joint(y,combine(x,mat,ab,sc))
        need(len(res)==q['pair_count'] and np.isfinite(res).all() and np.isfinite(rates).all(),'pair solve')
        tol=TOL+1.e-10*np.linalg.norm(y)
        tied=res<=res.min()+tol
        gain=y@y-res.min()**2-np.log(len(y))-2*np.log(k)
        if gain>q['score'] and np.all(rates[tied]>1.e-8):
            best=np.flatnonzero(tied)
            union=np.unique(ab[best])
            count=len(best)
            q.update(group_n=(1 if count==1 else min(3,count)) if len(union)<=3 else 4,
                pair_group=count,top='',amplitudes='',score=gain,tol_ok=1,first='',rate='')
            if count==1:
                h=best[0]
                # Store the unique unordered pair in the numerical order used in fitting.
                q.update(top=text(names[ab[h]]),amplitudes=text(rates[h]),
                         pair_first=text(names[ab[h]]),pair_rates=text(rates[h]))
            elif len(union)<=3:
                # Localization set only. No inferential amplitude when the pair is ambiguous.
                q.update(top=text(names[union]))
    q['refit_ms']+=elapsed(tic)
    q['ms']=nom_ms+q['refit_ms']
    return q
def retention(q,proposal):
    first=proposal['first']
    if first and q['first']:
        q.update(remapped=int(first!=q['first']))
        if q['first']==first:q.update(amplitude_change=float(q['rate'])-float(proposal['rate']))
def dynamic(a,r,ids,cumulative,ends,reference,x,nom_ms,seed,fold,method):
    tic=clock()
    k=int(r['k'+method[1:]])
    cut=k or len(ids)
    h=ids[:cut]
    mass=cumulative[cut-1] if cut else 0.
    # B is explicitly uncalibrated. Fall back to full solution even when enough mass is nominally reached.
    # Use the cached solution keyed by identical row, geometry and noise. Charge full A0 solve per case.
    q=dict(a)
    q.update(method=method,seed=seed,eval_fold=fold,nom_n=cut,nom_screen=text(x['member_ids'][h]),
             fallback=1,cap_short=int(k==0),mass_at_k=mass)
    q.update(proposal_ms=nom_ms+elapsed(tic))
    q['ms']=q['proposal_ms']+float(q['refit_ms'])
    q.update(tail_prob=loss_tail(reference,h))
    retention(q,r)
    return q
def net():
    seed=int(stage)
    req=read(B/'requests.csv')
    pin(B/'requests.csv')
    inputs=read(frozen(B/'nn'/(stage+'_B.csv')))
    get=lambda q:(q['g'],int(q['row']),int(q['eval_fold']))
    need(len(req)==len(set(map(get,req)))==len(inputs) and set(map(get,inputs))==set(map(get,req)),'B submission keys')
    need(all(q['method']=='B' and int(q['seed'])==seed for q in inputs),'B label')
    ref={(q['g'],int(q['row']),q['method']):q for q in read(frozen('base.csv')) if q['method'] in ('A0','P10','Simple')}
    records=[];cost=[];covered=0;agreed=0;tot_pairs=0
    for g in graphs:
        tic=clock()
        x,v=graph(g)
        names=x['member_ids'];m=len(names)
        idx={q:i for i,q in enumerate(names)}
        need(len(idx)==m,'ambiguous member ID')
        views=cache(x)
        log_values=np.load(frozen('evidence/'+g+'.npy'),allow_pickle=False)
        need(log_values.shape==(len(v['delta_mm']),m),'evidence index')
        prep_ms=elapsed(tic)
        tic=clock()
        mat,direct=assemble(x)
        couple_ms=elapsed(tic)
        # Geometry-only choice, no truth labels or new cases.
        check_pair=np.array([[0,m-1]],dtype=int)
        z=combine(x,mat,check_pair,np.ones(2))
        test=predict(z,.10/(1-.10*z[4]),.25/(1-.25*z[5]))
        err=np.max(abs(test[0]-direct(0,m-1,.10,.25).ravel()))
        need(err<1.e-7,('joint direct check',g,err))
        joint_check_ms=elapsed(tic)-couple_ms
        tic=clock()
        seen=joint_n=small=empty=0
        for r in inputs:
            if r['g']!=g:continue
            _,j,fold=get(r)
            seen+=1
            y,sc,tem=item(v,j,views)
            a,p,s=[ref[g,j,k] for k in ('A0','P10','Simple')]
            ids,cum,ends,bms=proposal_net(r,idx)
            top10=ids[:int(r['k10'])]
            h,f=single(g,j,'C10',x,y,tem,top10,seed,fold,bms)
            integrated(h,f,x,y,tem,top10)
            h.update(tail_prob=loss_tail(log_values[j],top10),nom_n=len(top10),nom_screen=h['screen'],
                     fallback=0,mass_at_k=cum[len(top10)-1] if len(top10) else 0.)
            retention(h,r)
            need(float(a['score'])+1e-6>=h['score'],'residual dominance')
            if a['first'] and idx[a['first']] in top10:
                covered+=1
                need(h['first']==a['first'] and abs(h['score']-float(a['score']))<1.e-6,'C10 truncation')
                agreed+=1
            records.append(h)
            for meth in ('C95','C99'):
                records.append(dynamic(a,r,ids,cum,ends,log_values[j],x,bms,seed,fold,meth))
            t=clock()
            common=max(ends & ({0}|{int(k) for k in ids_of(s['screen_groups'])}))
            pidx=np.array([idx[k] for k in ids_of(p['screen'])[:common]],int)
            bidx=ids[:common]
            need(len(pidx)==len(bidx)==common,'paired budget')
            extra_ms=elapsed(t)
            p_p=joint_fit(g,j,'PairP',x,y,tem,pidx,seed,fold,float(s['ms'])+extra_ms,mat,sc)
            p_c=joint_fit(g,j,'PairC',x,y,tem,bidx,seed,fold,bms+extra_ms,mat,sc)
            need(p_p['pair_count']==p_c['pair_count']==common*(common-1)//2,'pair count')
            records.extend((p_p,p_c))
            joint_n+=p_p['pair_count']
            small+=int(common<10);empty+=int(common<2)
        cost.append(dict(g=g,rows=seen,rods=m,prep_ms=prep_ms,couple_ms=couple_ms,check_ms=joint_check_ms,
                         joint_max_mm=err,compute_ms=elapsed(tic),pairs_per_arm=joint_n,under10=small,empty=empty))
        tot_pairs+=joint_n
        del mat,direct,log_values
        print(stage,g,seen,joint_n,round(cost[-1]['compute_ms']/1000,2),flush=True)
    need(len(records)==5*len(req),'candidate count')
    table('cost_'+stage+'.csv',cost)
    table(stage+'.csv',records,fields)
    return dict(seed=seed,records=len(records),requests=len(req),C10_covers_A0=covered,C10_agrees=agreed,
                max_pair_mm=max(q['joint_max_mm'] for q in cost),pairs_per_arm=tot_pairs)
