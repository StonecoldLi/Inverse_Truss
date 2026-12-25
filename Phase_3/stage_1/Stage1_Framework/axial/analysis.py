"""All labels, nearest-member alternatives and scoring isolated here."""
def info_diagnostics(t,filing):
    stat=[];diag=[];diag_summary=[];caps=[];totals=defaultdict(list)
    prior=[];dev=[]
    u=positions()
    layout=defaultdict(lambda:defaultdict(list))
    for v in rows(X/'stations.csv'):layout[v['g']][v['condition']].append(v)
    for g in graphs:
        fpath=X/'distances'/f'{g}.npz';tpl=X/'templates'/f'{g}.npz'
        assert sha(fpath)==filing['distances'][g] and sha(tpl)==filing['templates'][g]
        with np.load(fpath,allow_pickle=False) as f:d={k:f[k] for k in f.files}
        with np.load(tpl,allow_pickle=False) as f:
            Q,N,U,role,rho,ids=[f[k] for k in ('Q','N','U','role','rho','ids')]
        prior.extend(class_prior(role)/30)
        targets=[v for v in t.values() if v['scope']=='primary' and v['g']==g]
        target_ids=set(r['member'] for r in targets)
        dev.extend([1/180 if v in target_ids else 0. for v in ids])
        for k,D in d.items():totals[k].append(D)
        for k in ['axFull','bothFull']:
            stat.append(dict(g=g,condition=k,points=len(ids)+(int(split[g]['free_z']) if k=='bothFull' else 0),m=len(ids),
                median10=np.median(d[k][:,0]),median25=np.median(d[k][:,1]),blind=sum(d[k][:,0]<1e-8)))
        with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
            z=f['T']/(np.sqrt(2)*f['sigma'])
            assert np.array_equal(ids,f['ids'])
        idx={m:i for i,m in enumerate(ids)}
        p=int(split[g]['p'])
        for k in ['geo10','gain10','geo100']:
            h=k[:-2] if k!='geo100' else 'geo'
            use=u[g][h][:p] if k!='geo100' else u[g]['geo']
            layout[g][k]=[dict(kind='Z',slot=i) for i in use]
        for k,stations in layout[g].items():
            a=np.array([int(v['slot']) for v in stations if v['kind']=='Z'],dtype=int)
            j=np.array([int(v['slot']) for v in stations if v['kind']=='axial'],dtype=int)
            b=np.searchsorted(U,j)
            assert np.array_equal(U[b],j)
            E=Q[b].T[:,:,None]*N[:,None,:]/(math.sqrt(2)*5)
            T=np.concatenate((z[:,a,:],E),axis=1).reshape(len(ids),-1)
            sq=np.einsum('ij,ij->i',T,T)
            if k in d:
                for lev,rate in enumerate([.10,.25]):
                    assert np.allclose(np.sqrt(sq)*rate/(1-rate*rho),d[k][:,lev],rtol=1e-10,atol=1.e-9)
            for q in targets:
                h=idx[q['member']];r=float(q['d'])
                signal=T[h]*r/(1-r*rho[h])
                D0=np.linalg.norm(signal)
                top=.8/(1-.8*rho)
                scale=np.divide(T@signal,sq,out=np.zeros_like(sq),where=sq>0).clip(0,top)
                dist=np.sqrt(np.maximum(D0**2-2*scale*(T@signal)+scale**2*sq,0.))
                dist[h]=np.inf
                k2=int(np.argmin(dist))
                D1=np.linalg.norm(signal-T[k2]*scale[k2])
                assert D1<=D0+1.e-7
                diag.append(dict(g=g,row=q['row'],condition=k,points=len(stations),member=q['member'],role=q['role'],d=r,
                    D0=D0,D1=D1,nearest=ids[k2],fit_other=scale[k2]/(1+rho[k2]*scale[k2]),
                    equal_prior_pair_error=.5*math.erfc(D1/math.sqrt(8))))
    for k in layout[graphs[0]]:
        for level in ['all',.1,.25]:
            a=[v for v in diag if v['condition']==k and (level=='all' or v['d']==level)]
            assert len(a)==(360 if level=='all' else 180)
            diag_summary.append(dict(condition=k,d=level,total=len(a),D0_lt1=sum(v['D0']<1 for v in a),D1_lt1=sum(v['D1']<1 for v in a),
                D0_ge1_D1_lt1=sum(v['D0']>=1 and v['D1']<1 for v in a),D1_lt1e_7=sum(v['D1']<1e-7 for v in a),
                median_D0=np.median([v['D0'] for v in a]),median_D1=np.median([v['D1'] for v in a])))
    table(X/'D1.csv',diag);table(X/'D1_summary.csv',diag_summary);table(X/'full_graph.csv',stat)
    assert len(dev)==len(prior)==53488
    for k,parts in totals.items():
        D=np.vstack(parts)
        for scope,pri in [('all_class_weighted',prior),('dev_sample',dev)]:
            ix=np.array(pri)>0
            w=np.repeat(np.array(pri)[ix]/2,2)
            dd=D[ix].ravel()
            cap,price,slack=dual(dd,w,9.,detail=True)
            upper=dual(dd,w,.05,alarm=True)
            caps.append(dict(condition=k,scope=scope,rods=int(sum(ix)),states=len(dd),below1_weight=w@(dd<1.),
                detect_cap=upper,top3_cap=cap,raw_top3_cap=dual(dd,w,180.),log_multiplier=price,gap_bound=slack))
    table(X/'bounds.csv',caps)
def score_pairs(scored,idx):
    out=[]
    for c,ref in [('axRandom','gain10'),('axGain','axRandom'),('axGain','gain10'),('mixGain','gain10'),
            ('mixGain','geo10'),('zGain2','gain10'),('addAx','paired'),('mixGain2','zGain2'),
            ('mixGain2','paired'),('axGain2','zGain2'),('mixGain2','mixGain')]:
        for method in methods:
            a=scored[c,method];b=scored[ref,method]
            for scope,col in [('healthy','alarm'),('primary','top_hit'),('primary','alarm'),('strong','top_hit'),('pair','top_hit')]:
                delta=[];plus=minus=both=neither=0
                for i,v in a.items():
                    if v['scope']!=scope:continue
                    y=int(b[i][col]);x=int(v[col])
                    plus+=x>y;minus+=x<y;both+=bool(x and y);neither+=not(x or y)
                    delta.append(dict(g=v['g'],diff=x-y))
                dv=by_graph(delta,'diff')
                lo,hi=ci(dv,idx)
                out.append(dict(left=c,right=ref,method=method,scope=scope,event=col,n=len(delta),gained=plus,lost=minus,
                    both=both,neither=neither,delta=dv.mean(),low=lo,high=hi))
    table(X/'paired.csv',out)

def do_axscore():
    record=json.loads((X/'submitted.json').read_bytes())
    assert record['sha256']==sha(X/'proposal.csv') and record['observed']==sha(X/'observed.json')
    assert record['estimator']==sha(R/'estimate.py') and record['inference']==sha(X/'infer.py')
    assert record['plan']==sha(X/'plan.md')
    assert json.loads((X/'observed.json').read_bytes())['templates']==sha(X/'templates.json')
    t=verify_roster()
    groups=defaultdict(dict)
    proposals=rows(X/'proposal.csv')
    assert len(proposals)==38400
    for v in proposals:
        groups[v['condition'],v['method']][state(v)]=v
    cuts=thresholds(groups,t,X)
    failures=[];cost=[]
    for (c,m),vs in groups.items():
        for i,v in vs.items():
            q=t[i]
            cut=cuts[c,m,int(q['fold'])]
            v.update(**q,cut=cut,**decision(v,q,cut))
            if int(v['failed']):failures.append(v)
            if m=='A0' and i[1]==min(j[1] for j in vs if j[0]==i[0]):
                z=int(v['Z']);e=int(v['axial'])
                cost.append(dict(g=v['g'],condition=c,Z=z,axial=e,current=v['current'],baseline=v['baseline'],
                    eq_half=z+.5*e,eq_equal=z+e,eq_double=z+2*e))
    assert len(cost)==240
    table(X/'cases.csv',proposals)
    table(X/'failures.csv',failures,list(proposals[0]))
    table(X/'budget.csv',cost)
    ix=draw(np.random.default_rng(50321),30)
    summarize(groups,ix,X)
    old=json.loads((R/'score.json').read_bytes())
    assert sha(R/'cases.csv')==old['cases_sha']
    dif=[];maxdelta=0;compared=0
    with (R/'cases.csv').open(encoding='utf-8') as f:
        for v in csv.DictReader(f):
            m=v['method'];i=state(v)
            if v['condition'] in ('geo10','gain10'):
                groups[v['condition'],m][i]=v
            elif v['condition']=='strain':
                z=groups['paired',m][i]
                compared+=1
                maxdelta=max(abs(float(v['score'])-float(z['score'])),maxdelta)
                if any(int(v[k])!=z[k] for k in ['alarm','hit','raw_top','top_hit','refusal','issued']) or names(v['top'])!=names(z['top']):
                    dif.append(dict(g=i[0],row=i[1],method=m,old=v['top'],new=z['top']))
    assert compared==4800
    dump(X/'replay.json',dict(compared=compared,changed=len(dif),max_score_gap=maxdelta))
    table(X/'difference.csv',dif,['g','row','method','old','new'])
    score_pairs(groups,ix)
    info_diagnostics(t,json.loads((X/'templates.json').read_bytes()))
    print('comparisons',compared,'differences',len(dif),'max gap',maxdelta,'failures',len(failures))
