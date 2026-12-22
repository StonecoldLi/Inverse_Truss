"""Score the frozen, label-free alternatives, using the prepublished experiment as control."""
submit=linked('submission.json')
for f in range(3):linked(f'fit{f}.json')
preds={(key(r),r['method']):r for r in rows(D/'predictions.csv')}
assert len(preds)==14400
records=rows(B/'cases.csv')
assert len(records)==len(set(map(key,records)))==7200
assert all(not int(r['failed']) for r in records)
original={(r['condition'],r['policy'],r['scope']):r for r in rows(B/'results.csv')}
assert len(original)==88
for f in range(3):
    fit_ids=folds[str(f)]['fit']
    h_ids=folds[str(f)]['health']
    src=[r for r in records if r['scope']=='healthy']
    profile=rows(D/f'profile{f}.csv')
    for a in profile:
        observed=[r for r in src if r['g']==a['g'] and r['condition']=='geo10']
        assert a['g'] in fit_ids and set(a['rows'].split('|'))=={r['row'] for r in observed}
        assert abs(float(a['mean_score'])-np.mean([float(r['score']) for r in observed]))<1e-13
    for line in rows(D/f'cuts{f}.csv'):
        sub=[r for r in src if r['g'] in h_ids and r['condition']==line['condition']]
        assert len(sub)==120
        scores=sorted(coef(r,float(line['c'])) for r in sub)
        assert scores[114]==float(line['cut'])
def scored(r,x,policy):
    pref='matched_' if policy=='matched' else ''
    truth={k:float(v) for k,v in ((r['member'],r['d']),(r['member2'],r['d2'])) if k}
    top=set(x[pref+'final_top'].split('|'))-{''}
    first=x[pref+'final_first']
    single=len(truth)==1
    hit=single and first in truth
    est={first:float(r['rate'])} if first else {}
    l1=sum(abs(est.get(i,0.)-truth.get(i,0.)) for i in sorted(est.keys()|truth.keys()))
    return dict(n=1,raw_top=int(r['raw_top']),failed=int(r['failed']),alarm=int(x[pref+'alarm']),
            refusal=int(x[pref+'refusal']),issued=int(x[pref+'issued']),top_hit=int(bool(truth) and truth.keys()<=top),
            hit=int(hit),wrong=int(bool(first) and first not in truth),recovered=len(truth.keys()&top),extra=len(top-truth.keys()),
            l1_sum=l1,error_sum=abs(float(r['rate'])-truth[first]) if hit else 0.,width_sum=float(r['hi'])-float(r['lo']) if hit else 0.,
            covered=int(hit and float(r['lo'])<=truth[first]<=float(r['hi'])))
def eachrow(r,x,policy,base):
    s=scored(r,x,policy)
    pref='matched_' if policy=='matched' else ''
    if base:
        for field,a in s.items():
            if field in ('n','failed','raw_top'):continue
            k=field.split('_sum')[0]
            assert abs(a-float(r[pref+k] or 0))<1e-13
    else:
        assert all(x[k]==r[k] for k in ('score','fold','q_cut','cal_in'))
        assert x['m']==r['candidates'] and float(x['adjusted'])==coef(r,float(x['c']))
        assert int(float(x['adjusted'])>float(x[pref+'cut']))==s['alarm']
    return s
def confidence(arr):
    arr=arr[np.isfinite(arr)]
    if not len(arr):return '','',0
    a,b=np.percentile(arr,[2.5,97.5])
    return float(a),float(b),len(arr)
weights={}
def samples(n):
    if n not in weights:
        idx=np.random.default_rng(11).integers(0,n,size=(2000,n))
        weights[n]=np.array([np.bincount(i,minlength=n) for i in idx])
    return weights[n]
def count_summary(batch,ind):
    names=list(batch[0])
    vals=np.array([list(z.values()) for z in batch])
    n=max(ind)+1
    by_parent=np.zeros((n,len(names)))
    np.add.at(by_parent,ind,vals)
    return dict(zip(names,np.vstack([by_parent.sum(axis=0),samples(n)@by_parent]).T))
def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
def rates(counts,scope):
    n=counts['n']
    out=dict(alarm_rate=counts['alarm']/n,refusal_rate=counts['refusal']/n,
             wrong_rate=counts['wrong']/n,extra_per_case=counts['extra']/n,l1_mean=counts['l1_sum']/n)
    if scope!='healthy':
        out.update(effective=counts['top_hit']/n,top_given_alarm=ratio(counts['top_hit'],counts['alarm']),
                   rod_recall=counts['recovered']/(n*(2 if scope=='pair' else 1)))
        if scope!='pair':
            out.update(first_rate=counts['hit']/n,conditional_mae=ratio(counts['error_sum'],counts['hit']),
                       conditional_width=ratio(counts['width_sum'],counts['hit']),
                       conditional_coverage=ratio(counts['covered'],counts['hit']),end_to_end=counts['covered']/n)
    return out
cols=['alarm_rate','refusal_rate','wrong_rate','extra_per_case','l1_mean','effective','top_given_alarm','rod_recall','first_rate',
      'conditional_mae','conditional_width','conditional_coverage','end_to_end']
binary=dict(alarm_rate='alarm',refusal_rate='refusal',wrong_rate='wrong',effective='top_hit',first_rate='hit',end_to_end='covered')
out=[]
pair=[]
graphs=[]
changes=[]
scored_cases=[]
concentration=[]
def fmt(x):return float(x) if np.isfinite(x) else ''
def describe(cond,policy,scope,level,sub):
    gs=sorted({r['g'] for r in sub},key=int)
    assert len(gs)==(30 if level=='all' else 6)
    assert len(set(Counter(r['g'] for r in sub).values()))==1
    ind=[gs.index(r['g']) for r in sub]
    common=dict(condition=cond,threshold=policy,scope=scope,scale=level,graphs=len(gs))
    for method in methods:
        subrecords=[cached[key(r),policy,method] for r in sub]
        cnt=count_summary(subrecords,ind)
        rate=rates(cnt,scope)
        details={k:(float(a[0]) if k.endswith('sum') else int(a[0])) for k,a in cnt.items()}
        if method=='base' and level=='all':
            ref=original[cond,'matched' if policy=='matched' else 'frozen',scope]
            for k,v in details.items():
                if ref[k]!='':assert abs(float(ref[k])-v)<1e-10
            for k,v in rate.items():
                if k=='wrong_rate':continue
                assert (ref[k]=='' and np.isnan(v[0])) or abs(float(ref[k])-v[0])<1e-10
        if scope=='healthy':
            for a in ['raw_top','top_hit','recovered']:details[a]=''
        if scope in ('pair','healthy'):
            for a in ['hit','covered','error_sum','width_sum']:details[a]=''
        if method=='base':
            base=rate
            refdata=subrecords
        item=dict(**common,method=method,**details)
        for k in cols:
            v=rate.get(k,None)
            item[k]=fmt(v[0]) if v is not None else ''
            item[k+'_lo'],item[k+'_hi'],item[k+'_draws']=confidence(v[1:]) if v is not None else ('','',0)
            if method=='base' or v is None:continue
            change=v-base[k]
            delta=fmt(change[0])
            lo,hi,b=confidence(change[1:]) if delta!='' else ('','',0)
            up=down=''
            if k in binary:
                name=binary[k]
                d=[x[name]-y[name] for x,y in zip(subrecords,refdata)]
                up,down=d.count(1),d.count(-1)
                assert abs(sum(d)/len(d)-change[0])<1e-13
            pair.append(dict(**common,method=method,metric=k,n=len(sub),base=fmt(base[k][0]),new=fmt(v[0]),
                             gains=up,losses=down,delta=delta,lo=lo,hi=hi,draws=b))
        out.append(item)
        if scope=='healthy':
            vals=np.array([float(r['score']) if method=='base' else float(preds[key(r),method]['adjusted']) for r in sub])
            concentration.append(dict(**common,method=method,n=len(sub),alarms=item['alarm'],rate=item['alarm_rate'],
                                      median=float(np.median(vals)),p95=float(np.percentile(vals,95)),
                                      parents_alerted=len({r['g'] for r,o in zip(sub,subrecords) if o['alarm']})))
def scopes(q):
    for s in ['healthy','primary','strong','pair']:
        sub=[r for r in q if r['scope']==s]
        yield s,sub
        if s in ['primary','strong']:
            for d in sorted(set(r['d'] for r in sub)):
                yield 'd'+str(round(100*float(d))),[r for r in sub if r['d']==d]
cached={}
for k in conds:
    subset=[r for r in records if r['condition']==k]
    for policy in (['clean'] if k=='geo10' else ['clean','matched']):
        prefix='matched_' if policy=='matched' else ''
        for r in subset:
            base=eachrow(r,r,policy,True)
            cached[key(r),policy,'base']=base
            for method in methods[1:]:
                x=preds[key(r),method]
                s=eachrow(r,x,policy,False)
                cached[key(r),policy,method]=s
                row={a:r[a] for a in ['condition','g','row','fold','scale','scope','member','member2','d','d2','score','top','first','rate','lo','hi']}
                row.update(method=method,threshold=policy,adjusted=x['adjusted'],base_cut=r[prefix+'cut'],cut=x[prefix+'cut'],
                           final_top=x[prefix+'final_top'],final_first=x[prefix+'final_first'])
                for name,v in s.items():
                    if name=='n':continue
                    missing=(r['scope'] in ['healthy','pair'] and name in ['covered','width_sum','error_sum','hit']) or (r['scope']=='healthy' and name in ['top_hit','raw_top','recovered'])
                    row['base_'+name]='' if missing else base[name]
                    row[name]='' if missing else v
                scored_cases.append(row)
                if base['alarm']!=s['alarm']:changes.append(row)
        for g in sorted(graph,key=int):
            sub=[r for r in subset if r['g']==g and r['scope']=='healthy']
            assert len(sub)==12
            graphs.append(dict(condition=k,threshold=policy,g=g,scale=graph[g]['scale'],family=graph[g]['family'],
                       fold=graph[g]['fold'],members=graph[g]['members'],n=len(sub),
                       **{m:sum(cached[key(r),policy,m]['alarm'] for r in sub) for m in methods}))
        for scope,q in scopes(subset):
            describe(k,policy,scope,'all',q)
            for level in ('S1','S2','S3','S4','S5'):describe(k,policy,scope,level,[r for r in q if r['scale']==level])
assert len([r for r in out if r['scale']=='all' and r['method']=='base'])==88
assert len(scored_cases)==26400
assert len(out)==1584 and len(graphs)==330
for name,a in [('cases',scored_cases),('changes',changes),('results',out),('paired',pair),('health_scales',concentration),('health_graphs',graphs)]:
    table(name+'.csv',a)
stats.update(base_rows=7200,base_metrics=88,posthoc_scored=len(scored_cases),changed=len(changes),aggregates=len(out),paired=len(pair))
dump('checks.json',dict(stats=stats,source=dict(sources),products=dict(written)))
