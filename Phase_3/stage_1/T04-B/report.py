"""Descriptive ratios, paired parent-graph draws and no-new-data counterfactuals."""
pinned('cases.csv',data('score.json')['cases_sha256'])
cases=list(rows('cases.csv'))
maps={r['g']:r for r in rows('split.csv')}
graph_order=sorted(maps,key=int)
rawmets='alarm issued emit refusal failed top_hit hit wrong recovered extra valid covered error width l1'.split()
draws={}
def weights(g):
    n=len(g)
    if n not in draws:
        ix=np.random.default_rng(11).integers(0,n,size=(2000,n))
        draws[n]=np.array([np.bincount(x,minlength=n) for x in ix])
    return draws[n]
def bounds(x):
    valid=x[np.isfinite(x)]
    if not len(valid):return '','',0
    l,h=np.percentile(valid,[2.5,97.5])
    return float(l),float(h),len(valid)
def attr(r,m,a):
    return float(r[(m if (a in rawmets and a!='failed') or a=='miss_alarm' else '')+a] or 0)
def groups(q,main):
    yield 'all','all',q
    for axis in (['fold','scale','family','design','floor','family_scale','g'] if main else ['scale','design']):
        def level(r):return r[axis] if axis!='family_scale' else r['family']+'_'+r['scale']
        for k in sorted({level(r) for r in q}):yield axis,k,[r for r in q if level(r)==k]
    if main and q[0]['scope'] in ('primary','strong'):
        for k in ('upper_chord','lower_chord','web'):yield 'role',k,[r for r in q if r['role']==k]
def samples(sub):
    for scope in ('healthy','primary','strong','pair'):
        items=[r for r in sub if r['scope']==scope]
        yield scope,items
        if scope in ('primary','strong'):
            for a in sorted(set(r['d'] for r in items)):
                yield 'd'+str(round(100*float(a))),[r for r in items if r['d']==a]
def summarize(keys,sub,m):
    out=dict(**keys,policy='frozen' if not m else 'matched')
    g=sorted({r['g'] for r in sub},key=int)
    assert len(sub)>0
    n=len(sub)
    h=keys['scope']=='healthy'
    pair=keys['scope']=='pair'
    single=not h and not pair
    out.update(graphs=len(g),n=n,truth_rods=n*(0 if h else 2 if pair else 1))
    fields=['n','raw_top','actual_screen_miss','list_miss','miss_alarm']+rawmets
    u=np.array([[1]+[attr(r,m,k) for k in fields[1:]] for r in sub])
    collapsed=np.zeros((len(g),len(fields)))
    np.add.at(collapsed,[g.index(r['g']) for r in sub],u)
    all_values=collapsed.sum(axis=0,keepdims=True)
    ci=keys['axis'] not in ('weak','hard') and len(g)>2
    if ci:all_values=np.vstack([all_values,weights(g)@collapsed])
    a=dict(zip(fields,all_values.T))
    for k in fields[1:]:
        allowed= not ((h and k in ['raw_top','top_hit','hit','miss_alarm','recovered']) or
            (not single and k in ['actual_screen_miss','list_miss','valid','covered','error','width']))
        out[k if k not in ('l1','error','width') else k+'_sum']=(float(a[k][0]) if k in ('l1','error','width') else int(a[k][0])) if allowed else ''
    out['false_alarm']=out['alarm'] if h else ''
    out['low_support']=sum(float(r['cal_in'])<float(r['q_cut']) for r in sub)
    out['low_alarm']=sum(int(r[m+'low']) for r in sub)
    out['candidate_fits']=sum(int(r['candidates']) for r in sub)
    out['current']=sum(int(r['current']) for r in sub)
    out['health']=sum(int(r['health']) for r in sub)
    out['extra_reads']=sum(int(r['extra_reads']) for r in sub)
    out['trigger']=sum(int(r['trigger']) for r in sub)
    for name,num,den,applicable in [
        ('alarm_rate','alarm','n',True),('raw_rate','raw_top','n',not h),('top_given_alarm','top_hit','alarm',not h),
        ('effective','top_hit','n',not h),('first_rate','hit','n',single),('refusal_rate','refusal','n',True),
        ('rod_recall','recovered','n',not h),('extra_per_case','extra','n',True),('valid_rate','valid','n',single),
        ('conditional_mae','error','valid',single),('conditional_width','width','valid',single),
        ('conditional_coverage','covered','valid',single),('end_to_end','covered','n',single),('l1_mean','l1','n',True)]:
        d=a[den]*(2 if name=='rod_recall' and pair else 1)
        ratio=np.divide(a[num],d,out=np.full_like(d,np.nan),where=d>0)
        out[name]=float(ratio[0]) if applicable and d[0] else ''
        out[name+'_lo'],out[name+'_hi'],out[name+'_draws']=bounds(ratio[1:]) if applicable and ci else ('','',0)
    return out
mainresults=[]
strata=[]
paired=[]
shifts=[]
for c in conds:
    subset=[r for r in cases if r['condition']==c]
    for scope,q in samples(subset):
        for axis,level,sub in groups(q,c=='geo10'):
            meta=dict(condition=c,scope=scope,axis=axis,level=level)
            for m in ([''] if c=='geo10' else ['','matched_']):
                dest=mainresults if axis=='all' else strata
                dest.append(summarize(meta,sub,m))
        if scope=='primary':
            for level,keys in [('D0_le_1',[r for r in q if r['weak']=='1']),('D0_gt_1',[r for r in q if r['weak']=='0']),
                               ('g25r6',[r for r in q if key(r)==('25','6')])]:
                for m in ([''] if c=='geo10' else ['','matched_']):
                    strata.append(summarize(dict(condition=c,scope=scope,axis='hard',level=level),keys,m))
        assert Counter(r['g'] for r in q)=={g:len(q)//30 for g in graph_order}
        for field in (['alarm','issued','refusal'] if scope=='healthy' else ['alarm','top_hit','hit','refusal']):
            left=('original_' if c=='geo10' else '')+field
            right=('' if c=='geo10' else 'matched_')+field
            delta=np.array([int(r[right])-int(r[left]) for r in q])
            by_g=np.bincount([graph_order.index(r['g']) for r in q],weights=delta,minlength=30)
            lo,hi,b=bounds(weights(graph_order)@by_g/len(q))
            paired.append(dict(condition=c,scope=scope,metric=field,comparison='final-original' if c=='geo10' else 'matched-frozen',
                               n=len(q),before=sum(int(r[left]) for r in q),after=sum(int(r[right]) for r in q),
                               gains=int(sum(delta>0)),losses=int(sum(delta<0)),delta=float(np.mean(delta)),lo=lo,hi=hi,draws=b))
    for r in subset:
        if r['alarm']!=r['matched_alarm'] or r['top_hit']!=r['matched_top_hit']:
            shifts.append({k:r[k] for k in 'condition g row fold scope score cut matched_cut top alarm matched_alarm top_hit matched_top_hit'.split()})
table('results.csv',mainresults)
table('strata.csv',strata)
table('paired.csv',paired)
table('flips.csv',shifts)
table('healthy_alerts.csv',[{k:r[k] for k in 'condition g row fold score cut matched_cut alarm matched_alarm emit matched_emit refusal matched_refusal'.split()}
                             for r in cases if r['scope']=='healthy' and '1' in (r['alarm'],r['matched_alarm'])])

# Log the original acquisition-independent timings. Replays do not replace first-run clocks.
cost=[]
def percentiles(x,label):
    return {label+'_p50_ms':float(np.percentile(x,50)),label+'_p95_ms':float(np.percentile(x,95))}
for c in conds:
    for level in ['all']+sorted(set(r['scale'] for r in maps.values())):
        q=[r for r in cases if r['condition']==c and (level=='all' or level==r['scale'])]
        fit=np.array([float(r['ms']) for r in q])
        prob=np.array([float(r['prob_ms']) for r in q])
        sizes=[int(r['candidates']) for r in q]
        cost.append(dict(condition=c,scale=level,n=len(q),candidate_fits=sum(sizes),min_count=min(sizes),max_count=max(sizes),
                         **percentiles(fit,'search'),**percentiles(prob,'posterior'),**percentiles(fit+prob,'raw_total')))
table('cost.csv',cost)
timing=[]
for job in ('main','check','bias','verify'):
    path=next(p for p in sorted(Path('raw/logs').glob(job+'_*.json')) if 'result' in data(p))
    record=data(path)
    timing.append(dict(source=str(path.as_posix()),job='raw/'+job,wall_s=record['seconds'],peak_bytes=record['peak_bytes'],
                       prepare_ms=sum(record['prep_ms']),fit_ms='',decision_p50_ms='',decision_p95_ms=''))
for job in ('register','route','fit_0','fit_1','fit_2','freeze','predict','score'):
    path=next(p for p in sorted(Path('logs').glob('*_'+job+'.json')) if data(p)['status']=='ok')
    record=data(path)
    metrics=record['stats']
    timing.append(dict(source=str(path.as_posix()),job=job,wall_s=record['wall_s'],peak_bytes=record['peak_bytes'],
                prepare_ms='',fit_ms=metrics.get('fit_ms',''),decision_p50_ms=metrics.get('median_decision_ms',''),
                decision_p95_ms=metrics.get('p95_decision_ms','')))
table('timing.csv',timing)
for r in mainresults+strata:
    if r['scope']!='healthy':assert r['n']==r['miss_alarm']+r['alarm']
    if r['scope'] not in ('pair','healthy'):
        assert r['raw_top']+r['list_miss']==r['n'] and r['covered']<=r['valid']==r['hit']<=r['top_hit']<=r['alarm']
    assert r['extra_reads']==r['trigger']==r['failed']==0
stats.update(results=len(mainresults),strata=len(strata),paired=len(paired),flips=len(shifts))
