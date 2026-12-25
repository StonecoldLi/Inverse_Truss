def mean(v,k):
    return math.fsum(float(r[k]) for r in v)/len(v) if v else ''
def summarize(cross,loss_rows,effects):
    opp=[]
    for (s,),v in group(cross,'scope').items():
        for axis,name,w in sliced(v):
            z=Counter(a['cell'] for a in w)
            opp.append(dict(scope=s,axis=axis,value=name,n=len(w),graphs=len({a['g'] for a in w}),
                 gate=sum(r['gate'] for r in w),in_and_gate=z['pool_alarm'] if s!='healthy' else '',
                 in_quiet=z['pool_quiet'] if s!='healthy' else '',miss_gate=z['omitted_alarm'] if s!='healthy' else '',
                 miss_quiet=z['omitted_quiet'] if s!='healthy' else '',
                 at_least_one_gate=sum(r['gate'] and r['any_in'] for r in w) if s!='healthy' else '',
                 L1_zero=mean(w,'L1_zero'),L1_floor=mean(w,'L1_floor'),
                 **{m:sum(int(a[m+'_hit']) for a in w) if s!='healthy' else '' for m in METHODS+['closed']}))
    export('opportunity_summary.csv',opp)
    splits=[]
    for (scope,m),v in group(loss_rows,'scope method').items():
        for axis,name,w in sliced(v):
            e=[a for a in w if a['eligible']]
            u=[a for a in w if a['in_pool']]
            r=dict(scope=scope,method=m,axis=axis,value=name,n=len(w),in_pool=len(u),eligible=len(e),
                   eligible_g=len({a['g'] for a in e}),pool_MAE=mean(u,'fixed_abs_error'),eligible_MAE=mean(e,'fixed_abs_error'),
                   top3=sum(a['top3'] for a in w),unique=sum(a['unique'] for a in w),
                   **{k:mean(w,k) for k in ['floor','fixed','rerank','miss_extra','L1']})
            near(sum(r[k] for k in ('floor','fixed','rerank','miss_extra')),r['L1'])
            splits.append(r)
    export('fixed_candidate.csv',splits)
    summaries=[];detail=[];bounds=[];checks=[]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122704])))
    idx=rng.integers(0,30,size=(10000,30))
    weights=np.array([np.bincount(a,minlength=30) for a in idx])/30.
    orig={(r['scope'],r['method'],r['reference'],r['metric']):r for r in rows('paired.csv')}
    measures='delta_L1 amplitude selection amplitude_first amplitude_last selection_first selection_last delta_H4'.split()
    for (s,a,b),v in group(effects,'scope reference target').items():
        info=dict(scope=s,reference=a,target=b)
        n=len(v)
        f=Counter(r['transition'] for r in v)
        sums=dict(**info,n=n,published=sum(r['published'] for r in v),switched=sum(r['switched'] for r in v),
            unchanged_id=sum(r['published'] and not r['switched'] for r in v),unpublished=f['none'],
            newly_right=f['switch_wrong_right'],lost_right=f['switch_right_wrong'],wrong_to_wrong=f['switch_wrong_wrong'],
            top3_gain=sum(r['delta_top3']>0 for r in v),top3_loss=sum(r['delta_top3']<0 for r in v),
            fit_drop=sum(r['delta_fit']< -1e-6 for r in v),fit_tie=sum(abs(r['delta_fit'])<=1e-6 for r in v),
            fit_rise=sum(r['delta_fit']>1e-6 for r in v),**{k:mean(v,k) for k in measures})
        near(sums['amplitude']+sums['selection'],sums['delta_L1'])
        summaries.append(sums)
        for axis in ('cell','transition','g','d','family','scale','weak','design','role'):
            if s in ('pair','healthy') and axis in ('role','weak','d'):continue
            for (name,),w in group(v,axis).items():
                detail.append(dict(**info,axis=axis,value=name,n=len(w),denominator=n,switched=sum(r['switched'] for r in w),
                    mean_diff=mean(w,'delta_L1'),**{k+'_contribution':math.fsum(a[k] for a in w)/n for k in ('amplitude','selection','delta_L1','delta_H4')}))
        parents=group(v,'g')
        assert len(parents)==30 and len({len(w) for w in parents.values()})==1
        for metric in measures:
            data=np.array([mean(parents[str(i),],metric) for i in range(25,55)])
            lo,hi=np.percentile(weights@data,[2.5,97.5])
            bounds.append(dict(**info,metric=metric,n=n,mean=sums[metric],lo=lo,hi=hi))
            old=orig.get((s,b,a,metric.removeprefix('delta_')))
            if old:
                for k,x in [('delta',sums[metric]),('lo',lo),('hi',hi)]:
                    near(x,old[k]);checks.append(abs(x-float(old[k])))
    export('switch_summary.csv',summaries)
    export('switch_strata.csv',detail)
    export('paired_components.csv',bounds)
    dump('pair_checks.json',dict(reused_comparisons=len(checks)//3,max_abs_error=max(checks),resamples=10000,seed=2026122704))
    print('verified prior means and CI',len(checks)//3,max(checks))
