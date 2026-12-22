"""Compare threshold transfer with scenario calibration and matched projection ablations."""
execute(D/'measures.py',globals())
def main():
    v=obj(D/'tables/submitted.json')
    assert v['code']==dig(D/'project.py') and v['sha']==dig(D/'tables/proposals.csv') and v['plan']==dig(D/'plan.md')
    pred=read(D/'tables/proposals.csv')
    c=read(T/'cases.csv')
    conditions=['geo10','support','section','loadplus','loadminus','drift','unknown']
    orig=c[c.condition.isin(conditions)].copy()
    truth=orig.query("method=='A0' and condition=='geo10'")[['g','row','scope','member','member2','d','d2','role','fold','scale','family','design']]
    q=pred.merge(truth,how='left',validate='many_to_one',on=['g','row'])
    oldcuts=read(T/'thresholds.csv').set_index(['condition','method','fold'])
    ref=obj(R/'audit_block2_thresholds_support_counterexamples.json')['perturbation_and_unseen_support_audit']
    original={};project={}
    checks=[];cuts=[];scores=[];agg=[];pairs=[];strata=[]
    def store_arm(a,k,arms):
        z=a.sort_values(['g','row']).reset_index(drop=True)
        validate(z)
        meta=dict(series=k[0],condition=k[1],treatment=k[2])
        arms[k]=z
        for f in range(3):
            val,keys=threshold(z,f)
            cuts.append(dict(**meta,fold=f,cal_fold=(f+1)%3,cut=val,n=120,rank=115,keys=keys))
            if k[0]=='source':
                rr=oldcuts.loc[k[1],k[2],f]
                assert val==rr['cut'] and set(keys.split('|'))==set(rr['keys'].split('|'))
    for (cond,m),a in orig.groupby(['condition','method']):store_arm(a,('source',cond,m),original)
    for (cond,p),a in q.groupby(['condition','projected']):store_arm(a,('ablation',cond,'project' if p else 'raw'),project)
    ct={(r['series'],r['condition'],r['treatment'],r['fold']):r['cut'] for r in cuts}
    compare_n=0;worst=0.
    for cond in conditions:
        prev=original['source',cond,'A0']
        rerun=project['ablation',cond,'project' if cond=='unknown' else 'raw']
        for k in ['g','row','top','first','tol_ok','group_n']:assert prev[k].equals(rerun[k]),(k,cond)
        maxerr=float(abs(prev.score-rerun.score).max())
        assert np.allclose(prev.score,rerun.score,atol=1e-8,rtol=1e-10)
        assert np.array_equal(prev.alarm,classify(rerun,prev.cut).alarm)
        checks.append(dict(condition=cond,n=len(prev),max_score_diff=maxerr,top_diff=0,alarm_diff=0))
        worst=max(maxerr,worst);compare_n+=len(prev)
    evaluated={}
    for k,z in {**original,**project}.items():
        series,cond,variant=k
        options={'frozen':('source','geo10',variant if series=='source' else 'A0'),'recal':k}
        if series=='ablation':options['nominal_same_op']=(series,'geo10',variant)
        for mode,source in options.items():
            t=z.fold.map({f:ct[(*source,f)] for f in range(3)})
            a=classify(z,t)
            if series=='source' and mode=='recal':
                for name in ['alarm','above','top_hit','raw_top','refusal','hit','issued','cut']:
                    assert np.array_equal(a[name],z[name]),(cond,variant,name)
            meta=dict(series=series,condition=cond,treatment=variant,threshold=mode)
            evaluated[k+(mode,)]=a
            agg.extend(dict(**meta,**r) for r in totals(a))
            if series=='source' and variant=='A0':
                for key in ['fold','scale','g']:
                    for level,b in a.groupby(key):
                        strata.extend(dict(**meta,axis=key,level=level,**r) for r in totals(b,False))
            aa=a[['g','row','fold','scope','scale','score','top','first','group_n','tol_ok','cut','above','alarm','raw_top','refusal','top_hit','issued','hit','failed']]
            scores.append(aa.assign(**meta))
    for k,a in evaluated.items():
        series,cond,variant,mode=k
        comps=[]
        if mode=='frozen':comps.append(('frozen_minus_recal',(*k[:3],'recal')))
        if series=='ablation' and variant=='project':comps.append(('project_minus_raw',(series,cond,'raw',mode)))
        for name,b in comps:
            pairs.extend(dict(series=series,condition=cond,treatment=variant,threshold=mode,contrast=name,**r) for r in diff(a,evaluated[b]))
    df=pd.DataFrame(agg)
    refcols=df[(df.series=='source')&(df.treatment=='A0')].set_index(['condition','threshold','scope'])
    for cond in conditions[1:]:
        v=ref[cond]
        for k,mode,sco,field in [
            ('recal_fa','recal','primary','fp'),('recal_primary_raw_top','recal','primary','raw_top'),
            ('recal_primary_alarm','recal','primary','alarm'),('recal_primary_top_hit','recal','primary','top_hit'),
            ('recal_strong_top_hit','recal','strong','top_hit'),('frozen_geo10_cut_fa','frozen','primary','fp'),
            ('frozen_geo10_cut_primary_alarm','frozen','primary','alarm'),('frozen_geo10_cut_primary_top_hit','frozen','primary','top_hit'),
            ('frozen_geo10_cut_strong_top_hit','frozen','strong','top_hit')]:
            assert refcols.loc[(cond,mode,sco),field]==int(v[k]),(cond,k)
    assert len(cuts)==105 and len(agg)==252 and compare_n==8400
    table('transfer',df[df.series=='source']);table('projection',df[df.series=='ablation'])
    table('scenario_keys',pd.concat(scores,ignore_index=True))
    table('pairs',pairs);table('strata',strata);table('cuts',cuts);table('matched_checks',checks)
    return dict(official_replay=compare_n,max_score_error=worst,original_cuts=63,exploratory_cuts=42,independent_cells=54,scenario_rows=len(scores)*1200)
