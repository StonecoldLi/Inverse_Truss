"""Rebuild the revision tables directly from the frozen score proposals. Fixed folds only."""
from functools import lru_cache
@lru_cache(None)
def samples(n):
    return np.random.default_rng(11).integers(n,size=(2000,n))
def ci(rates):
    if len(rates)<3:return '',''
    return tuple(np.percentile(rates[samples(len(rates))].mean(axis=1),[2.5,97.5]))
def main():
    d=V/'tables'
    labels=['geo10','support','section','loadplus','loadminus','drift','unknown']
    frozen=jsonof(T/'freeze.json')
    groups={}
    fields='score group_n tol_ok top first failed'.split()
    idx=['g','row']
    def route(z):return z.set_index(idx)[fields].sort_index()
    seq=[]
    for g in range(25,55):
        p=f'pred/{g}.csv'
        assert frozen[p]==sha(T/p)
        c=get(T/p);seq.append(c[c.condition.isin(labels)])
    for (label,m),q in pd.concat(seq).groupby(['condition','method']):groups['source',label,m]=route(q)
    assert sha(d/'proposals.csv')==jsonof(d/'submitted.json')['sha']
    for (label,v),q in get(d/'proposals.csv').groupby(['condition','projected']):groups['ablation',label,'project' if v else 'raw']=route(q)
    assert len(groups)==35
    tr=get(T/'truth.csv').set_index(idx).sort_index()
    assert tr.index.is_unique and len(tr)==1200
    sg=get(T/'split.csv').set_index('g')
    assert sg.parent.nunique()==30 and (sg.fold.value_counts()==10).all()
    for k in ['fold','scale','design']:assert (sg.loc[tr.index.get_level_values(0),k].to_numpy()==tr[k].to_numpy()).all()
    assert tr[tr.scope.isin(['primary','strong'])].groupby(['g','role','d']).size().eq(2).all()
    truth=[set(filter(None,z)) for z in zip(tr.member,tr.member2)]
    base_keys=['series','condition','treatment']
    cut_ref=get(d/'cuts.csv').set_index(base_keys+['fold']);th={}
    for k,z in groups.items():
        assert z.index.equals(tr.index) and not z.failed.any()
        for f in range(3):
            h=z[(tr.fold==(f+1)%3)&(tr.scope=='healthy')]
            assert len(h)==120 and h.index.get_level_values(0).nunique()==10
            val=np.partition(h.score.to_numpy(),114)[114];r=cut_ref.loc[k+(f,)]
            assert r.cut==val and r.cal_fold==(f+1)%3 and r['rank']==115 and r.n==120
            assert {f'{g}r{j}' for g,j in h.index}==set(r['keys'].split('|'))
            th[k+(f,)]=val
    keys=base_keys+['threshold']
    scored={};stats=[];strata=[]
    for k,z in groups.items():
        suite,condition,method=k
        policies={'frozen':('source','geo10',method if suite=='source' else 'A0'),'recal':k}
        if suite!='source':policies['nominal_same_op']=(suite,'geo10',method)
        for mode,ref in policies.items():
            vals=z.copy()
            vals['cut']=[th[ref+(f,)] for f in tr.fold]
            vals['above']=(vals.score>vals.cut).astype(int)
            vals['alarm']=vals.above*vals.tol_ok
            vals['raw_top']=[int(bool(t) and t<=set(c.split('|'))) for t,c in zip(truth,vals.top)]
            vals['refusal']=((vals.group_n==0)|((vals.alarm==1)&((vals.group_n>3)|(vals.top=='')))).astype(int)
            vals['top_hit']=vals.raw_top*vals.alarm*(1-vals.refusal)
            vals['issued']=vals.alarm*(1-vals.refusal)*(vals.group_n==1)*(vals['first']!='')
            vals['hit']=vals.issued*(vals['first']==tr.member)*(tr.member2=='')
            vals['wrong']=vals.issued-vals.hit
            scored[k+(mode,)]=vals
            meta=dict(zip(keys,k+(mode,)))
            for scope in ('primary','strong','pair'):
                health=vals[tr.scope=='healthy'];damage=vals[tr.scope==scope];assert len(health)==360 and len(damage)==(120 if scope=='pair' else 360)
                stats.append(dict(**meta,**count(health,damage,scope)))
                if suite=='source' and method=='A0':
                    for axis in ('scale','design'):
                        for level,part in tr.groupby(axis):
                            mask=part.scope
                            h=health.loc[part.index[mask=='healthy']];v=damage.loc[part.index[mask==scope]]
                            strata.append(dict(**meta,axis=axis,level=level,graphs=len(h)//12,**count(h,v,scope)))
    prior=get(d/'scenario_keys.csv').set_index(keys+idx).sort_index()
    rebuilt=pd.concat(scored,names=keys).sort_index()
    assert len(rebuilt)==len(prior)==100800 and rebuilt.index.equals(prior.index)
    for k in rebuilt.columns:
        if k!='wrong':assert np.array_equal(rebuilt[k],prior[k]),k
    result=pd.DataFrame(stats).set_index(keys+['scope']).sort_index()
    target=pd.concat([get(d/f'{x}.csv') for x in ['projection','transfer']]).set_index(keys+['scope']).sort_index()
    err=check(result,target)
    diffs=[]
    for k,a in scored.items():
        typ,label,m,rule=k;tests=[]
        if rule=='frozen':tests.append(('frozen_minus_recal',scored[typ,label,m,'recal']))
        if m=='project':tests.append(('project_minus_raw',scored[typ,label,'raw',rule]))
        for contrast,b in tests:
            for scope in ('primary','strong','pair'):
                v=dict(zip(keys,k));v.update(scope=scope,contrast=contrast)
                for metric,col,pop in [('fp','alarm','healthy'),('top','top_hit',scope),('alarm','alarm',scope)]:
                    y=(a[col]-b[col])[tr.scope==pop]
                    v[metric+'_gain']=int((y>0).sum());v[metric+'_loss']=int((y<0).sum())
                    v[metric+'_pp']=y.mean()*100
                    v[metric+'_pp_lo'],v[metric+'_pp_hi']=ci(y.groupby(level=0).mean().to_numpy()*100)
                diffs.append(v)
    key2=keys+['contrast','scope']
    new=pd.DataFrame(diffs).set_index(key2).sort_index()
    ep=check(new,get(d/'pairs.csv').set_index(key2).sort_index())
    assert len(result)==252 and len(new)==168 and len(strata)==294
    table('transfer_summary',result.reset_index());table('transfer_pairs',new.reset_index())
    table('transfer_strata',strata)
    return dict(cuts=len(th),keys=len(rebuilt),rows=len(result),max_error=err,pairs=len(new),max_pair_error=ep,strata=len(strata))
def check(q,r):
    assert q.index.equals(r.index) and q.index.is_unique and set(q.columns)==set(r.columns)
    largest=0
    for k in q:
        assert np.array_equal(q[k].eq(''),r[k].eq('')),k
        a=q[k].replace('',0).astype(float);b=r[k].replace('',0).astype(float)
        diff=(a-b).abs();assert diff.max()<1.e-9,(k,diff.idxmax(),diff.max())
        largest=max(largest,float(diff.max()))
    return largest
def count(h,v,scope):
    r=dict(scope=scope,n=len(v),health_n=len(h),fp=h.alarm.sum())
    for k in ('above','tol_ok','raw_top','alarm','top_hit','hit','wrong','refusal','failed'):r[k]=v[k].sum()
    r['hit_given_alarm']=r['top_hit']/r['alarm'] if r['alarm'] else ''
    for k,vals in [('fp',h.alarm),('top',v.top_hit),('alarm',v.alarm)]:
        r[k+'_rate']=vals.mean()
        r[k+'_lo'],r[k+'_hi']=ci(vals.groupby(level=0).mean().to_numpy())
    return r
