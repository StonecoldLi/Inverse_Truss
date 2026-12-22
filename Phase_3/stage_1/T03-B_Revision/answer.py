"""Audit prior statements without changing a single frozen result. Conditional event is H0 OR included true member."""
from driver import *
import pandas as pd,numpy as np
from collections import defaultdict,Counter
def frame(p,cols=None):
    return pd.read_csv(p,dtype={k:str for k in ['g','row','member','first','top','screen','pair_first']},usecols=cols,encoding='utf-8-sig',low_memory=False)
def symbols(x):return [] if pd.isna(x) else str(x).split('|')
def signprob(v):
    z=Counter({0:1})
    for x in abs(v[v!=0]):
        u=Counter()
        for a,b in z.items():u[a+int(x)]+=b;u[a-int(x)]+=b
        z=u
    return sum(a for k,a in z.items() if abs(k)>=abs(v.sum()))/sum(z.values())
def main():
    assert sha(V/'review.md')==cfg['source_hashes']['review']
    ref=frame(pin_b('main.csv'));rev=frame(V/'recomputed_main_table.csv')
    ix=['branch','method','seed'];a=ref.set_index(ix).sort_index();b=rev.set_index(ix).sort_index()
    assert len(a)==len(b)==56 and a.index.equals(b.index) and set(a)-set(b)=={'failed'}
    dif=(b-a[b.columns]).abs();assert (b.isna()==a[b.columns].isna()).all().all()
    assert dif.max().max()<1e-10 and int(a.failed.sum())==0
    table('review/comparison.csv',[dict(field=k,comparable=int(dif[k].notna().sum()),max_abs=dif[k].max(),null_both=int(dif[k].isna().sum())) for k in b])
    t=frame(pin_b('eval/cases.csv'))
    assert len(t)==158600 and t.failed.sum()==0
    th=frame(pin_b('eval/thresholds.csv'))
    assert len(th)==408
    joined=t.merge(th[['method','seed','pool','noise','eval_fold','cut']].rename(columns={'eval_fold':'fold','cut':'recorded'}),on=['method','seed','pool','noise','fold'],how='left',validate='m:1')
    assert joined.recorded.notna().all() and (abs(joined.cut-joined.recorded)<1e-10).all()
    assert np.array_equal(((t.score>t.cut)&(t.tol_ok==1)).astype(int),t.alarm)
    d=t[(t.pool=='dev')&t.scope.isin(['healthy','primary','strong'])].copy()
    for c in a.loc['delta'].reset_index().itertuples():
        s=d[(d.noise=='main')&(d.method==c.method)&(d.seed==c.seed)]
        e=s[s.scope=='primary'];h=s[s.scope=='healthy']
        assert (len(e),len(h),e.alarm.sum(),h.alarm.sum(),e.top_hit.sum(),e.hit.sum())==(360,360,c.alarm,c.false_alarm,c.top_hit,c.hit)
    # Verify scope-aware calibration for the retained hypotheses.
    key=['g','row','method','seed']
    phot=[]
    for p in [pin_b('physical/base.csv')]+[pin_b(f'physical/{s}.csv') for s in cfg['seeds']]:
        x=frame(p,key+['screen','prob','eval_fold','tail_prob','prob_scope'])
        x=x[x.method.isin(['C10','P10'])]
        folds=x.g.map({g:int(q['fold']) for g,q in split.items()})
        phot.append(x[(x.eval_fold<0)|(x.eval_fold==folds)])
    draw=pd.concat(phot)
    y=d[d.method.isin(['C10','P10'])].merge(draw,on=key,suffixes=('_old',''),validate='1:1')
    assert len(y)==4*2160 and set(y.prob_scope)=={'conditional'}
    assert np.allclose(y.prob,y.prob_old,rtol=0,atol=1e-12)
    y['included']=[int(r.target==0 or r.member in symbols(r.screen)) for r in y.itertuples()]
    assert np.array_equal(y.loc[y.target==1,'included'],y.loc[y.target==1,'in_screen'])
    full=d[d.method=='A0'][['g','row','prob']].rename(columns={'prob':'prob_all'})
    y=y.merge(full,on=['g','row'],validate='m:1')
    y['restored']=y.tail_prob+(1.-y.tail_prob)*y.prob
    err=abs(y.restored-y.prob_all).max()
    assert err<1e-8,err
    cond=[];bins=[];tail=[]
    for v,p in y.groupby(['method','seed','noise']):
        for sc in ['primary','strong']:
            subset=p[p.scope.isin(['healthy',sc])]
            valid=subset[subset.included==1]
            dh=valid[valid.target==1];pr=valid.target.mean()
            cond.append(dict(method=v[0],seed=v[1],noise=v[2],scope=sc,event='H0_or_true_inside',
                n=len(valid),nH0=int((valid.target==0).sum()),nH1=len(dh),outside=len(subset)-len(valid),
                brier_conditional=((valid.prob-valid.target)**2).mean(),event_base_rate=pr,
                empirical_constant_brier=pr*(1.-pr),mean_predicted=valid.prob.mean(),
                brier_damage=((dh.prob-1.)**2).mean(),brier_healthy=(valid.loc[valid.target==0,'prob']**2).mean()))
            for binno in range(10):
                q=valid[np.minimum((valid.prob*10).astype(int),9)==binno]
                bins.append(dict(method=v[0],seed=v[1],noise=v[2],scope=sc,bin=binno,n=len(q),
                                 prediction=q.prob.mean(),observed=q.target.mean()))
        for ss,p1 in p.groupby('scope'):
            for label,z in [('all',p1),('inside',p1[p1.included==1]),('outside',p1[p1.included==0])]:
                if len(z)==0:continue
                tail.append(dict(method=v[0],seed=v[1],noise=v[2],scope=ss,part=label,n=len(z),
                    mean=z.tail_prob.mean(),p05=z.tail_prob.quantile(.05),median=z.tail_prob.median(),p95=z.tail_prob.quantile(.95),
                    over_half=int((z.tail_prob>.5).sum()),over_95=int((z.tail_prob>.95).sum()),
                    max_abs_full_restore=abs(z.restored-z.prob_all).max()))
    table('review/conditional.csv',cond);table('review/tail.csv',tail);table('review/conditional_bins.csv',bins)
    table('review/conditional_rows.csv',y[key+['noise','scope','target','included','prob','tail_prob','restored','prob_all']].to_dict('records'))
    # Graph contribution counts. An exact sign-flip sensitivity check is not a confirmatory p-value.
    p=d[(d.noise=='main')&(d.scope=='primary')]
    wide=p.pivot(index=['g','row'],columns=['method','seed'],values='top_hit')
    rows=[]
    for lhs,rhs in [('B','A0'),('C10','B'),('C10','P10'),('B','Simple'),('P10','Simple')]:
        for seed in ([0] if lhs=='P10' else cfg['seeds']):
            v=wide[lhs,seed]-wide[rhs,seed if rhs=='B' else 0]
            by=v.groupby(level=0).sum().to_numpy();assert len(v)==360 and len(by)==30
            rows.append(dict(a=lhs,b=rhs,seed=seed,n=len(v),gains=sum(v>0),losses=sum(v<0),
                pp=v.mean()*100,nonzero_graphs=sum(by!=0),gain_graphs=sum(by>0),loss_graphs=sum(by<0),
                sign_symmetry_two_sided=signprob(by)))
    table('review/paired_sensitivity.csv',rows)
    a=d[(d.method=='A0')&(d.scope!='healthy')].copy()
    assert len(a)==1440 and ((a.d==.8)&(a.hit==1)&(a.noise=='fixed')).sum()==111
    old=[]
    for (noise,amp),z in a.groupby(['noise','d']):
        q=z[z.hit==1]
        assert len(z)==180
        old.append(dict(noise=noise,d=amp,n=len(z),hit=len(q),n_covered=int(q.covered.sum()),
            max_hi=q.hi.max(),mean_width=(q.hi-q.lo).mean(),mae=q.error.mean()))
    table('review/interval_original.csv',old)
    assert [z['n_covered'] for z in old if z['noise']=='fixed']==[9,33,64,0]
    assert (a.loc[a.d==.8,'covered']==0).all()
    report=dict(frozen=sha(B/'manifest.csv'),review=sha(V/'review.md'),recomputed=sha(V/'recomputed_main_table.csv'),
                 coverage_cells=8,main_rows=56,methods_delta=45,main_max_diff=dif.max().max(),old_threshold_rows=len(th),
                 old_calls=len(t),probability_scope_rows=len(y),max_tail_identity_error=err)
    dump('review/answered.json',report)
    print(report)
    return report
