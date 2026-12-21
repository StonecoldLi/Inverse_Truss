"""Summaries of the immutable case-level ledger. Never refit thresholds here."""
from run import *
import numpy as np
import pandas as pd
def output(name,df):
    df.to_csv(path(name+'.csv'),index=False,encoding='utf-8-sig')
    return len(df)
def simple(frame,by):
    group=frame.groupby(by,sort=False,observed=True)
    counts=['alarm','hit','top_hit','issued','valid','err05','err1e6','refusal','failed','wrong','trigger','top_n','in_screen','candidate_fits','l1','improved','kept_healthy','weak']
    s=group[counts].sum()
    s['n']=group.size();s['structures']=1
    for k in ['alarm','hit','top_hit','issued','valid','err05','err1e6','refusal','failed','wrong','trigger','top_n','in_screen','l1']:
        s[k+'_rate']=s[k]/s['n']
    s['mae_on_hit']=group.error.mean()
    s['p50_ms']=group.ms.median();s['p95_ms']=group.ms.quantile(.95)
    s['mean_budget']=group.budget.mean()
    s['brier']=group.brier.mean();s['coverage95_all']=group.covered95.mean()
    s['mean_width95_issued']=group.width95.mean();s['ci_n']=group.width95.count()
    s['health_n']=group.healthy.sum()
    s['screen_missed']=s.n-s.in_screen-s.health_n
    s.loc[s.health_n>0,['hit_rate','top_hit_rate','valid_rate','in_screen_rate','err05_rate','err1e6_rate','coverage95_all']]=np.nan
    return s.reset_index()
def reliability(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=a[a.probability.notna()].copy()
    a['damage']=1-a.healthy
    a['bin']=np.minimum((a.probability*10).astype(int),9)
    r=a.groupby(['graph','noise','bin']).agg(n=('alarm','size'),mean_probability=('probability','mean'),damage_fraction=('damage','mean'),brier=('brier','mean')).reset_index()
    output('analysis/reliability',r)
    fig,ax=plt.subplots(1,2,figsize=(9,4),sharey=True,constrained_layout=True)
    for g,p in zip(['C2','F1'],ax):
        p.plot([0,1],[0,1],color='#747c84',ls='--',lw=1)
        for ns,color in [('main','#116478'),('fixed','#c55419')]:
            t=r[(r.graph==g)&(r.noise==ns)]
            p.plot(t.mean_probability,t.damage_fraction,color=color,lw=1.4,label=ns)
            p.scatter(t.mean_probability,t.damage_fraction,color=color,s=np.sqrt(t.n)*1.4+8)
        p.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Mean predicted damage probability',title=g+'  |  A, sparse observations')
        p.grid(alpha=.16);p.legend(loc='lower right',frameon=False)
    ax[0].set_ylabel('Observed damage fraction')
    fig.savefig(path('analysis/reliability.png'),dpi=170);plt.close(fig)
def main():
    a=pd.read_csv(D/'cases.csv',encoding='utf-8-sig',dtype={'member':'str','best':'str'},low_memory=False)
    a['healthy']=(a.scope=='healthy').astype(int)
    common=['graph','points','noise','method']
    core=common+['scope','d']
    n={}
    res=simple(a,core)
    n['results']=output('results',res)
    output('by_role',simple(a,core+['role']))
    output('health',res[res.scope=='healthy'])
    blk=a[(a.scope=='primary')|(a.scope=='strong')]
    joint=simple(blk,common+['scope'])
    output('by_scope',joint)
    joint['layout']=np.where(joint.points>12,'full','sparse')
    eq=joint.groupby(['layout','noise','method','scope']).agg(structures=('graph','nunique'),damage_trials=('n','sum'),
            alarm=('alarm_rate','mean'),top1=('hit_rate','mean'),top3=('top_hit_rate','mean'),err05=('err05_rate','mean'),L1=('l1_rate','mean')).reset_index()
    need((eq.structures==2).all(),'graph weights');output('equal_graph',eq)
    keys=['graph','points','noise','row']
    pair=a[a.noise.isin(['main','fixed'])&a.method.isin(['A','pick','random','repeat'])].copy()
    base=pair[pair.method=='A'][keys+['alarm','hit','top_hit','wrong','l1','trigger']].set_index(keys)
    need(base.index.is_unique,'multiple pre-action records')
    pair=pair.join(base,on=keys,rsuffix='_pre')
    need((pair.trigger_pre==pair.trigger).all(),'trigger')
    for v in ['hit','top_hit','alarm','wrong']:
        pair[v+'_gained']=((pair[v+'_pre']==0)&(pair[v]==1)).astype(int)
        pair[v+'_lost']=((pair[v+'_pre']==1)&(pair[v]==0)).astype(int)
    pair['L1_change']=pair.l1-pair.l1_pre
    pair['new_point']=(pair.kind=='new').astype(int)
    pair['new_load']=(pair.kind=='load').astype(int)
    pair['repeated']=(pair.kind=='repeat').astype(int)
    pair=pd.concat([pair.assign(subset='all'),pair[pair.trigger==1].assign(subset='triggered')])
    cols=[s for s in pair if s.endswith(('_gained','_lost'))]+['new_point','new_load','repeated','L1_change']
    for k,file in [(core,'action_pairs'),(common+['scope'],'action_overview'),(core+['role'],'action_by_role')]:
        k=k+['subset']
        cut=simple(pair,k).merge(pair.groupby(k)[cols].sum().reset_index(),on=k)
        output(file,cut)
    third=a.copy(deep=False)
    third['located']=np.select([third.healthy==1,third.hit==1,third.wrong==1],['healthy','correct','wrong'],default='no_unique')
    cross=third.groupby(core+['located','improved']).agg(n=('hit','size'),weak=('weak','sum'),kept_healthy=('kept_healthy','sum'),
        total_norm_mm=('third_total_mm','median'),increment_norm_mm=('third_delta_mm','median'),
        total_error_mm=('predicted_total_error_mm','median'),delta_error_mm=('predicted_delta_error_mm','median'),
        base_total_mm=('healthy_total_error_mm','median'),base_delta_mm=('healthy_delta_error_mm','median'),
        max_delta_mm=('predicted_delta_error_mm','max')).reset_index()
    need(cross.n.sum()==len(a),'third all')
    n['third']=output('third_cross',cross)
    output('third_weak',third[third.weak==1].groupby(core).agg(n=('alarm','size'),median_delta_mm=('third_delta_mm','median'),
        median_abs_error_mm=('predicted_delta_error_mm','median'),max_abs_error_mm=('predicted_delta_error_mm','max'),improved=('improved','sum')).reset_index())
    reliability(a)
    # Keep unsuccessful rows visible; computational failures are a separate denominator.
    output('failures',a[a.failed!=0])
    output('misses',a[(a.healthy==0)&(a.top_hit==0)][core+['row','member','rep','alarm','best','in_screen','refusal','failed']])
    return n
