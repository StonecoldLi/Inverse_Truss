"""Paired development summaries from the complete-case keys. Uses bundled pandas. No held-out loader."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
folders=[ROOT/n for n in ('01_combo_loss','02_data_gnn','03_basis_v4')]
SEEDS=(11,29,47)
EVAL=ROOT/'07_evaluation'
EVAL.mkdir(exist_ok=True)
groups={'template':list(range(30)),'coeff':list(range(30,34)),'inner':[34,35,38,39],
        'snow':[34,35],'wind':[38,39],'outer':[36,37,40,41],'outer_S':[36,37],'outer_W':[40,41],
        'local':[42,43,44,45],'patch':[42,43],'point':[44,45],'Y':[46,47,48,49],
        'Y_S':[46,47],'Y_W':[48,49],'aux':[50,51,52,53],'all50':list(range(50))}
keys=pd.read_csv(ROOT.parent/'stage_3/07/dev/inputs.csv').iloc[0]['keys'].split()
tags=sorted(pd.read_csv(ROOT.parent/'stage_3/07/dev/inputs.csv').tag.unique())
scopes={'ID':[t for t in tags if t.split('_')[2] in ('S1','S2','S3')],'large':[t for t in tags if t.split('_')[2] in ('S4','S5')],'all':tags}
assert len(tags)==30 and len(keys)==54 and len(scopes['ID'])==18
def save(p,data):
    df=data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    df.to_csv(EVAL/p,index=False,encoding='utf-8-sig')
def boot(tags):
    rng=np.random.default_rng(3104);cells={}
    for i,t in enumerate(tags):cells.setdefault(tuple(t.split('_')[1:3]),[]).append(i)
    assert all(len(u)==2 for u in cells.values())
    return np.column_stack([rng.choice(v,(2000,len(v))) for v in cells.values()])
def full(n):
    return pd.concat([pd.read_csv(p/n) for p in folders],ignore_index=True)
def paired(a,b,tags,base,cand,scope,group,metric):
    x=a-b
    return dict(reference=base,candidate=cand,scope=scope,group=group,metric=metric,graphs=len(tags),baseline=a.mean(),proposal=b.mean(),delta=x.mean(),
       relative_gain=x.mean()/a.mean() if a.mean()>1e-12 else None,improved_graphs=int((x>0).sum()),
       **dict(zip(('lo','hi'),np.quantile(x[boot(tags)].mean(1),[.025,.975]))))
def summary():
    raw=full('scores.csv')
    assert not raw.duplicated(['tag','arm','seed','key']).any()
    assert not raw[['E','u','N','R','joint']].isna().any().any()
    assert not len(full('failures.csv'))
    arms=list(raw.arm.unique())
    vals=['E','u','N','R','joint','B_kN','p_rmse_kN','B_over_max','B_over_bar','max_under_kN','dist_m','peak_hit','peak_bias_mm','at_true_mm',
       'top5_MAE_kN','top5_bias_kN','top5_max_kN','top5_flip','resN','resU','const','react','balance_R']
    extra=[q+'_'+p for q in 'uNR' for p in ['rmse','r2','near','hit2','hit99','joint']]
    vals+=extra
    arrays={};seeds={};scores=[];parents=[];rx={};valid=[]
    idx=pd.MultiIndex.from_product([tags,keys],names=['tag','key'])
    for a,g in raw.groupby('arm',sort=False):
        seeds[a]=list(sorted(g.seed.unique())); assert seeds[a]==([0] if a in ('FE','V4','V64') else list(SEEDS))
        X=[]
        for s in seeds[a]:
            b=g[g.seed==s].set_index(['tag','key']).reindex(idx)
            assert len(b)==30*54 and not b.E.isna().any() and np.isfinite(b.E).all()
            X.append(b[vals].to_numpy(float).reshape(30,54,-1))
        arrays[a]=np.stack(X)
        for cohort,ts in scopes.items():
            ix=[tags.index(t) for t in ts]
            for group,ig in groups.items():
                z=arrays[a][:,ix][:,:,ig,:];per=z.mean(2)
                valid.append(dict(arm=a,scope=cohort,group=group,seeds=len(seeds[a]),parents=len(ts),planned=z.size//len(vals),
                    success=np.isfinite(z[...,0]).sum(),intersection=z.size//len(vals),newfail=0))
                rx[a,cohort,group]=per
                for j,s in enumerate([*seeds[a],'mean']):
                    if j==len(seeds[a]):v=z
                    else:v=z[j:j+1]
                    W=v.reshape(-1,len(vals));means=np.nanmean(W,axis=0)
                    h=dict(arm=a,seed=s,scope=cohort,group=group,graphs=len(ts),n=len(W),**dict(zip(vals,means)))
                    h.update(hits=int(W[:,vals.index('joint')].sum()),peak_miss=int((1-W[:,vals.index('peak_hit')]).sum()))
                    for k in ['E','u','N','R','B_kN','dist_m','resN','resU']:
                        L=v[:,:,:,vals.index(k)]
                        h[k+'_parent95']=np.quantile(L.mean(2),.95,axis=1).mean()
                        h[k+'_p95']=np.quantile(L,.95);h[k+'_med']=np.median(L)
                    for k in 'uNR':
                        for p in ['hit2','hit99','joint','near']:
                            h[k+'_'+p+'_count']=int(W[:,vals.index(k+'_'+p)].sum())
                        h[k+'_undefined_R2']=int(np.isnan(W[:,vals.index(k+'_r2')]).sum())
                    scores.append(h)
                    if cohort=='all' and j<len(seeds[a]):
                        for t,k in enumerate(ts):
                            parents.append(dict(arm=a,seed=s,tag=k,group=group,n=len(ig),**dict(zip(vals,per[j,t]))))
    save('performance.csv',scores);save('parents.csv',parents);save('coverage.csv',valid)
    summary=pd.DataFrame(scores);arms2=['B11','GNN']+(['V4','V64','Learned'] if 'Learned' in arms else [])
    contrasts=[('B11',a) for a in arms2 if a!='B11']
    if 'Learned' in arms:contrasts+=[('V4','Learned'),('V64','Learned'),('GNN','Learned'),('V4','V64')]
    pairs=[];dec=[];dec_seed=[]
    for a,b in contrasts:
        for cohort,ts in scopes.items():
            for group in groups:
                for metric in ('E','u','N','R','B_kN','p_rmse_kN','dist_m','resN','resU'):
                    v,w=[rx[name,cohort,group][...,vals.index(metric)].mean(0) for name in (a,b)]
                    pairs.append(paired(v,w,ts,a,b,cohort,group,metric))
    en=full('envelope.csv');w=full('work.csv')
    dr=full('deltas.csv')
    assert len(w)==len(raw)//54 and len(en)==2*len(w)
    own=[];env=[];de=[];names=dr.key.unique()
    for arm in arms:
        for scope,ts in scopes.items():
            w0=w[(w.arm==arm)&w.tag.isin(ts)]
            own.append(dict(arm=arm,scope=scope,eta_median=w0.groupby('tag').eta.mean().median(),eta_max=w0.eta.max(),
                neg_pairs=w0.negative.sum(),n_pairs=len(w0),neg_parents=w0.groupby('tag').negative.max().sum(),
                n_parents=len(ts),nonpos=w0.nonpositive_loads.sum()))
            for sign in 'TC':
                g=en[(en.arm==arm)&en.tag.isin(ts)&(en.sign==sign)]
                x=g.loc[g.max_L.idxmax()]
                d=dict(arm=arm,scope=scope,sign=sign,parents=len(ts),seeds=len(seeds[arm]),eligible=g['count'].sum(),missing=g.no_same.sum(),opposite=g.reverse.sum())
                for k in ('hit','mean_L','p95_L','mean_Lpos','p95_Lpos','mean_bias','mae_bias','mae_env','mean_loss_ratio','p95_loss_ratio'):d[k]=g[k].mean()
                d.update(worst_tag=x.tag,worst_seed=x.seed,max_L=x.max_L,max_Lpos=g.max_Lpos.max(),**{q:x[q] for q in x.index if q.startswith('worst_')})
                env.append(d)
            for key,z in dr[(dr.arm==arm)&dr.tag.isin(ts)].groupby('key',sort=False):
                de.append(dict(arm=arm,scope=scope,key=key,n=len(z),E=z.E.mean(),u=z.u.mean(),N=z.N.mean(),R=z.R.mean(),
                   max_E=z.E.max(),max_component=z[['u','N','R']].max().max(),joint=z.joint.sum() if not key.startswith('self') else None))
    save('work.csv',own);save('regret.csv',env);save('increments.csv',de)
    for a,b in contrasts:
        for scope,ts in scopes.items():
            for sign in 'TC':
                for q in ('mean_L','p95_L','p95_Lpos','mae_bias'):
                    x,y=[en[(en.arm==n)&(en.sign==sign)].groupby('tag')[q].mean().reindex(ts).to_numpy() for n in (a,b)]
                    pairs.append(paired(x,y,ts,a,b,scope,sign,q))
            for k in [k for k in names if not k.startswith('self')]:
                for q in ('E','u','N','R'):
                    x,y=[dr[(dr.arm==n)&(dr.key==k)].groupby('tag')[q].mean().reindex(ts).to_numpy() for n in (a,b)]
                    pairs.append(paired(x,y,ts,a,b,scope,k,q))
    save('paired.csv',pairs);env=pd.DataFrame(env)
    for arm in arms2[1:]:
        def get(a,cohort,group,k):
            d=summary[(summary.arm==a)&(summary.group==group)&(summary.scope==cohort)&(summary.seed!='mean')]
            return d[k].to_numpy()
        def reg(a,sign,q):
            return env[(env.arm==a)&(env.scope=='all')&(env.sign==sign)][q].iloc[0]
        gain=1-get(arm,'ID','inner','E')/get('B11','ID','inner','E')
        for j,s in enumerate(SEEDS):
            dec_seed.append(dict(arm=arm,seed_ref=s,seed_candidate=s if len(seeds[arm])>1 else 0,primary_relative_gain=gain[j]))
        guard={k: get(arm,'ID',g,m).mean()/get('B11','ID',g,m).mean()-1 for k,g,m in [('template','template','E'),('axial','template','N'),('tail','inner','E_parent95')]}
        ci=next(r for r in pairs if r['reference']=='B11' and r['candidate']==arm and r['metric']=='E' and r['group']=='inner' and r['scope']=='ID')
        D=np.median(gain)>=.05 and (gain>0).sum()>=2 and max(guard.values())<=.05
        checks={sg+'_'+q:reg(arm,sg,q)-reg('B11',sg,q) for sg in 'TC' for q in ('p95_L','max_L')}
        checks['B_diff']=get(arm,'all','template','B_kN').mean()-get('B11','all','template','B_kN').mean()
        checks['B_inner_diff']=get(arm,'all','inner','B_kN').mean()-get('B11','all','inner','B_kN').mean()
        checks['B_all50_diff']=get(arm,'all','all50','B_kN').mean()-get('B11','all','all50','B_kN').mean()
        dec.append(dict(arm=arm,seeds=len(seeds[arm]),reference_pairs=1836,distinct_candidate_keys=len(seeds[arm])*18*34,new_fail=0,
          gain_median=np.median(gain),improved=int((gain>0).sum()),**guard,D=bool(D) if len(seeds[arm])==3 else 'descriptive_only',lo=ci['lo'],hi=ci['hi'],
          **checks,engineering_nonworse=bool(max(checks.values())<=0)))
    save('decision.csv',dec);save('decision_by_seed.csv',dec_seed)
    c=full('condition.csv');select=c[c.phase=='fixed']
    ct=[]
    for (a,name),g in select.groupby(['arm','condition']):
        for key,z in [('both',g),*list(g.groupby('key'))]:
            ct.append(dict(arm=a,condition=name,key=key,n=len(z),parents=z.tag.nunique(),hits=z.joint.sum(),**z[['original_E','u','N','R','E','B_kN','delta_E','delta_u','delta_N','delta_R','added_AE_kN']].mean().to_dict()))
    save('condition.csv',ct)
    rr=[]
    for (na,nb) in contrasts:
        for name,g in select.groupby('condition'):
            for q in ('E','u','N','R','B_kN','delta_E'):
                x,y=[g[g.arm==n].groupby('tag')[q].mean().sort_index() for n in (na,nb)]
                assert len(x)==len(y)==9 and list(x.index)==list(y.index)
                v=(x-y).to_numpy();rng=np.random.default_rng(3104)
                bs=v[rng.integers(0,9,size=(2000,9))].mean(1)
                rr.append(dict(reference=na,candidate=nb,condition=name,metric=q,reference_mean=x.mean(),candidate_mean=y.mean(),
                    delta=v.mean(),n=9,better=(v>0).sum(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),scheme='paired_unstratified_one_per_cell'))
    save('condition_paired.csv',rr)
    topo=pd.concat([pd.read_csv(w/'topology.csv') for w in folders[1:]],ignore_index=True)
    u=[];topo['group']=topo.key.replace({'A':'band','B':'band'})
    for (a,f,side),g in topo.groupby(['arm','family','side']):
        for band,z in [('all',g),*list(g.groupby('band'))]:
            z0=z.groupby('group')[['u','N','R','E','B_kN','resU','resN']].mean()
            u.append(dict(arm=a,family=f,side=side,band=band,parents=z.parent.nunique(),n=len(z),hits=z.joint.sum(),**z0.mean().to_dict(),
              pooled_E=z.E.mean(),worst=z.E.max(),worst_tag=z.loc[z.E.idxmax()].tag))
    save('topology.csv',u)
    print('D\n',pd.DataFrame(dec).round(5).to_string(index=False))
    print(summary[(summary.seed=='mean')&(summary.scope=='all')&summary.arm.isin(arms2)&summary.group.isin(['inner','template','local','all50'])][['arm','group','n','E','u','N','R','B_kN','resU','resN','hits']].round(5).to_string(index=False))
    assert abs(get('B11','ID','inner','E').mean()-.17006631369482186)<1e-12
    print(pd.DataFrame(u).query("side=='primary' and band=='all'").round(4).to_string(index=False))
if __name__=='__main__':
    if '--net-only' in sys.argv:folders=folders[:2]
    summary()
