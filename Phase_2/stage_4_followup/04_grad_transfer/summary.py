"""All sensitivity contrasts are aggregated at the level of nine development parents."""
from pathlib import Path
import json,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/(n+'.csv'))
def save(n,x):pd.DataFrame(x).to_csv(D/(n+'.csv'),index=False,encoding='utf-8-sig')
def contrast(tab,group,pairs,metric,extra):
    rows=[]
    for g,s in tab.groupby(group):
        if not isinstance(g,tuple):g=(g,)
        for a,b in pairs:
            for key in metric:
                z=s.pivot(index='tag',columns='arm',values=key)[[a,b]].dropna()
                if z.empty:continue
                v=z[a]-z[b];n=len(v);boot=np.random.default_rng(3104).integers(n,size=(2000,n))
                lo,hi=np.quantile(v.to_numpy()[boot].mean(1),[.025,.975])
                rows.append(dict(**dict(zip(group,g)),reference=a,candidate=b,metric=key,n=n,baseline=z[a].mean(),proposal=z[b].mean(),
                     delta=v.mean(),lo=lo,hi=hi,**extra))
    return rows
def main():
    G=read('gradient');R=read('responses');P=read('pair_scores');K=read('rank_check');F=read('fd');U=read('far_space')
    assert len(K)==436 and len(P)==109*2*17 and len(R)==218*2*17 and len(G)==9*2*17
    assert not R.duplicated(['tag','mode','range','arm','seed','member']).any()
    assert np.isfinite(R[['truth_mm','pred_mm','z_error']]).all().all()
    keys=['arm','mode','tag','seed']
    G=G.merge(U[keys+['orth_full','far_error','near_error','far_share']],on=keys,validate='one_to_one')
    by=G.groupby(keys[:-1],as_index=False).mean(numeric_only=True)
    metrics=['rel','cosine','magnitude','top10','orth_full','near_error','far_error']
    sums=by.groupby(['mode','arm'])[metrics].median().reset_index()
    save('gradient_summary',sums);save('gradient_parent',by)
    pairs=[('B11','GNN'),('B11','V4_new'),('B11','Learned_new'),('GNN','Learned_new'),('V4_new','Learned_new'),
        ('V64_new','Learned_new')]+[(q+'_fix',q+'_new') for q in ('V4','V64','Learned')]
    comparisons=contrast(by,['mode'],pairs,metrics,dict(group='gradient'))
    # Per-parent means for each seed. Each graph has 6 pairs in each distance class; historical pair kept separate.
    prog=[];single=[]
    R['err2']=(R.truth_mm-R.pred_mm)**2;R['den2']=R.truth_mm**2
    for (a,m,b),z in R.groupby(['arm','mode','range']):
        p=P[(P.arm==a)&(P['mode']==m)&(P['range']==b)]
        ok=p[p.fe_distinct==1]
        h=z[z.valid==1]
        agg=z.groupby(['tag','seed'])[['err2','den2']].sum()
        v=np.sqrt(agg.err2/agg.den2)
        for (t,s),j in z.groupby(['tag','seed']):
            q=ok[(ok.tag==t)&(ok.seed==s)]
            single.append(dict(arm=a,mode=m,band=b,tag=t,seed=s,sign=j.sign.mean(),rel=v[t,s],abs_error_mm=j.abs_error_mm.mean(),
                z_error=j.z_error.mean(),z_rmse_um=j.z_rmse_um.mean(),B_kN=j.B_kN.mean(),ordered=q.ordered.mean(),distinguished=q.pred_distinct.mean()))
        prog.append(dict(arm=a,mode=m,band=b,graphs=z.tag.nunique(),seeds=z.seed.nunique(),cases=len(z),valid=len(h),matches=int(h.sign.sum()),
            sign=h.sign.mean(),amp_med=h.amp_error.median(),signed_med=h.signed_error.median(),amp_p95=h.amp_error.quantile(.95),
            abs_mm=z.abs_error_mm.mean(),rel_rms=v.mean(),z_error=z.z_error.mean(),z_um=z.z_rmse_um.mean(),B_kN=z.B_kN.mean(),
            pairs=len(p),FE_distinct=len(ok),distinguished=int(ok.pred_distinct.sum()),dist_rate=ok.pred_distinct.mean(),ordered=int(ok.ordered.sum()),order_rate=ok.ordered.mean()))
    U=pd.DataFrame(prog);save('response_summary',U)
    X=pd.DataFrame(single).groupby(['arm','mode','band','tag'],as_index=False).mean(numeric_only=True)
    save('response_parent',X);save('history',R[R['range']=='history'])
    comparisons+=contrast(X[X.band!='history'],['mode','band'],pairs,['rel','sign','abs_error_mm','z_error','z_rmse_um','B_kN','ordered','distinguished'],dict(group='increment'))
    save('paired',comparisons)
    test=pd.read_csv(D.parent/'07_evaluation/decision.csv',dtype={'D':str})
    info=[]
    for a,b in [('GNN','GNN'),('Learned','Learned_new')]:
        row=test[test.arm==a].iloc[0];q=sums[(sums.arm==b)&(sums['mode']=='M')].iloc[0]
        u=U[(U.arm==b)&(U['mode']=='M')&(U.band=='far')].iloc[0]
        test1=u.dist_rate>.5;test2=(row.D=='True' and row.lo>0 and row.new_fail==0 and row.engineering_nonworse);test3=q.rel>.3 or q.cosine<.90
        info.append(dict(arm=a,separates=bool(test1),distinct_fraction=float(u.dist_rate),correct_order=float(u.order_rate),D_and_guards=bool(test2),
            M_median_relative=float(q.rel),M_median_cosine=float(q.cosine),gradient_gap=bool(test3),trigger=bool(test1 and test2 and test3)))
    data=dict(condition=info,run4B=any(k['trigger'] for k in info),basis='C06 fixed force; seed mean per graph, nine-graph median',
        rank_check_records=len(K),max_rank_u=float(K.u_rel.max()),max_rank_N=float(K.N_rel.max()),max_rank_R=float(K.R_rel.max()),
        max_delta_abs_m=float(K.delta_abs.max()),min_denominator=float(K.denom.min()),max_fd_scaled=float(F[F.h==2.e-5].scaled.max()))
    (D/'trigger.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    print(sums[sums['mode']=='M'].round(5).to_string(index=False))
    print(U[(U['mode']=='M')&(U.band=='far')][['arm','sign','amp_med','rel_rms','z_error','FE_distinct','distinguished','ordered']].round(5).to_string(index=False))
    print(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':main()
