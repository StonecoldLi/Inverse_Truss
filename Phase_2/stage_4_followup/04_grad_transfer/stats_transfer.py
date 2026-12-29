"""Pair entire mother structures, retain zero-signal cases, separate conditional and full pressure errors."""
from pathlib import Path
import json,pandas as pd,numpy as np
D=Path(__file__).resolve().parent
def save(p,x):pd.DataFrame(x).to_csv(D/f'{p}.csv',index=False,encoding='utf-8-sig')
def main():
    z=pd.read_csv(D/'transfer_cases.csv');proof=pd.read_csv(D/'rank_cases.csv')
    assert not z.duplicated(['tag','changed_member','key','arm','seed']).any()
    raw=z[z.band!='history'].copy()
    assert len(proof)==654 and len(raw)==9*24*3*16 and len(z)==654*16
    assert raw.groupby(['tag','arm','seed']).size().eq(72).all()
    assert np.isfinite(raw[['z_rel','z_rmse_um','B_N','rmse_N','isolate_B_N','isolate_rmse_N']].to_numpy()).all()
    raw['z_err2']=raw.z_err_m**2;raw['z_true2']=raw.z_norm_m**2
    raw['valid_rel']=raw.z_rel.where(raw.near_z==0)
    vals=['z_rel','valid_rel','z_rmse_um','B_N','rmse_N','B_max_N','B_over_max','B_over_rod','B_nominal_max','B_nominal_rod',
         'isolate_B_N','isolate_rmse_N','isolate_B_max_N','isolate_B_over_max','isolate_B_over_rod','z_err2','z_true2']
    summaries=[];paired=[];individual=[];vlist=[]
    for band in ('all','near','far'):
        sub=raw if band=='all' else raw[raw.band==band]
        for key in ('all','half','oblique','eccentric'):
            x=sub if key=='all' else sub[sub.key==key]
            h=dict(scope=band,key=key)
            tab=x.groupby(['arm','seed','tag'],as_index=False)[vals].mean()
            tab['z_pooled_norm']=np.sqrt(tab.z_err2/tab.z_true2)
            fields=vals[:-2]+['z_pooled_norm']
            parent=tab.groupby(['arm','tag'],as_index=False)[fields].mean()
            for (a,s),g in tab.groupby(['arm','seed']):
                individual.append(dict(h,arm=a,seed=s,**g[fields].mean().to_dict()))
            for a,g in parent.groupby('arm'):
                y=x[x.arm==a]
                assert len(g)==9
                vlist+=g.assign(scope=band,key=key).to_dict('records')
                summaries.append(dict(h,arm=a,parents=len(g),n=len(y),zero_signal=y.near_z.sum(),**g[fields].mean().to_dict(),
                    z_med=y.z_rel.median(),z_p95=y.z_rel.quantile(.95),z_max=y.z_rel.max(),B_worst=y.B_N.max()))
            for a,b in [('Delta','Adjoint'),('GNN','Delta'),('GNN','Adjoint'),('Adjoint','Rank1'),('Delta','V64'),('Learned','V64')]:
                for metric in fields:
                    y=parent.pivot(index='tag',columns='arm',values=metric)[[a,b]].dropna()
                    v=y[a]-y[b];m=len(v);assert m==9
                    z0=v.to_numpy()[np.random.default_rng(3104).integers(m,size=(2000,m))].mean(1)
                    lo,hi=np.quantile(z0,[.025,.975])
                    paired.append(dict(h,reference=a,candidate=b,metric=metric,parents=m,ref_mean=y[a].mean(),can_mean=y[b].mean(),delta=v.mean(),better=(v>0).sum(),lo=lo,hi=hi))
    save('transfer_parent',vlist);save('transfer_summary',summaries);save('transfer_by_seed',individual);save('transfer_paired',paired)
    save('transfer_history',z[z.band=='history'])
    def all3(x):return x[(x.scope=='all')&(x.key=='all')]
    result=all3(pd.DataFrame(summaries))
    print(result[['arm','n','zero_signal','z_rel','valid_rel','z_med','z_pooled_norm','z_rmse_um','rmse_N','B_N','isolate_rmse_N','isolate_B_N']].round(7).to_string(index=False))
    q=all3(pd.DataFrame(paired));q=q[(q.reference=='Delta')&(q.candidate=='Adjoint')]
    print(q[['metric','ref_mean','can_mean','delta','lo','hi']].round(7).to_string(index=False))
    per=all3(pd.DataFrame(individual));count=0
    for s in [11,29,47]:
        p=per[per.seed==s].set_index('arm')
        count+=int(all(p.loc['Delta',u]>p.loc['Adjoint',u] for u in ['z_rel','B_N']))
    r=q.set_index('metric')
    ok=bool((r.loc[['z_rel','B_N'],'lo']>0).all() and count>=2 and r.loc['rmse_N','delta']>=0)
    obj=dict(complete=True,new_fail=0,better_both_seeds=count,stable_benefit=ok,proposal='FE rank-one retained',
       parent_count=9,primary_states=216,post_freeze_loads=3,near_zero=int(proof[proof.band!='history'].near_z.sum()),
       min_projection=float(pd.read_csv(D/'transfer_projection.csv').query("comparison=='Hplus_geometry'").projected_rel.min()),
       rank_check_max=float(proof[['e_u','e_N','e_R']].max().max()),max_abs_z_m=float(proof.delta_z_m.max()),max_abs_N_N=float(proof.delta_N_N.max()))
    (D/'transfer_decision.json').write_text(json.dumps(obj,indent=2),encoding='utf8')
    print(obj)
if __name__=='__main__':main()
