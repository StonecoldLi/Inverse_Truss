"""Single cross-method ledger, complementary paired topology comparisons and training cost book."""
from pathlib import Path
import json
import numpy as np,pandas as pd
E=Path(__file__).resolve().parent;R=E.parent
def get(f):return pd.read_csv(E/(f+'.csv'))
def save(n,x):pd.DataFrame(x).to_csv(E/(n+'.csv'),index=False,encoding='utf-8-sig')
def main():
    rows=[];tr=[]
    sc=get('performance').query("seed=='mean'");ti=get('time_summary').query("scope=='all'")
    ag=get('increments').query("scope=='all'")
    w=get('work').query("scope=='all'");en=get('regret').query("scope=='all'")
    for a in ['FE','B11','GNN','V4','V64','Learned']:
        p=sc[sc.arm==a].set_index(['scope','group']);cost=ti[ti.arm==a.lower()].iloc[0]
        r=dict(arm=a,params='-',**{'E_'+g+'_'+k:p.loc[g,k].E for g in ['ID','large','all'] for k in ['template','inner','snow','wind','local','coeff','point','patch','Y','all50']})
        if a in ['GNN','Learned']:r['params']=json.loads((R/('02_data_gnn' if a=='GNN' else '03_basis_v4')/'run_11.json').read_bytes())['parameters']
        q=p.loc['all','template']
        for k in ['u','N','R','n','hits','B_kN','peak_miss','dist_m','const','resN','resU','balance_R']:r[k]=q[k]
        for k in ['dW','dS','dY_W','dY_S']:r[k]=ag[(ag.arm==a)&(ag.key==k)].E.iloc[0]
        for s in ['T','C']:
            t=en[(en.arm==a)&(en.sign==s)].iloc[0]
            for k in ['hit','mean_L','p95_L','max_L','mae_bias']:r[s+'_'+k]=t[k]
        t=w[w.arm==a].iloc[0];r.update({k:t[k] for k in ['eta_median','neg_pairs','n_pairs']})
        for k in ['cold_ms','warm_ms','cold_core_ms','warm_core_ms']:r[k]=cost[k]
        r['timed_seed']=11 if a in ('B11','GNN','Learned') else 0
        r['E_timed']=cost.E_mean
        r['seeds']=3 if a in ('B11','GNN','Learned') else 1
        rows.append(r)
    save('comparison',rows)
    for a,d in [('GNN','02_data_gnn'),('Learned','03_basis_v4'),('Delta','04_grad_transfer/transfer'),('Adjoint','04_grad_transfer/transfer')]:
        for s in (11,29,47):
            p=R/d/f"{'run' if a in ['GNN','Learned'] else a}_{s}.json"
            o=json.loads(p.read_bytes())
            tr.append(dict(arm=a,**{k:o[k] for k in ['seed','step','presentations','parameters','dtype','seconds','peak_MiB','sha']}))
    save('training_cost',tr)
    z=pd.concat([pd.read_csv(R/k/'topology.csv') for k in ['02_data_gnn','03_basis_v4']])
    z['class']=z.key.replace({'A':'band','B':'band'})
    fields=['E','u','N','R','B_kN']
    x=z.groupby(['arm','family','parent','band','side','class'])[fields].mean().groupby(level=[0,1,2,3,4]).mean().reset_index()
    save('topology_parents',x)
    lines=[]
    meta=pd.read_csv(R.parent/'stage_3/05/sample52/families.csv').query("side=='primary'").set_index('parent')
    for family,subset in x.groupby('family'):
        parents=sorted(subset.parent.unique());assert len(parents)==12
        cells={}
        for i,t in enumerate(parents):
            g=meta.loc[t];key=(g.form,g.band) if family=='G1' else (g.band,)
            cells.setdefault(key,[]).append(i)
        assert all(len(c)>1 for c in cells.values())
        rng=np.random.default_rng(3104)
        idx=np.column_stack([rng.choice(c,size=(2000,len(c))) for c in cells.values()])
        pairs=[(a,'control',a,'primary') for a in subset.arm.unique()]
        if family=='G1':
            pairs+=[(a,s,b,s) for a,b in [('GNN','V64'),('GNN','Learned'),('V64','Learned'),('V4','V64'),('V4','Learned')] for s in ('control','primary')]
        for a,s,b,t in pairs:
            A=subset[(subset.arm==a)&(subset.side==s)].set_index('parent').reindex(parents)
            B=subset[(subset.arm==b)&(subset.side==t)].set_index('parent').reindex(parents)
            for m in fields:
                v=(A[m]-B[m]).to_numpy();assert np.isfinite(v).all()
                lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
                lines.append(dict(family=family,parents=len(v),reference=a,old=s,candidate=b,new=t,metric=m,baseline=A[m].mean(),estimate=B[m].mean(),
                           delta=v.mean(),improved=int((v>0).sum()),lo=lo,hi=hi))
    save('topology_paired',lines)
    print('arms',len(rows),'weights',len(tr),'matched topology contrasts',len(lines))
if __name__=='__main__':main()
