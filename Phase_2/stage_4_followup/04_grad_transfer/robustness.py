"""Sensitivity of paired estimates to a single linearly reproducible transfer load. Resample whole parents."""
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
p=pd.read_csv(D/'transfer_projection.csv').query("comparison=='Hplus_geometry'")[['tag','key','projected_rel']]
z=pd.read_csv(D/'transfer_cases.csv').query("band!='history'").merge(p,on=['tag','key'],validate='many_to_one')
z['z_err2']=z.z_err_m**2;z['z_true2']=z.z_norm_m**2
cols=['z_rel','z_rmse_um','rmse_N','B_N','isolate_rmse_N','isolate_B_N','z_err2','z_true2']
rows=[]
for group,x in [('complete',z),('novel26',z[z.projected_rel>1e-10]),('omit_one_structure',z[z.tag!='dev_C2_S1_01']),('oblique_and_eccentric',z[z.key!='half'])]:
    a=x.groupby(['tag','arm','seed'],as_index=False)[cols].mean()
    a['z_pooled']=np.sqrt(a.z_err2/a.z_true2)
    b=a.groupby(['tag','arm'],as_index=False)[cols+['z_pooled']].mean()
    for metric in [*cols[:-2],'z_pooled']:
        c=b.pivot(index='tag',columns='arm',values=metric);v=c.Delta-c.Adjoint
        n=len(v);samp=np.random.default_rng(3104).integers(n,size=(2000,n))
        lo,hi=np.quantile(v.to_numpy()[samp].mean(1),[.025,.975])
        rows.append(dict(group=group,graphs=n,keys=x[['tag','key']].drop_duplicates().shape[0],metric=metric,
            baseline=c.Delta.mean(),adjoint=c.Adjoint.mean(),delta=v.mean(),lo=lo,hi=hi))
df=pd.DataFrame(rows)
df.to_csv(D/'transfer_robustness.csv',index=False,encoding='utf-8-sig')
print(df[df.metric.isin(['z_rel','B_N','z_pooled'])].round(5).to_string(index=False))
