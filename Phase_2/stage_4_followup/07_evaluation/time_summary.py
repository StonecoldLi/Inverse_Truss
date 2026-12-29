"""Summarize medians within structures before pooling; provide paired whole-structure bootstrap intervals."""
from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
def read(k):return pd.read_csv(D/(k+'.csv'))
def save(k,d):pd.DataFrame(d).to_csv(D/(k+'.csv'),encoding='utf-8-sig',index=False)
def compare(ts):
    rng=np.random.default_rng(3104);cells={}
    for i,t in enumerate(ts):cells.setdefault(tuple(t.split('_')[1:3]),[]).append(i)
    assert len(ts)==2*len(cells)
    return np.column_stack([rng.choice(v,size=(2000,len(v))) for v in cells.values()])
def main():
    d=read('timing');assert len(d)==7*6*30 and d.direct_crosscheck.max()<1.e-9
    g=d.groupby(['tag','cohort','scale','arm'],as_index=False).median(numeric_only=True)
    v=[n for n in d.columns if n.endswith('_ms')]
    rows=[];pairs=[]
    for label,x in [('all',g),*list(g.groupby('cohort')),*list(g.groupby('scale'))]:
        for a,h in x.groupby('arm'):
            rows.append(dict(scope=label,arm=a,parents=len(h),**h[v].median().to_dict(),cold_p90=h.cold_ms.quantile(.9),
               warm_p90=h.warm_ms.quantile(.9),E_mean=h.E.mean(),hits=int(h.joint.sum()),total=len(h)*30))
        for m in ['cold_ms','warm_ms','cold_core_ms','warm_core_ms']:
            A=x.pivot(index='tag',columns='arm',values=m);idx=compare(A.index)
            for a in set(A.columns)-{'fe'}:
                diff=A.fe-A[a]
                st=np.median(diff.to_numpy()[idx],axis=1);lo,hi=np.quantile(st,[.025,.975])
                pairs.append(dict(scope=label,arm=a,metric=m,FE_minus_candidate=diff.median(),candidate_div_FE=(A[a]/A.fe).median(),
                     lo=lo,hi=hi,n=len(diff),faster=(diff>0).sum()))
    save('time_summary',rows);save('time_comparison',pairs);save('time_parents',g)
    files=read('time_files')
    assert len(files)==3*3*6
    fs=files.groupby(['tag','arm'],as_index=False).median(numeric_only=True)
    save('time_files_summary',fs)
    c=read('time_damage')
    assert len(c)==9*7
    by=c.groupby('tag').median(numeric_only=True)
    gain=by.full_ms-by.rank1_ms;ratio=by.full_ms/by.rank1_ms
    samp=np.random.default_rng(3104).integers(9,size=(2000,9));lo,hi=np.quantile(np.median(gain.to_numpy()[samp],axis=1),[.025,.975])
    summary=dict(parents=9,trials=7,states=24,full=by.full_ms.median(),rank1=by.rank1_ms.median(),
        median_ratio=ratio.median(),max_diff=c['diff'].max(),diff_ms=gain.median(),lo=lo,hi=hi)
    save('time_damage_summary',[summary])
    print(pd.DataFrame(rows).query("scope=='all'").round(4).to_string(index=False))
    print(fs.query("tag=='dev_F1_S3_01'").round(4).to_string(index=False))
    print(summary)
if __name__=='__main__':main()
