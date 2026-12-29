from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from check_archive import check
def compact():
    result=check();dump(BASE/'audit.json',result)
    env=read(BASE/'envelope.csv'); rec=read(BASE/'work.csv')
    a=defaultdict(list);cols=['E','u','N','R','B_kN','p_rmse_kN','max_under_kN','peak_hit','dist_m','joint','resN','resU','const','react']
    keys={f'C{i:02}' for i in range(1,31)}
    with open(BASE/'scores.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['key'] in keys:a[r['arm']].append([float(r[q]) for q in cols])
    report=[];v=[]
    for arm,arr in a.items():
        m=np.array(arr);d=dict(zip(cols,m.mean(0)));n=len(m)
        rec0=[r for r in rec if r['arm']==arm]
        eta=np.median([np.mean([float(w['eta']) for w in rec0 if w['tag']==tag]) for tag in sorted(set(t['tag'] for t in rec0))])
        z=dict(arm=arm,n=n,**d,hit_joint=int(m[:,cols.index('joint')].sum()),miss=int(n-m[:,cols.index('peak_hit')].sum()),p95_dist=np.quantile(m[:,cols.index('dist_m')],.95),
         eta=eta,neg=sum(int(w['negative']) for w in rec0),npairs=len(rec0),negparents=len(set(w['tag'] for w in rec0 if w['negative']=='1')))
        for sign in ['T','C']:
            rs=[r for r in env if r['arm']==arm and r['sign']==sign]
            for q in ['hit','mean_L','p95_L','mae_env','mean_bias','mae_bias','mean_Lpos','p95_Lpos','max_Lpos','p95_loss_ratio']:
                z[sign+'_'+q]=np.mean([float(r[q]) for r in rs])
            worst=max(rs,key=lambda r:float(r['max_L']))
            z[sign+'_max_L']=float(worst['max_L'])
            v.append(worst)
        report.append(z)
    table(BASE/'summary.csv',report);table(BASE/'extremes.csv',v)
    for d in report:
        print(d['arm'],*[round(d[q],5) for q in ['E','B_kN','peak_hit','dist_m','resN','resU','eta','T_p95_L','C_p95_L','C_max_L']],d['hit_joint'])
    print(result)
if __name__=='__main__':compact()
