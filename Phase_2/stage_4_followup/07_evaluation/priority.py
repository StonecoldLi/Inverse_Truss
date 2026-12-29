"""Post-hoc audit of the CLI review queue. No threshold fitting or model changes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from response import *
def go():
    rows=[];bad=[];pairs=[]
    for r in devbook():
        t=r['tag'];xx,ids,keys,Y=devget(r);F,C=basic(xx)
        ids={k:v.astype(np.int64) for k,v in ids.items() if k in ('node_ids','member_ids')}
        case=Case(dict(xx,F=F),ids,coeffs()[0],keys[:30],C,{},None,{})
        y=[z[:30] for z in Y];truth=audit_response(case,y,'fe')
        j=np.arange(len(y[1][0]))
        for arm in ('B11','GNN','V4','V64','Learned'):
            for s in SEEDS if arm not in ('V4','V64') else (0,):
                path=DEV/'predictions'/t/f'B11_{s}_20000.npz' if arm=='B11' else (NET if arm=='GNN' else BAS)/'responses'/t/f'{arm}_{s}.npz'
                z=load(path);p=[q[:30] for q in vals(z)]
                a=audit_response(case,p,arm);priority=a['priority']
                crit=truth['critical'];N=y[1]
                H=dict(**meta(t),arm=arm,seed=s,bars=len(priority),select_count=priority.sum(),fraction=priority.mean(),
                    true_count=truth['priority'].sum(),recall=priority[truth['priority']].mean(),
                    precision=truth['priority'][priority].mean(),critical_recall=np.mean([priority[k].mean() for k in crit]),
                    same_load_critical=np.mean([len(np.intersect1d(k,g))/len(k) for k,g in zip(crit,a['critical'])]))
                losses=[]
                for q,h in [(1,'T'),(-1,'C')]:
                    fe=q*N/1000;model=q*p[1]/1000
                    idx=model.argmax(0);pos=fe.max(0)>0
                    miss=pos&~priority
                    L=np.where(pos,fe.max(0)-fe[idx,j],0)
                    k=L.argmax();w=(L*miss).argmax()
                    H.update({h+'_'+key:value for key,value in dict(max_L=L[k],max_id=ids['member_ids'][k],
                         max_captured=int(priority[k]) if L[k]>1e-9 else '',
                         missed_id=ids['member_ids'][w] if L[w]>0 and miss[w] else '',largest_missed=(L*miss).max(),
                         loss_fraction=L[priority].sum()/L.sum() if L.sum()>1e-9 else '').items()})
                    losses.append(L)
                    if L[w]>0 and miss[w]:
                        bad.append(dict(**meta(t),arm=arm,seed=s,sign=h,id=ids['member_ids'][w],L_kN=L[w],
                            picked=keys[idx[w]],wanted=keys[fe[:,w].argmax()],pred_kN=model[idx[w],w],true_kN=fe[:,w].max()))
                under=np.maximum(0,np.maximum(-N,0)-np.maximum(-p[1],0))/1.e3
                peak=under.max(0);mask=~priority
                H.update(max_pressure_error=peak.max(),max_missed_pressure_error=peak[mask].max(),max_pressure_id=ids['member_ids'][peak.argmax()])
                rows.append(H)
    table(EVAL/'priority.csv',rows);table(EVAL/'unflagged.csv',bad)
    summary=[]
    for arm in ('B11','GNN','V4','V64','Learned'):
        g=[r for r in rows if r['arm']==arm]
        a=dict(arm=arm,graphs=30,predictions=len(g))
        for k in ('fraction','recall','precision','critical_recall','same_load_critical','T_max_captured','C_max_captured','T_loss_fraction','C_loss_fraction'):
            v=[q[k] for q in g if q[k]!='']
            a[k]=np.mean(v) if v else ''
        for k in ('T_largest_missed','C_largest_missed','max_pressure_error','max_missed_pressure_error'):
            a[k]=max(q[k] for q in g)
        summary.append(a)
    table(EVAL/'priority_summary.csv',summary)
    print('verified',len(rows),'sets,',len(bad),'unmarked worst-direction rows')
if __name__=='__main__':go()
