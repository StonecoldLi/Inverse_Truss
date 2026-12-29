"""Paired tie-aware peak location and actual displacement consequence. Preserve the original identifier metric."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
def main():
    detail=[];stats=[];contrast=[]
    for r in devbook():
        t=r['tag'];x,ids,keys,Y=devget(r);node=ids['node_ids'].astype(int);p=x['xyz_m']
        def peaks(y):
            z=np.zeros_like(x['F']);z[:,x['free']]=y[0];mag=abs(z[:,2::3]);top=mag.max(1)
            tie=mag>=(top-np.maximum(1e-12,1e-8*top))[:,None]
            idx=np.where(tie,node[None,:],np.iinfo(np.int64).max).argmin(1)
            return mag,top,tie,idx
        V,top,sets,chosen=peaks(Y)
        for a in ('B11','GNN','V4','V64','Learned'):
            for s in ((0,) if a in ('V4','V64') else SEEDS):
                file=DEV/'predictions'/t/f'B11_{s}_20000.npz' if a=='B11' else (NET if a=='GNN' else BAS)/'responses'/t/f'{a}_{s}.npz'
                pred,est,w,I=peaks(vals(load(file)))
                for j,key in enumerate(keys):
                    dist=norm(p[sets[j]]-p[I[j]],axis=1).min()
                    detail.append(dict(**meta(t),key=key,slot=j,arm=a,seed=s,FE_peak_mm=top[j]*1e3,pred_peak_mm=est[j]*1e3,
                        hit=int(sets[j,I[j]]),pairs=sets[j].sum(),fe_id=node[chosen[j]],pred_id=node[I[j]],representative_m=norm(p[chosen[j]]-p[I[j]]),
                        nearest_m=dist,FE_at_pred_mm=V[j,I[j]]*1e3,location_loss_mm=(top[j]-V[j,I[j]])*1e3,
                        value_error_mm=(est[j]-top[j])*1e3))
    table(EVAL/'peak_refined.csv',detail)
    ts=sorted(set(r['tag'] for r in detail));scores={}
    for label,inds in [('template',range(30)),('inner',[34,35,38,39]),('local',range(42,46))]:
        for a in ('B11','GNN','V4','V64','Learned'):
            xx=[r for r in detail if r['arm']==a and r['slot'] in inds]
            K=['hit','representative_m','nearest_m','location_loss_mm','value_error_mm']
            z=np.array([[r[k] for k in K] for r in xx])
            stats.append(dict(group=label,arm=a,n=len(xx),ties=sum(r['pairs']>1 for r in xx),**dict(zip(K,z.mean(0))),
                    q95_dist=np.quantile(z[:,2],.95),q95_loss_mm=np.quantile(z[:,3],.95),max_loss_mm=z[:,3].max(),
                    mae_peak_mm=np.abs(z[:,4]).mean()))
            scores[a,label]={q:np.array([np.mean([r[q] for r in xx if r['tag']==t]) for t in ts]) for q in K}
        for a,b in [('B11','GNN'),('B11','Learned'),('GNN','V64'),('V4','V64'),('GNN','Learned'),('V64','Learned')]:
            for q in ('nearest_m','location_loss_mm'):
                r=scores[a,label][q];p=scores[b,label][q];v=r-p
                lo,hi=np.quantile(v[bootstrap(ts)].mean(1),[.025,.975])
                contrast.append(dict(group=label,reference=a,candidate=b,metric=q,base=r.mean(),new=p.mean(),delta=v.mean(),lo=lo,hi=hi))
    table(EVAL/'peak_summary.csv',stats);table(EVAL/'peak_paired.csv',contrast)
    p=read(EVAL/'performance.csv')
    for h in stats:
        r=next(r for r in p if r['arm']==h['arm'] and r['seed']=='mean' and r['group']==h['group'] and r['scope']=='all')
        assert abs(h['hit']-float(r['peak_hit']))<1e-10 and abs(h['representative_m']-float(r['dist_m']))<1e-9
    print('checks',len(stats),'case records',len(detail))
if __name__=='__main__':main()
