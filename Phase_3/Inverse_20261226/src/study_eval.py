from study import *
from evaluate import cp,boot
from loads import validation
def evaluate():
 z=readj(R/'action_receipt.json')
 assert z=={p.name:sha(p) for p in (R/'actions').glob('*.npz')}
 models=list(readj(R/'thresholds.json'));rows=[];pairs=[];su=[]
 efforts={(int(r['g']),r['model']):r for r in readt(R/'effort.csv')}
 for g in cfg['graphs']:
  M=model(g);S=validation(M);v=M.V[M.z].T
  y=get(R/f'private/{g}.npz');D=y.st==2;Hh=y.st==1;t=y.t.clip(0)
  p=get(R/f'predictions/B_{g}.npz');pool=D&(p.pool==y.t[:,None]+1).any(1);by={}
  ct=y.d/(1-M.rho[t]*y.d)
  for k in models:
   a=get(R/f'actions/{k}_{g}.npz')
   assert np.array_equal(a.token,y.token)
   hit=D&(a.issued==y.t[:,None]+1).any(1);right=D&(a.pick==y.t+1);wrong=D&(a.pick>0)&~right
   w=(a.pick-1).clip(0);ch=a.d/(1-M.rho[w]*a.d);zloss=[]
   for i in range(3):
    e=v[w]*(ch*S.N[w,i])[:,None]-v[t]*(ct*S.N[t,i])[:,None]
    zloss.append(np.linalg.norm(e,axis=1)*1.e6/np.sqrt(e.shape[1]))
   delta=abs(a.d-y.d);loss=np.where(right,delta,y.d+a.d);rmse=np.mean(zloss,axis=0)
   by[k]=(hit,right,loss,rmse)
   e=efforts[g,k];tm=float(e['online_batch_s']);ref=float(efforts[g,'B']['online_batch_s'])
   total=tm+(ref if k!='B' and not k.startswith('direct') else 0.)
   rows.append(dict(g=g,model=k,n=D.sum(),health=Hh.sum(),fa=a.alarm[Hh].sum(),hits=hit.sum(),correct=right.sum(),wrong=wrong.sum(),abs_sum=delta[right].sum(),wrong_sum=a.d[wrong].sum(),L1=loss[D].mean(),z=rmse[D].mean(),zH=rmse[Hh].mean(),pool=pool.sum(),out=(D&~pool).sum(),in_wrong=(pool&wrong).sum(),in_deferred=(pool&(a.pick==0)).sum(),ms=1000*total/len(D),own_ms=1000*tm/len(D),**{k:v for k,v in e.items() if k in ('setup','relative_total','relative_delta','cos_med','opposed','jac_rel','accept')}))
  for k,ref in [(v,'closed') for v in models if v!='closed']+[(f'coupled_J{s}',f'coupled_D{s}') for s in (11,29,47)]:
   diff=[(a[D].astype(float)-b[D]).mean() for a,b in zip(by[k],by[ref])]
   pairs.append(dict(g=g,method=k,base=ref,**dict(zip(['R3','R1','L1','z'],diff))))
 for k in models:
  q=[u for u in rows if u['model']==k]
  s={v:sum(u[v] for u in q) for v in ('n','health','fa','hits','correct','wrong','abs_sum','wrong_sum','pool','out','in_wrong','in_deferred')}
  fl,fu=cp(s['fa'],s['health']);lo,hi=cp(s['hits'],s['n'])
  w={v:np.mean([float(u[v]) for u in q]) if q[0][v] else '' for v in ('L1','z','zH','relative_total','relative_delta','cos_med','opposed','jac_rel','accept')}
  su.append(dict(model=k,**s,R3=s['hits']/s['n'],lo=lo,hi=hi,alpha=s['fa']/s['health'],alo=fl,ahi=fu,mae=s['abs_sum']/s['correct'] if s['correct'] else '',wrong_mean=s['wrong_sum']/s['wrong'] if s['wrong'] else '',ms=np.median([u['ms'] for u in q]),own_ms=np.median([u['own_ms'] for u in q]),**w))
 bootrows=[]
 for m,b in dict.fromkeys((a['method'],a['base']) for a in pairs):
  for v in ['R3','R1','L1','z']:
   d,l,h=boot([a[v] for a in pairs if a['method']==m and a['base']==b],801)
   bootrows.append(dict(method=m,base=b,metric=v,delta=d,lo=l,hi=h))
 for name,data in [('summary',su),('by_graph',rows),('paired_graph',pairs),('contrasts',bootrows)]:tab(R/f'{name}.csv',data)
if __name__=='__main__':evaluate()
