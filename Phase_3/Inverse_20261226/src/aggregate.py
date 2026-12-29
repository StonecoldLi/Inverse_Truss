from evaluate import *
from plans import families,pct
from contrasts import classify
def aggregate():
 cached={};vals=[];allrows=[];expense=[];select=[];levels=[];arms=[]
 for f in families:
  by={}
  for name in ('grid_'+f,'val_'+f,'further_'+f):
   p=OUT/'runs'/name
   if not (p/'summary.csv').is_file():continue
   spec=readj(p/'start.json')['plan']['spec']
   graph=readt(p/'by_graph.csv')
   for j in readt(p/'summary.csv'):
    k=j['config'];q=spec[k];cost=[int(a['cost']) for a in graph if a['config']==k];nst=[int(a['stations']) for a in graph if a['config']==k]
    v=dict(family=f,batch=name,arm=q.get('arm','R'),axes=q['axes'],pct=q['pct'],sd=q.get('sd',1.25),min_cost=min(cost),max_cost=max(cost),min_stations=min(nst),max_stations=max(nst),**j)
    allrows.append(v)
    if name.startswith('grid_'):continue
    by[k]=v
  n=len(by)
  for k,j in by.items():
   l,u=cp(int(j['hits3']),int(j['nd']),.05/(4*n));a,b=cp(int(j['fa']),int(j['nh']),.05/(4*n))
   v=dict(**j,confirm_lo=l,confirm_hi=u,confirm_alo=a,confirm_ahi=b,confirm_joint=int(b<=.05 and l>=.80),confirm_n=n)
   vals.append(v)
  for arm,axis in [('R','Z'),('R','XYZ')]+([('P_opt','XYZ')] if f=='cyl' else []):
   cand=sorted([j for j in vals if j['family']==f and j['arm']==arm and j['axes']==axis and j['sd']==1.25],key=lambda j:j['pct'])
   if cand:
    ok=[j for j in cand if j['confirm_joint']]
    select.append(dict(status='supported' if len(ok) else 'none',**(ok[0] if ok else cand[-1])))
  p=OUT/f'runs/levels_{f}'
  if not (p/'summary.csv').exists():continue
  spec=readj(p/'start.json')['plan']['spec']
  for k,c in spec.items():
   tally={}
   for g in families[f]:
    z=one(p,g,k);
    if g not in cached:cached[g]=classify(model(g))
    cls,stress=cached[g]
    for a in [.10,.25,.50,.80,.99]:
     for h in ('all','stress_lt10','stress_10to20','stress_ge20'):
      o=(z.y.d==a)&cls[h][z.y.t]
      tally.setdefault((a,h),np.zeros(4,int));tally[a,h]+=np.array([o.sum(),z.o.alarm[o].sum(),z.hit[o].sum(),z.right[o].sum()])
   for (a,h),(n,al,k3,k1) in tally.items():
    l,u=cp(k3,n)
    levels.append(dict(family=f,arm=k,axes=c['axes'],pct=c['pct'],sd=c['sd'],d=a,group=h,n=n,alarm=al,hits=k3,first=k1,R3=k3/n if n else np.nan,lo=l,hi=u))
 tab(OUT/'tables/coverage.csv',allrows);tab(OUT/'tables/confirmed.csv',vals);tab(OUT/'tables/first_supported.csv',select);tab(OUT/'tables/precision_levels.csv',levels)
def actual_cost(batch,q,entry,field):
 # Original sealed arm tables count the sufficient statistics of repeated observations.
 if batch=='frames':
  a=q['spec'][entry['config']]
  factor=(a['pairs']+1)*.5 if a['shared'] else a['pairs']
  val=float(entry[field])*factor
  entry[field]=int(val) if field=='cost' else val
 return entry
def unified():
 res=[];a=[];b=[]
 for r in sorted((OUT/'runs').iterdir()):
  if not (r/'sealed.json').exists():continue
  q=readj(r/'start.json')['plan']
  for t in readt(r/'summary.csv'):
   x=dict(batch=r.name,**t);res.append(actual_cost(r.name,q,x,'mean_cost'))
  tim=readt(r/'timing.csv')
  a.append(dict(batch=r.name,key=q['key'],graphs=len(q['graphs']),configs=len(q['spec']),cal=q['n'][0],health=q['n'][1],damage=q['n'][2],model_cases=sum(int(w['n']) for w in tim),infer_s=sum(float(w['solver_s']) for w in tim),failures=len(readj(r/'submitted.json')['failures']),actions_sha=sha(r/'sealed.json')))
  assert a[-1]['model_cases']==sum(q['n'])*len(q['spec'])
  for u in readt(r/'by_graph.csv'):b.append(actual_cost(r.name,q,dict(batch=r.name,**u),'cost'))
 rr=readt(OUT/'tables/repeats.csv')
 for row in rr:
  # Separate stored two-mean cost from original frame acquisition cost.
  row['mean_two_stat_cost']=next(float(t['mean_cost']) for t in readt(OUT/'runs/frames/summary.csv') if t['config']==row['config'])
  row['mean_cost']=row['mean_read']
  lookup=next(t['mean_cost'] for t in res if t['batch']=='frames' and t['config']==row['config'])
  assert abs(float(row['mean_read'])-float(lookup))<1e-6
 tab(OUT/'tables/repeats.csv',rr)
 tab(OUT/'tables/rates.csv',res);tab(OUT/'tables/experiments.csv',a);tab(OUT/'tables/structure_rates.csv',b)
def learning():
 T0=readt(OUT/'runs/learning/summary.csv');rows=[]
 for k in ['B','closed','shrink','zero','coupled_phys','coupled_frozen','coupled_U','coupled_D','coupled_J','direct_frozen','direct_U','direct_D','direct_J']:
  a=[q for q in T0 if q['model'].startswith(k)]
  v=dict(model=k,seeds=len(a))
  for m in ['alpha','hits','correct','R3','mae','L1','z','ms','opposed','relative_total','relative_delta','jac_rel']:
   if a[0][m]!='':
    x=list(map(float,[q[m] for q in a]))
    v[m]=np.mean(x);v[m+'_min']=min(x);v[m+'_max']=max(x)
  rows.append(v)
 tab(OUT/'tables/learning.csv',rows)
 u=OUT/'runs/learning';s=[]
 for g in range(25,55):
  a=get(u/f'predictions/B_{g}.npz')
  s.append(dict(g=g,total=len(a.token),shortened=np.any(a.pool==0,axis=1).sum(),minpool=(a.pool!=0).sum(1).min()))
 tab(OUT/'audit/short_pools.csv',s)
if __name__=='__main__':aggregate();unified();learning()

