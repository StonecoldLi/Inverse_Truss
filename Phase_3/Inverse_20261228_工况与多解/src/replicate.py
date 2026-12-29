"""B7 balancing repeat counts and station counts for practical six-condition screening."""
from station_search import a1
from limit_test import run
from nested import *
def shortlist(pop):
 t=time.perf_counter();pools=J(R/'one_station.json')
 def evaluate_one(d,n,seed):
  z=setting(d);z.noise_width=d['noise_width']
  f=Reduced(z);cfg=dict(n0=n,n2=n,pop=seed)
  sc=('clean','drift')
  cut=max(cut96(evaluate(z,f,cfg,q,0)['score'])for q in sc)
  r=[]
  for q in sc:
   o=evaluate(z,f,cfg,q,2);i=cases(z,n,seed,q,2).i
   r.append(np.mean((o['score']>cut)&(o['pre']==i[:,None]+1).any(1)))
  return dict(**d,seed=seed,n_pilot=n,cut=cut,r3=min(r),clean=r[0],drift=r[1])
 out=[]
 for r in [8,16]:
  pool=[evaluate_one(d,2500,pop)for d in pools if d['r']==r]
  out.extend(pool)
  sel=sorted(pool,key=lambda v:-v['r3'])[:8]
  extra=[evaluate_one({k:x for k,x in v.items()if k in pools[0]},18000,pop+1)for v in sel]
  out.extend(extra)
  print(r,len(pool),max(v['r3']for v in extra),round(time.perf_counter()-t,2),flush=True)
 dum(R/'one_station_trials.json',out)
 return out
def lock():
 f=R/'one_station_trials.json'
 a=J(f)if f.exists()else shortlist(137)
 w={r:max((v for v in a if v['r']==r and v['seed']==138),key=lambda q:q['r3'])for r in [8,16]}
 entries=[];seen=set()
 def add(layout,group):
  d=layout;key=(d['g'],d['r'],d['eta'],tuple(d['load_nodes1']),tuple(d['stations1']))
  if key in seen:return
  seen.add(key)
  entries.append(dict(key='B7_'+str(len(entries)+1).zfill(3),arm=group,**d))
 for g,p in zip(anchors,[66,30,22,2]):
  row=pick(J(L/'B5.json')['designs'],g=g,p=p)
  m,s,l,*_=parse(row)
  for eta in [0.,.1]:
   for r,q in [(8,p),(16,p//2)]:
    z=Design(m,9.95,1.25*math.sqrt(1+(r-1)*eta),'XYZ',r,8)
    d=z.asdict(s[:q],l)
    add(dict(noise_width=p*3,eta=eta,frame_sd=1.25,**d),'split')
 for eta in [0.,.1]:
  for r in [8,16,32,64]:
   k=8 if r==8 else 16
   st,ld=indices(stage(100),w[k])
   d=a1(st,r,eta,ld)
   add(d,'sweep')
 plan=dict(pop=140,n0=50000,n1=40000,n2=60000,M=len(entries)*12,qt=.96,main='track',ties=1.e-8,designs=entries)
 dest=L/'B7.json'
 if not dest.exists():dum(dest,plan)
 else:assert J(dest)==plan
 tab(K/'B7_独立预试汇总.csv',[dict(r=r,n_initial=sum(i['r']==r and i['seed']==137 for i in a),n_refined=8,site=v['stations1'][0],loads=' '.join(map(str,v['load_nodes1'])),design_score=v['r3']) for r,v in w.items()])
 print('locked B7',len(entries),plan['M'],digest(dest),flush=True)
if __name__=='__main__':
 if not (L/'B7.json').exists():lock()
 if 'lock'not in sys.argv[1:]:run('B7')
