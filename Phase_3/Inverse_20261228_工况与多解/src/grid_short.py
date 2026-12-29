"""B26. Fixed joint rule on grids with at most 16 loading locations.
Uses the identical nuisance elimination and classification protocol as B25.
"""
from grid_long import *
from grid_shortlist import menus
def fingerprints():
 return {**sources(),**{k:digest(ROOT/'src'/(k+'.py')) for k in ('grid_short','grid_shortlist')}}
def register():
 cfg=L/'B26.json';assert not cfg.exists()
 fixed=K/'B26_短载序预选.csv';items=[]
 for i,u in enumerate(rows(fixed)):
  d=asdesign(u,'B26_'+str(i+1).zfill(3));x=setting(d)
  assert x.q in (2,4,8,16) and x.q*d['r']==64 and x.k==3+x.q+x.nz
  items.append(d)
 assert set((i['g'],i['k'],i['eta'])for i in items)==set(menus())and len(set(menus()))==18
 assert len(set((i['g'],i['k'],i['eta'],i['p'])for i in items))==len(items)
 p=dict(protocol=digest(L/'B26.md'),sources=fingerprints(),selection=digest(fixed),threshold=.9555,M=24*len(items),conditions=list(scenarios),
    designs=items,n0=90000,n1=90000,n2=120000,cal=2860,pop=2861)
 dum(cfg,p);print(len(items),digest(cfg),flush=True)
def locked():
 p=J(L/'B26.json');assert p['protocol']==digest(L/'B26.md') and p['sources']==fingerprints()
 assert p['selection']==digest(ROOT/'核查/B26_短载序预选.csv')
 return p
def infer():
 p=locked();folder=R/'observed/B26';folder.mkdir(exist_ok=True,parents=True);st=time.perf_counter()
 print('B26',dev,digest(L/'B26.json'),flush=True)
 for d in p['designs']:
  key=d['key'];z=setting(d);z.noise_width=d['noise_width'];f=LongScore(z)
  qs=[]
  for sc in p['conditions']:
   dest=folder/(key+'_cal_'+sc+'.npz')
   if not dest.exists():store(dest,score=evaluate0(z,f,p,sc,0)['score'])
   h=npz(dest);assert len(h.score)==p['n0']
   qs.append(float(np.quantile(h.score,p['threshold'],method='higher')))
  cut=max(qs)
  print(key,'threshold',round(time.perf_counter()-st,2),flush=True)
  for sc in p['conditions']:
   dest=folder/(key+'_test_'+sc+'.npz')
   if dest.exists():continue
   a=evaluate0(z,f,p,sc,1);b=evaluate0(z,f,p,sc,2)
   store(dest,threshold=cut,H=a['score']>cut,D=b['score']>cut,FH=a['flags'],FD=b['flags'],ids=b['ids'])
   print(key,sc,round(time.perf_counter()-st,2),flush=True)
  del f,z;torch.cuda.empty_cache()
 actions=K/'B26_动作摘要.json';record=dict(plan=digest(L/'B26.json'),actions=integrity(folder))
 if actions.exists():assert J(actions)==record
 else:dum(actions,record)
def grade0():
 p=locked();folder=R/'observed/B26';info=J(K/'B26_动作摘要.json')
 assert digest(L/'B26.json')==info['plan'];checkdir(folder,info['actions'])
 details=[];out=[];m=p['M']
 for d in p['designs']:
  key=d['key'];z=setting(d);block=[]
  cut=max(float(np.quantile(npz(folder/(key+'_cal_'+sc+'.npz')).score,p['threshold'],method='higher'))for sc in p['conditions'])
  for sc in p['conditions']:
   obj=npz(folder/(key+'_test_'+sc+'.npz'));assert cut==obj.threshold and len(obj.H)==p['n1']and len(obj.D)==p['n2']
   h=cases(z,p['n1'],p['pop'],sc,1);ha=correct(z,h,obj.FH);del h
   b=cases(z,p['n2'],p['pop'],sc,2);da=correct(z,b,obj.FD);hit=obj.D&(obj.ids==b.i[:,None]+1).any(1);del b
   events=[('false',obj.H),('hit',hit),('joint_H',ha&~obj.H),('joint_D',da&hit)]
   for name,a in events:
    k=int(a.sum());n=len(a);lo,hi=cp(k,n,.05/(2*m))
    block.append(dict(key=key,g=d['g'],p=d['p'],method=d['rule'],scenario=sc,measure=name,threshold=cut,
       n=n,count=k,rate=k/n,lo=lo,hi=hi,M=m,conditions_correct=int((ha if name in ('false','joint_H') else da).sum()),
       passed=int(hi<=.05 if name=='false' else lo>=(.95 if name=='joint_H'else .80))))
  details.extend(block)
  def rec(metric):
   z0=[r for r in block if r['measure']==metric]
   return max(z0,key=lambda t:t['hi'])if metric=='false'else min(z0,key=lambda t:t['lo'])
  a,b,c,h=[rec(t)for t in ('false','hit','joint_H','joint_D')]
  row=dict(key=key,g=d['g'],p=d['p'],rule=d['rule'],k=d['k'],r=d['r'],eta=d['eta'],raw=d['scalar_reads'],aux=z.k,threshold=cut,
    high=a['hi'],low=b['lo'],healthy_joint=c['lo'],damage_joint=h['lo'],worst_H=a['scenario'],worst_D=b['scenario'],worst_H_joint=c['scenario'],worst_D_joint=h['scenario'],
    all6=int(a['passed']and b['passed']),joint6=int(all(v['passed']for v in block)))
  print(key,row['high'],row['low'],row['healthy_joint'],row['damage_joint'],row['joint6'],flush=True);out.append(row)
 assert len(details)==m
 tab(T/'B26.csv',out);tab(T/'B26_rates.csv',details)
if __name__=='__main__':
 if '--register'in sys.argv:register()
 else:
  if '--grade'not in sys.argv:infer()
  grade0()
