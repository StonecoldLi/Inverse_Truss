"""B25 formal verification. Reporting the cost of auxiliary sensing separately is mandatory for comparison."""
from grid_long_check import asdesign
from grid_long_score import *
from grid_confirm import correct
SOURCE=('grid_long','grid_long_score','grid_long_check','grid_gate','grid_confirm','core','design','score','condition_score','conditions','nested')
def sources():return {k:digest(ROOT/'src'/(k+'.py'))for k in SOURCE}
def register():
 cfg=L/'B25.json';assert not cfg.exists()
 fixed=K/'B25_方案固定.csv';items=[]
 for i,u in enumerate(rows(fixed)):
  d=asdesign(u,'B25_'+str(i+1).zfill(3));x=setting(d)
  assert x.q in (32,64)and x.q*d['r']==64 and x.k==3+x.q+x.nz
  items.append(d)
 assert len(items)==19
 p=dict(protocol=digest(L/'B25.md'),sources=sources(),selection=digest(fixed),threshold=.955,M=456,conditions=list(scenarios),
        designs=items,n0=80000,n1=80000,n2=120000,cal=2830,pop=2831)
 dum(cfg,p);print(digest(cfg),flush=True)
def locked():
 p=J(L/'B25.json');assert p['protocol']==digest(L/'B25.md') and p['sources']==sources()
 assert p['selection']==digest(ROOT/'核查/B25_方案固定.csv')
 return p
def evaluate0(z,f,p,sc,phase):
 n=p['n'+str(phase)];pop=p['cal']if phase==0 else p['pop']
 v=cases(z,n,pop,sc,phase)
 batch=min(1536,11400000//(z.q*z.M.m))
 return cat([f.solve(y,b)for y,b in observations(z,v,pop,phase,batch)])
def infer():
 p=locked();folder=R/'observed/B25';folder.mkdir(exist_ok=True,parents=True);st=time.perf_counter()
 print('B25',dev,digest(L/'B25.json'),flush=True)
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
 actions=K/'B25_动作摘要.json';record=dict(plan=digest(L/'B25.json'),actions=integrity(folder))
 if actions.exists():assert J(actions)==record
 else:dum(actions,record)
def grade0():
 p=locked();folder=R/'observed/B25';info=J(K/'B25_动作摘要.json')
 assert digest(L/'B25.json')==info['plan'];checkdir(folder,info['actions'])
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
 tab(T/'B25.csv',out);tab(T/'B25_rates.csv',details)
if __name__=='__main__':
 if '--register'in sys.argv:register()
 else:
  if '--grade'not in sys.argv:infer()
  grade0()
