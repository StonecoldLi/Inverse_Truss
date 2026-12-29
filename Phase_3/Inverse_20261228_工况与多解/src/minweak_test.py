"""B32. Two- and three-station weak-condition tests using independent test observations."""
from weak_sim import *
from nested import Reduced,dev,torch,store,integrity,checkdir
from response_score import Assisted
from minweak_pilot import candidate
from weak_run import evaluate
tag='B32'
def fingerprints():
 return {k:digest(ROOT/'src'/(k+'.py'))for k in ('minweak_pilot','minweak_test','response_gate','response_score','response_pilot','weak','weak_run','weak_sim','core','design','score','conditions','grid_gate','nested','condition_score')}
def lock():
 cfg=L/'B32.json';assert not cfg.exists()
 items=[]
 for j,(source,f,s,guard,cz,cf,quant) in enumerate([
  ('B14_001',9,4,1.,4.1,3.44,.9600),
  ('B14_001',10,3,.9,4.1,3.51,.9605),
  ('B14_001',10,4,1.,4.1,3.54,.9600),
  ('B14_001',12,5,1.25,4.1,3.86,.9600),
  ('B14_003',6,2,.7,4.3,3.01,.9840),
  ('B14_003',7,2,.7,4.3,3.19,.9770)],1):
  d=candidate(f'B32_{j:03d}',source,f,1,s,guard,cz,8.,cf)
  d.update(quantile=quant)
  assert d['budget']==8*f+3+4*s and d['g']==100 and d['p']==(2 if j<=4 else 3)
  assert d['frame_sd']==1.375 and d['eta']==.10 and d['P_kN']==9.95 and d['k']==d['r']==8
  assert set(d['stations1']).isdisjoint(d['load_nodes1'])
  assert d['scalar_reads']==384*d['p'] and d['noise_width']>=3*d['p']
  items.append(d)
 p=dict(protocol=digest(L/'B32.md'),sources=fingerprints(),M=len(items)*len(ALL)*4,
     parents={x:digest(L/(x+'.json'))for x in ('B27','B28','B14')},conditions=ALL,calibrate=scenarios,
     designs=items,n0=400000,n1=400000,n2=700000,cal=2946,pop=2947)
 assert p['M']==288
 dum(cfg,p);print(digest(cfg),[d['budget']for d in items])
def locked():
 p=J(L/'B32.json')
 assert p['protocol']==digest(L/'B32.md') and p['sources']==fingerprints()
 assert all(h==digest(L/(x+'.json'))for x,h in p['parents'].items())
 assert tuple(p['conditions'])==ALL and tuple(p['calibrate'])==scenarios
 return p

def run():
 p=locked();dest=R/'observed/B32';dest.mkdir(exist_ok=True,parents=True);tick=time.time()
 print(dev,tag,digest(L/'B32.json'),flush=True)
 for d in p['designs']:
  key=d['key'];z=configure(setting(d));s=Assisted(z)
  values=[]
  for sc in p['calibrate']:
   f=dest/(key+'_cal_'+sc+'.npz')
   if not f.exists():store(f,score=evaluate(z,s,p,sc,0).score)
   v=npz(f);assert len(v.score)==p['n0']
   values.append(np.quantile(v.score,d['quantile'],method='higher'))
  cut=max(values);print(key,'threshold',round(time.time()-tick,2),flush=True)
  for sc in p['conditions']:
   f=dest/(key+'_test_'+sc+'.npz')
   if f.exists():continue
   H=evaluate(z,s,p,sc,1);D0=evaluate(z,s,p,sc,2)
   store(f,H=H.score>cut,D=D0.score>cut,threshold=cut,ids=D0.ids,FH=H.flags,FD=D0.flags)
   print(key,sc,round(time.time()-tick,2),flush=True)
  del z,s;torch.cuda.empty_cache()
 f=K/'B32_动作摘要.json';summary=dict(plan=digest(L/'B32.json'),actions=integrity(dest))
 assert len(summary['actions'])==108
 if not f.exists():dum(f,summary)
 else:assert J(f)==summary
def grade():
 p=locked();info=J(K/'B32_动作摘要.json');base=R/'observed/B32';M=p['M']
 assert digest(L/'B32.json')==info['plan'];checkdir(base,info['actions'])
 rates=[];summary=[];classes0=[]
 for d in p['designs']:
  z=configure(setting(d));key=d['key'];assert counts(z).sum()==d['budget']
  cut=max(np.quantile(npz(base/(key+'_cal_'+sc+'.npz')).score,d['quantile'],method='higher') for sc in p['calibrate'])
  group=[]
  for sc in p['conditions']:
   x=npz(base/(key+'_test_'+sc+'.npz'));assert cut==x.threshold
   for phase,alarm,flags in [(1,x.H,x.FH),(2,x.D,x.FD)]:
    gt=generate(z,len(alarm),p['pop'],sc,phase);ans=classes(z,gt)
    ok=ans==flags;right=ok.all(1)
    single=alarm if phase==1 else alarm&(x.ids==gt.i[:,None]+1).any(1)
    full=right&(~single if phase==1 else single)
    assert len(alarm)==p['n'+str(phase)]
    v=dict(key=key,scenario=sc,phase=phase,n=len(alarm),all_right=right.sum(),force_right=ok[:,0].sum(),
       temp_right=ok[:,1].sum(),support_right=ok[:,2].sum(),n_alarm=alarm.sum(),n_single=single.sum(),n_joint=full.sum())
    classes0.append(v)
    for name,w in [('false'if phase==1 else'hit',single),('joint_H'if phase==1 else'joint_D',full)]:
     count=int(w.sum());n=len(w);lo,hi=cp(count,n,.05/(2*M))
     group.append(dict(key=key,g=d['g'],p=d['p'],scenario=sc,measure=name,threshold=cut,count=count,n=n,rate=count/n,
        conditions_correct=right.sum(),lo=lo,hi=hi,M=M,passed=int(hi<=.05 if name=='false'else lo>=(.95 if name=='joint_H'else .80))))
  rates.extend(group)
  def worst(name):
   q=[w for w in group if w['measure']==name]
   return max(q,key=lambda s:s['hi'])if name=='false'else min(q,key=lambda s:s['lo'])
  a,b,c,h=map(worst,['false','hit','joint_H','joint_D'])
  row=dict(key=key,g=d['g'],p=d['p'],rule=d['rule'],aux=z.k,budget=d['budget'],raw=d['scalar_reads'],threshold=cut,high=a['hi'],low=b['lo'],
    healthy_joint=c['lo'],damage_joint=h['lo'],worst_H=a['scenario'],worst_D=b['scenario'],worst_H_joint=c['scenario'],worst_D_joint=h['scenario'],
    first6=int(all(s['passed']for s in group if s['scenario']in scenarios)),all12=int(a['passed']and b['passed']),
    joint12=int(all(s['passed']for s in group)))
  summary.append(row);print(key,a['hi'],b['lo'],c['lo'],h['lo'],row['joint12'],flush=True)
 assert len(rates)==M==288
 tab(T/'B32_rates.csv',rates);tab(T/'B32.csv',summary);tab(T/'B32_class.csv',classes0)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:
  if '--grade'not in sys.argv:run()
  grade()
