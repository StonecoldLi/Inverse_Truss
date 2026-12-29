"""Frozen six-rule stress test. The solver is supplied only with response and auxiliary arrays."""
from weak_sim import *
from nested import Reduced,dev,torch,store,integrity,checkdir
tag='B27'
def fingerprints():
 return {k:digest(ROOT/'src'/(k+'.py'))for k in ('weak','weak_run','weak_sim','core','design','score','conditions','grid_gate','nested','condition_score')}
def lock():
 cfg=L/'B27.json';assert not cfg.exists()
 items=[]
 for source in ['B24_G35_p25_gate','B14_003']:
  pri=pick(J(L/(source.split('_')[0]+'.json'))['designs'],key=source)
  z=setting(pri);assert z.q==8
  for fit in ['single','all','repeat']:
   d={k:v for k,v in pri.items()if k not in ('boost','center')}
   rep=list(repeats(8,z.nz))if fit=='repeat'else[1,1,1]
   d.update(key=f"B27_G{d['g']}_"+fit,origin=source,rule='full'if fit=='all'else'gate',
     test_load='maximum'if fit=='repeat'else'sum',repeats=rep,force_sd=.05/math.sqrt(rep[0]),
     temp_sd=.05/math.sqrt(rep[1]),support_sd=2./math.sqrt(rep[2]),budget=8*rep[0]+3*rep[1]+z.nz*rep[2])
   assert len(d['stations1'])==d['p']and d['p']in (25,3)
   items.append(d)
 p=dict(protocol=digest(L/'B27.md'),sources=fingerprints(),M=len(items)*len(ALL)*4,
     parents={x:digest(L/(x+'.json'))for x in ('B24','B14')},conditions=ALL,calibrate=scenarios,
     designs=items,n0=90000,n1=80000,n2=120000,cal=2872,pop=2873,threshold=.96)
 dum(cfg,p);print(digest(cfg),p['M'])
def locked():
 p=J(L/'B27.json')
 assert p['protocol']==digest(L/'B27.md') and p['sources']==fingerprints()
 assert all(h==digest(L/(x+'.json'))for x,h in p['parents'].items())
 assert tuple(p['conditions'])==ALL and tuple(p['calibrate'])==scenarios
 return p
class Score:
 def __init__(self,z):self.z=z;self.cache={}
 def predict(self,Y,B):
  labels,code=get_block(self.z,B)
  raw=np.zeros(len(Y));pre=np.zeros((len(Y),3),dtype=np.int16)
  for k in np.unique(code):
   sub=code==k
   if k not in self.cache:self.cache[k]=Reduced(marked(self.z,k))
   a=self.cache[k].solve(Y[sub],B[sub])
   raw[sub]=a['score'];pre[sub]=a['pre']
  return raw,pre,labels
def evaluate(z,s,p,sc,part):
 pop=p['pop'] if part else p['cal'];n=p['n'+str(part)]
 records=generate(z,n,pop,sc,part)
 blocks=[s.predict(Y,B)for Y,B in obs(z,records,pop,part,2048)]
 a,b,c=(np.concatenate(v)for v in zip(*blocks))
 assert np.isfinite(a).all()and len(a)==n
 return NS(score=a,ids=b,flags=c)
def run():
 p=locked();dest=R/'observed/B27';dest.mkdir(exist_ok=True,parents=True);tick=time.time()
 print(dev,tag,digest(L/'B27.json'),flush=True)
 for d in p['designs']:
  key=d['key'];z=configure(setting(d));s=Score(z)
  values=[]
  for sc in p['calibrate']:
   f=dest/(key+'_cal_'+sc+'.npz')
   if not f.exists():store(f,score=evaluate(z,s,p,sc,0).score)
   v=npz(f);assert len(v.score)==p['n0']
   values.append(np.quantile(v.score,p['threshold'],method='higher'))
  cut=max(values);print(key,'threshold',round(time.time()-tick,2),flush=True)
  for sc in p['conditions']:
   f=dest/(key+'_test_'+sc+'.npz')
   if f.exists():continue
   H=evaluate(z,s,p,sc,1);D0=evaluate(z,s,p,sc,2)
   store(f,H=H.score>cut,D=D0.score>cut,threshold=cut,ids=D0.ids,FH=H.flags,FD=D0.flags)
   print(key,sc,round(time.time()-tick,2),flush=True)
  del z,s;torch.cuda.empty_cache()
 f=K/'B27_动作摘要.json';summary=dict(plan=digest(L/'B27.json'),actions=integrity(dest))
 assert len(summary['actions'])==108
 if not f.exists():dum(f,summary)
 else:assert J(f)==summary
def grade():
 p=locked();info=J(K/'B27_动作摘要.json');base=R/'observed/B27';M=p['M']
 assert digest(L/'B27.json')==info['plan'];checkdir(base,info['actions'])
 rates=[];summary=[];classes0=[]
 for d in p['designs']:
  z=configure(setting(d));key=d['key'];assert counts(z).sum()==d['budget']
  cut=max(np.quantile(npz(base/(key+'_cal_'+sc+'.npz')).score,p['threshold'],method='higher') for sc in p['calibrate'])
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
 tab(T/'B27_rates.csv',rates);tab(T/'B27.csv',summary);tab(T/'B27_class.csv',classes0)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:
  if '--grade'not in sys.argv:run()
  grade()
