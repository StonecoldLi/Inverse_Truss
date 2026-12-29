"""B28. Fresh stress test of nuisance classification assisted by structural response."""
from weak_sim import *
from nested import Reduced,dev,torch,store,integrity,checkdir
from response_score import Assisted
from response_pilot import make
from weak_run import evaluate
tag='B28'
def fingerprints():
 return {k:digest(ROOT/'src'/(k+'.py'))for k in ('force_upper','response_run','response_gate','response_score','response_pilot','weak','weak_run','weak_sim','core','design','score','conditions','grid_gate','nested','condition_score')}
def lock():
 cfg=L/'B28.json';assert not cfg.exists()
 items=[]
 for g in [35,100]:
  for method in ('independent','assisted'):
   d=make(g,[10,1,3],3.64,8. if method=='assisted'else 4.2,4.1,5.2,1.25)
   assert d['budget']==(161 if g==35 else 95)
   d.update(key=f'B28_G{g}_'+method,rule=method)
   if method=='independent':
    del d['guard'],d['remove']
   items.append(d)
 p=dict(protocol=digest(L/'B28.md'),bound=digest(L/'B28_bound.md'),sources=fingerprints(),M=len(items)*len(ALL)*4,
     parents={x:digest(L/(x+'.json'))for x in ('B27','B24','B14')},conditions=ALL,calibrate=scenarios,
     designs=items,n0=140000,n1=140000,n2=200000,cal=2897,pop=2898,threshold=.962)
 dum(cfg,p);print(digest(cfg),p['M'])
def locked():
 p=J(L/'B28.json')
 assert p['protocol']==digest(L/'B28.md') and p['bound']==digest(L/'B28_bound.md')and p['sources']==fingerprints()
 assert all(h==digest(L/(x+'.json'))for x,h in p['parents'].items())
 assert tuple(p['conditions'])==ALL and tuple(p['calibrate'])==scenarios
 return p
def independent(z,B):
 d=z.d;v=B/z.tau;h=z.q
 f=np.max(abs(v[:,:h]),axis=1)>d['cut_F']
 t=np.linalg.norm(v[:,[h,h+1,-1]],axis=1)>d['cut_T']
 Q=abs(v[:,h+2:-1]);j=np.where(Q.max(1)>d['cut_Z'],1+Q.argmax(1),0)
 return np.column_stack([f,t,j]).astype(np.uint8),j+(z.nz+1)*t
class Score:
 def __init__(self,z):self.z=z;self.cache={}
 def predict(self,Y,B):
  labels,code=independent(self.z,B)
  raw=np.zeros(len(Y));pre=np.zeros((len(Y),3),dtype=np.int16)
  for k in np.unique(code):
   sub=code==k
   if k not in self.cache:self.cache[k]=Reduced(marked(self.z,k))
   a=self.cache[k].solve(Y[sub],B[sub])
   raw[sub]=a['score'];pre[sub]=a['pre']
  return raw,pre,labels
def run():
 p=locked();dest=R/'observed/B28';dest.mkdir(exist_ok=True,parents=True);tick=time.time()
 print(dev,tag,digest(L/'B28.json'),flush=True)
 for d in p['designs']:
  key=d['key'];z=configure(setting(d));s=Assisted(z) if d['rule']=='assisted'else Score(z)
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
 f=K/'B28_动作摘要.json';summary=dict(plan=digest(L/'B28.json'),actions=integrity(dest))
 assert len(summary['actions'])==72
 if not f.exists():dum(f,summary)
 else:assert J(f)==summary
def grade():
 p=locked();info=J(K/'B28_动作摘要.json');base=R/'observed/B28';M=p['M']
 assert digest(L/'B28.json')==info['plan'];checkdir(base,info['actions'])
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
 assert len(rates)==M==192
 tab(T/'B28_rates.csv',rates);tab(T/'B28.csv',summary);tab(T/'B28_class.csv',classes0)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:
  if '--grade'not in sys.argv:run()
  grade()
