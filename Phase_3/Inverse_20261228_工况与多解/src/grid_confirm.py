"""B24. Independent-cue inference and joint grading of three lattices. No temperature flag uses ground truth."""
from nested import *
from grid_gate import diagnose,filtered
SOURCE=('grid_confirm','grid_gate','core','design','score','condition_score','conditions','nested')
def sources():return {k:digest(ROOT/'src'/(k+'.py'))for k in SOURCE}
def lock():
 f=L/'B24.json';assert not f.exists()
 chosen=rows(K/'B24_力偏差预选.csv')+[max(rows(K/'B24_球面补充预选.csv'),key=lambda r:float(r['proj']))]
 ds=[]
 for g,n0 in [(35,24),(45,20),(25,60)]:
  m=stage(g);a=Design(m,9.95,1.25,'XYZ',8,8);step=2 if g==25 else 1
  for n,mode in [(n0,1),(n0,0),(n0+step,1),(n0-step,1)]:
   r=pick(chosen,g=g,p=n)
   s,l=(np.searchsorted(m.nodes,np.array([int(i)for i in r[k].split()])-1)for k in ('stations','loads'))
   d=dict(key=f"B24_G{g}_p{n}_"+('gate'if mode else'full'),eta=0.,frame_sd=1.25,rule='gate'if mode else'full',
      noise_width=3*(n0+step),**a.asdict(s,l))
   assert len(l)==8 and len(s)==n and min(d['down_kN'])==max(d['down_kN'])==9.95 and not set(s)&set(l)
   ds.append(d)
 p=dict(protocol=digest(L/'B24.md'),sources=sources(),threshold=.9545,M=288,conditions=list(scenarios),designs=ds,
     n0=100000,n1=100000,n2=180000,cal=2760,pop=2761)
 assert p['M']==len(p['conditions'])*len(ds)*4
 dum(f,p);print(digest(f))
def locked():
 p=J(L/'B24.json');assert p['protocol']==digest(L/'B24.md')and p['sources']==sources()
 return p
class Identify:
 def __init__(self,z):
  self.z=z;self.cache={}
 def solve(self,y,b):
  f,t,s=diagnose(self.z,b)
  code=s+(self.z.nz+1)*t if self.z.d['rule']=='gate'else np.full(len(s),-1,int)
  score=np.empty(len(y));pre=np.empty((len(y),3),np.int16)
  for k in np.unique(code):
   if k not in self.cache:self.cache[k]=Reduced(self.z if k<0 else filtered(self.z,k))
   idx=code==k;o=self.cache[k].solve(y[idx],b[idx])
   score[idx]=o['score'];pre[idx]=o['pre']
  assert np.isfinite(score).all() and pre.min()>=0 and pre.max()<=self.z.M.m
  return dict(score=score,ids=pre,flags=np.column_stack([f,t,s]).astype(np.uint8))
def evaluate0(z,f,p,sc,phase):
 pop=p['cal']if phase==0 else p['pop'];n=p['n'+str(phase)]
 v=cases(z,n,pop,sc,phase)
 collected=cat([f.solve(y,b)for y,b in obs(z,v,pop,phase,4096)])
 return collected
def infer():
 p=locked();folder=R/'observed/B24';folder.mkdir(exist_ok=True,parents=True)
 st=time.perf_counter();print('B24',dev,digest(L/'B24.json'),flush=True)
 for d in p['designs']:
  key=d['key'];z=setting(d);z.noise_width=d['noise_width'];f=Identify(z)
  qs=[]
  for sc in p['conditions']:
   dest=folder/(key+'_cal_'+sc+'.npz')
   if not dest.exists():store(dest,score=evaluate0(z,f,p,sc,0)['score'])
   h=npz(dest);qs.append(float(np.quantile(h.score,p['threshold'],method='higher')))
  cut=max(qs)
  print(key,'threshold determined',round(time.perf_counter()-st,1),flush=True)
  for sc in p['conditions']:
   dest=folder/(key+'_test_'+sc+'.npz')
   if dest.exists():continue
   a=evaluate0(z,f,p,sc,1);b=evaluate0(z,f,p,sc,2)
   store(dest,threshold=cut,H=a['score']>cut,D=b['score']>cut,FH=a['flags'],FD=b['flags'],ids=b['ids'])
   print(key,sc,round(time.perf_counter()-st,1),flush=True)
  del f,z;torch.cuda.empty_cache()
 actions=K/'B24_动作摘要.json';record=dict(plan=digest(L/'B24.json'),actions=integrity(folder))
 if actions.exists():assert J(actions)==record
 else:dum(actions,record)
def correct(z,truth,flags):
 t=truth.phi;h=z.q
 f=np.any(t[:,:h]!=0.,axis=1);temp=np.any(t[:,[h,h+1,-1]]!=0.,axis=1)
 S=abs(t[:,h+2:-1]);s=np.where(S.max(1)>0.,S.argmax(1)+1,0)
 return (flags==np.column_stack([f,temp,s])).all(1)
def grade0():
 p=locked();folder=R/'observed/B24';info=J(K/'B24_动作摘要.json')
 assert digest(L/'B24.json')==info['plan'];checkdir(folder,info['actions'])
 details=[];out=[];pairs=[];m=p['M']
 for d in p['designs']:
  key=d['key'];z=setting(d);rowsd=[]
  cut=max(float(np.quantile(npz(folder/(key+'_cal_'+sc+'.npz')).score,p['threshold'],method='higher'))for sc in p['conditions'])
  for sc in p['conditions']:
   obj=npz(folder/(key+'_test_'+sc+'.npz'));assert cut==obj.threshold and len(obj.H)==p['n1']and len(obj.D)==p['n2']
   h=cases(z,p['n1'],p['pop'],sc,1);b=cases(z,p['n2'],p['pop'],sc,2)
   ha=correct(z,h,obj.FH);da=correct(z,b,obj.FD);hit=obj.D&(obj.ids==b.i[:,None]+1).any(1)
   events=[('false',obj.H),('hit',hit),('joint_H',ha&~obj.H),('joint_D',da&hit)]
   for name,a in events:
    k=int(a.sum());n=len(a);lo,hi=cp(k,n,.05/(2*m))
    rowsd.append(dict(key=key,g=d['g'],p=d['p'],method=d['rule'],scenario=sc,measure=name,threshold=cut,
       n=n,count=k,rate=k/n,lo=lo,hi=hi,M=m,conditions_correct=int((ha if name in ('false','joint_H') else da).sum()),
       passed=int(hi<=.05 if name=='false' else lo>=(.95 if name=='joint_H'else .80))))
   if d['rule']=='full':
    gx=npz(folder/(key.replace('_full','_gate')+'_test_'+sc+'.npz'))
    assert np.array_equal(gx.FH,obj.FH)and np.array_equal(gx.FD,obj.FD)
    gh=gx.D&(gx.ids==b.i[:,None]+1).any(1)
    pairs.append(dict(g=d['g'],p=d['p'],scenario=sc,n_D=len(hit),gate_only_hit=int((gh&~hit).sum()),full_only_hit=int((hit&~gh).sum()),
      n_H=len(obj.H),gate_only_fa=int((gx.H&~obj.H).sum()),full_only_fa=int((obj.H&~gx.H).sum())))
  details.extend(rowsd)
  def rec(metric):
   z0=[r for r in rowsd if r['measure']==metric]
   return max(z0,key=lambda t:t['hi'])if metric=='false'else min(z0,key=lambda t:t['lo'])
  a,b,c,h=[rec(t)for t in ('false','hit','joint_H','joint_D')]
  row=dict(key=key,g=d['g'],p=d['p'],rule=d['rule'],k=8,r=8,raw=d['scalar_reads'],aux=z.k,threshold=cut,
    high=a['hi'],low=b['lo'],healthy_joint=c['lo'],damage_joint=h['lo'],worst_H=a['scenario'],worst_D=b['scenario'],worst_H_joint=c['scenario'],worst_D_joint=h['scenario'],
    all6=int(a['passed']and b['passed']),joint6=int(all(v['passed']for v in rowsd)))
  print(key,row['high'],row['low'],row['healthy_joint'],row['damage_joint'],row['joint6'],flush=True);out.append(row)
 assert len(details)==m
 tab(T/'B24.csv',out);tab(T/'B24_rates.csv',details);tab(T/'B24_paired.csv',pairs)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:
  if '--grade'not in sys.argv:infer()
  grade0()
