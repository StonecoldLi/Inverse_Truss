"""Stress test of simultaneous support motions. Decisions are frozen before comparisons with truth."""
from supports import *
from nested import Reduced,tt,npy,dev,torch
from robust import adjusted

def plan():
 f=L/'B19.json'
 if f.is_file():
  x=J(f);assert x['protocol']==digest(L/'B19.md') and x['parent']==digest(L/'B14.json')
  return x
 q=J(L/'B14.json');u=[]
 for k in ('B14_001','B14_003'):
  d=pick(q['designs'],key=k)
  for rule in ('original','screen','all'):
   fixed=float(pick(rows(T/'B14.csv'),key=k)['threshold'])if rule=='original'else None
   u.append(dict(d,key=f'B19_{len(u)+1:03}',origin=k,rule=rule,fixed=fixed))
 a=dict(designs=u,pop=2290,conditions=[*scenarios,*[f'{s}_{i}'for i in [2,4]for s in ('support','all','drift')]],
        n0=50000,n1=60000,n2=100000,M=144,q=.958,ties=1.e-8,protocol=digest(L/'B19.md'),parent=digest(L/'B14.json'))
 dum(f,a);return a

def physical():
 from b15 import setup
 m=model(100);z=setup(m)
 u,n=direct(m,forces(m,np.arange(m.Nsite),9.95))
 b=np.c_[n,z.N]
 w=np.vstack([np.c_[u,z.U]*1000,b/m.A[:,None]*1.e-6])
 C=np.vstack([m.V*1000,z.Q*z.w[:,None]/z.w[None,:]/m.A[:,None]*1.e-6])
 mag=.25/(1-.25*m.rho);worst=np.zeros((2,m.Nsite));worst[0]=.10
 for j in range(-1,m.m):
  a=np.abs(w if j<0 else w+np.outer(C[:,j]*mag[j],b[j]))
  e=1.60*a[:,m.Nsite]+.65*a[:,m.Nsite+1]+100.*a[:,m.Nsite+2:].sum(1)
  all0=a[:,:m.Nsite]*1.005+e[:,None]
  worst=np.maximum(worst,np.stack([all0[:len(m.free)].max(0),all0[len(m.free):].max(0)]))
 assert worst[0].max()<8 and worst[1].max()<80
 tab(K/'B19_四处支座.csv',[dict(node1=int(i)+1,mm=x,MPa=y)for i,x,y in zip(m.nodes,*worst)])
 print('physical',worst.max(1),flush=True)
def batch(z,fun,d,y,b):
 n=len(y);score=np.zeros(n);pre=np.zeros((n,3),np.int16)
 groups=mask(b,d['rule'])
 for g in np.unique(groups):
  ix=np.flatnonzero(groups==g)
  a=fun[g]
  ans=a.solve(y[ix],b[ix])
  s=ans['score']
  if d['boost']:
   X=tt(np.hstack([y[ix],b[ix]/a.tau]));beta=X@a.pinv.T
   r2=npy((X[:,:a.n]-beta@a.A.T).square().sum(1)+(X[:,a.n:]-beta).square().sum(1))
   s=adjusted(s,r2,d['boost'],d['center'])
  score[ix]=s;pre[ix]=ans['pre']
 return score,pre,groups.astype('i1')
def evaluate(z,fun,d,p,sc,part):
 t=simulate(z,p,sc,part)
 a=[batch(z,fun,d,y,b)for y,b in obs(z,t,p['pop'],part,4096)]
 s,pre,g=[np.concatenate(v)for v in zip(*a)]
 return s,pre,g
def run():
 p=plan();folder=R/'observed/B19';folder.mkdir(parents=True,exist_ok=True)
 print('B19',dev,digest(L/'B19.json'),flush=True)
 physical()
 for d in p['designs']:
  dest=folder/(d['key']+'.npz')
  if dest.exists():continue
  start=time.perf_counter();z=setting(d);z.noise_width=9
  fun={i:Reduced(restrict(z,i))for i in range(16)}
  data={}
  if d['fixed']is None:
   for sc in p['conditions']:data[sc+'_cal']=evaluate(z,fun,d,p,sc,0)[0]
   threshold=max(float(np.quantile(t,p['q'],method='higher'))for t in data.values())
  else:threshold=d['fixed']
  data['threshold']=threshold
  for sc in p['conditions']:
   data[sc+'_H']=evaluate(z,fun,d,p,sc,1)[0]
   data[sc+'_D'],data[sc+'_list'],data[sc+'_set']=evaluate(z,fun,d,p,sc,2)
  store(dest,**data);print(d['key'],d['rule'],round(threshold,6),round(time.perf_counter()-start,1),flush=True)
  del data,fun,z;torch.cuda.empty_cache()
 proof=dict(plan=digest(L/'B19.json'),actions=integrity(folder))
 f=K/'B19_动作摘要.json'
 if f.exists():assert J(f)==proof
 else:dum(f,proof)
def grade():
 p=plan();folder=R/'observed/B19';seal=J(K/'B19_动作摘要.json')
 assert digest(L/'B19.json')==seal['plan']
 checkdir(folder,seal['actions'])
 out=[];details=[]
 for d in p['designs']:
  z=setting(d);q=vars(npz(folder/(d['key']+'.npz')))
  threshold=float(q['threshold'])
  assert threshold==(max(float(np.quantile(q[v+'_cal'],p['q'],method='higher'))for v in p['conditions']) if d['fixed']is None else d['fixed'])
  common=dict(key=d['key'],p=d['p'],model=z.M.g,rule=d['rule'],threshold=threshold,aux=z.k)
  part=[]
  for sc in p['conditions']:
   t=simulate(z,p,sc,2)
   h=q[sc+'_H']>threshold
   hit=(q[sc+'_D']>threshold)&(q[sc+'_list']==t.i[:,None]+1).any(1)
   M=(abs(t.phi[:,10:14])>0)@np.array([1,2,4,8],int)
   ok=M==q[sc+'_set']
   row=dict(**common,scenario=sc,**metric(int(h.sum()),int(hit.sum()),len(h),len(hit),p['M']),right_set=int(ok.sum()),actual_moved=int(int(M[0]).bit_count()))
   details.append(row);part.append(row)
  out.append(dict(**common,low=min(a['lo']for a in part),high=max(a['ahi']for a in part),all12=int(all(a['joint']for a in part)),
      tested=sum(a['joint']for a in part),failure_sc=max(part,key=lambda x:x['ahi'])['scenario'],limiting_sc=min(part,key=lambda x:x['lo'])['scenario']))
  print(out[-1],flush=True)
 assert 2*len(details)==p['M']
 tab(T/'B19.csv',out);tab(T/'B19_details.csv',details)
if __name__=='__main__':
 if '--lock' in sys.argv:plan()
 else:
  if '--grade'not in sys.argv:run()
  grade()
