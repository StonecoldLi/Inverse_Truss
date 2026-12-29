"""Emit and store checkable grid exclusion coefficients.
Optimization affects the quality of each upper bound, not its validity. See B24_bound.md.
"""
from grid_strong import *
def pathkey(g,k,eta):return 'G%d_k%d_eta%d'%(g,k,round(eta*100))
def deliver(a,g,k,r,eta,p,u,folder):
 name=pathkey(g,k,eta)
 seq=len(u.hist)
 i,j,z=map(np.stack,zip(*u.hist))
 assert seq==u.b+1 and np.all(a.m.w>0)
 f=folder/(name+'.npz')
 weights=2*np.arange(1,seq+1,dtype=float)/(seq*(seq+1.))
 assert abs(weights.sum()-1)<1.e-12
 if f.exists():raise FileExistsError(f)
 store(f,rsite=i.astype(np.uint8),rload=j.astype(np.uint8),height=z,scales=a.s,
   weights=weights,charge=u.coef,grid=a.grid,bins=a.bins,levels=a.levels,lam=a.lam,g=g,k=k,r=r,eta=eta,stations=p)
 return dict(g=g,k=k,r=r,eta=eta,peak=9.95*1.005,sd=1.25,excluded_through=p,necessary=p+1,upper=u.upper,
      charges=seq,grid=a.grid,bins=a.bins,levels=a.levels,lam=a.lam,file='B24_bound/'+f.name,sha256=digest(f))
def issue():
 t=time.time();trials=[];summary=[];folder=K/'B24_bound';folder.mkdir(exist_ok=True)
 search=rows(ROOT/'核查/B24_网架下界搜索.csv')
 for g,lam in [(25,.145),(35,.203),(45,.128)]:
  for k,r,eta in [(8,8,0.),(8,8,.1),(16,4,0.),(16,4,.1)]:
   name=pathkey(g,k,eta)
   if (folder/(name+'.npz')).exists():
    old=pick(rows(T/'B24_bound.csv'),g=g,k=k,eta=eta)
    assert digest(folder/(name+'.npz'))==old['sha256']
    summary.append(old);trials.extend(z for z in rows(K/'B24_必要站数试算.csv')if z['name']==name)
    continue
   start=max(int(x['p']) for x in search if int(x['g'])==g and int(x['k'])==k and float(x['eta'])==eta and x['exclude']=='1')
   a=init(g,lam,k,r,eta,grid=1400,bins=192,levels=56,step=.145,low=-6.8,high=1.2)
   win=None
   def inspect(p):
    # Fast skip very weak designs. A non-exclusion conveys no feasibility result.
    temp=stronger(a,p,75,allow=2,save=False,stop_at=.7992)
    u=None
    if temp.relax<=.802:
     u=stronger(a,p,420,allow=3,save=True,stop_at=.79945)
    v=u or temp
    trials.append(dict(name=name,g=g,k=k,eta=eta,p=p,upper=v.upper,iter=v.b+1,tested_long=int(bool(u))))
    print(name,p,round(v.upper,8),v.b+1,round(time.time()-t,1),flush=True)
    return u if u and u.upper<.79999 else None
   p=start+2
   while p>0:
    u=inspect(p)
    if u:
     win=(p,u);break
    p-=1
   if not win:raise RuntimeError(name)
   if p==start+2:
    for p0 in range(p+1,min(a.n-k+1,p+5)):
     u=inspect(p0)
     if not u:break
     win=p0,u
   summary.append(deliver(a,g,k,r,eta,*win,folder))
   tab(T/'B24_bound.csv',summary);tab(K/'B24_必要站数试算.csv',trials)
   del a
 assert len(summary)==12
if __name__=='__main__':issue()
