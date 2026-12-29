"""Additional load budgets. No screening data are needed for the deterministic search.
All plans use 384 original scalars per station and different auxiliary counts.
"""
from grid_certificate import *
from grid_verify_bound import single,base
def settings(g):
 for k in (32,64,4,2):
  for e in ([0.] if k==64 else [0.,.1]):
   yield k,64//k,e
def scout():
 out=[];t=time.time()
 for g,lam in [(35,.20),(25,.15),(45,.13)]:
  for k,r,eta in settings(g):
   a=init(g,lam,k,r,eta,grid=760,bins=96,levels=26,step=.27,low=-6.8,high=1.8)
   left=0;right=a.n-k+1
   while left+1<right:
    p=(left+right)//2
    x=stronger(a,p,steps=76,allow=1,stop_at=.799)
    out.append(dict(g=g,k=k,r=r,eta=eta,p=p,upper=x.upper,iter=x.b,excluded=int(x.upper<.799999)))
    if x.upper<.799999:left=p
    else:right=p
   print(g,k,r,eta,left,'/',a.n-k,round(time.time()-t,2),flush=True)
   tab(K/'B25_扩展下界搜索.csv',out)
def certify():
 out=[];verify=[];trials=[];t=time.time()
 folder=K/'B25_bound';folder.mkdir(exist_ok=True)
 source=rows(K/'B25_扩展下界搜索.csv')
 for g,lam in [(35,.205),(25,.145),(45,.132)]:
  model0=base(g)
  for k,r,eta in settings(g):
   name=pathkey(g,k,eta);file=folder/(name+'.npz')
   if '--continue'in sys.argv and file.exists():
    old=next((z for z in rows(T/'B25_bound.csv')if z['file'].endswith(name+'.npz')),None)
    if old:
     assert digest(file)==old['sha256']
     check=single(npz(file),model0);assert abs(check['stored_DP']+1.e-7-float(old['upper']))<1.e-10
     out.append(old);verify.append(check)
     trials.extend(v for v in rows(K/'B25_必要站数试算.csv')if v['name']==name)
     print('checked',name,flush=True)
     continue
   a=init(g,lam,k,r,eta,grid=1360,bins=160,levels=48,step=.17,low=-6.8,high=1.3)
   last=max([int(q['p']) for q in source if int(q['g'])==g and int(q['k'])==k and float(q['eta'])==eta and int(q['excluded'])]+[0])
   def inspect(p):
    u=stronger(a,p,72,allow=2,stop_at=.7992)
    z=None
    if u.relax<.802:z=stronger(a,p,270,allow=2,save=True,stop_at=.79932)
    trials.append(dict(name=name,p=p,upper=(z or u).upper,steps=(z or u).b+1))
    return z if z is not None and z.upper<.79999 else None
   lim=a.n-k
   win=None
   for p in range(min(lim,last+2),0,-1):
    z=inspect(p)
    if z:
     win=p,z
     for j in range(p+1,lim+1):
      if j<min(lim,last+2)+1:break
      u=inspect(j)
      if u:win=j,u
      else:break
     break
   assert win
   if file.exists():
    a0=npz(file)
    assert int(a0.stations)==win[0] and np.max(abs(a0.charge-win[1].coef))<1.e-12
    rec=dict(g=g,k=k,r=r,eta=eta,peak=9.95*1.005,sd=1.25,excluded_through=win[0],necessary=win[0]+1,upper=win[1].upper,
        charges=len(win[1].hist),grid=a.grid,bins=a.bins,levels=a.levels,lam=a.lam,file='B25_bound/'+file.name,sha256=digest(file))
   else:rec=deliver(a,g,k,r,eta,*win,folder)
   rec['file']='B25_bound/'+file.name
   rec.update(available=lim,all_excluded=int(win[0]>=lim))
   check=single(npz(file),model0)
   assert abs(check['stored_DP']+1.e-7-float(rec['upper']))<1.e-10
   out.append(rec);verify.append(check)
   print(name,win[0],round(win[1].upper,7),'/',lim,round(time.time()-t,2),flush=True)
   tab(T/'B25_bound.csv',out);tab(K/'B25_必要站数试算.csv',trials);tab(K/'B25_必要站数独立复核.csv',verify)
 assert len(out)==21
if __name__=='__main__':
 if '--only-check'in sys.argv:
  src=rows(T/'B25_bound.csv')
  for g in (35,25,45):
   model0=base(g)
   for row in src:
    if int(row['g'])!=g:continue
    f=K/row['file'];assert digest(f)==row['sha256']
    x=single(npz(f),model0)
    assert abs(x['stored_DP']+1.e-7-float(row['upper']))<1.e-10
    print(row['file'],x['verified'],flush=True)
  assert len(src)==21
 else:
  if '--certify'not in sys.argv:scout()
  certify()
