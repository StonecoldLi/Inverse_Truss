"""C2d. Recalibrate from scratch at four prescribed uncertainty levels and layouts."""
from joint_bow import *
from copy import copy
def getplan():
 p=baseline()
 p.update(pop=81,ncal=40000,ncalD=8000,nH=40000,nD=40000,hs=[96,120,144,168,192],batch=64,
    arms=[['c11',11,1.25,.5],['c12',12,1.25,.5],['g12',12,1.25,1.],['u12',12,2.5,.5]],
    coverage=[.99,.975,.975,.975],M=160,modes=['position_and_mechanism'])
 return p
def setup(arm):
 p=getplan()
 _,s,sd,p['sgeo']=next(t for t in p['arms']if t[0]==arm)
 z=basis(frozen(35,'plus'))
 assert abs(z.sd*1.e6-1.25*np.sqrt(.5))<1e-12
 z.sd*=sd/1.25;z.W=z.W*(1.25/sd)
 return p,s,sd,z
def critical_counts():
 records=rows(T/'C2c.csv')
 q=pick(records,p=12,h=120,form='bow')
 n,k=int(q['n']),int(q['target'])
 m=2*len(records)
 assert n>0 and 0<k<=n and m==224
 values=[]
 for i in (k,k-1):
  lo,hi=cp(i,n,.05/(2*m))
  if i==k:
   assert abs(lo-float(q['lo']))<1.e-12 and abs(hi-float(q['hi']))<1.e-12
   assert (lo>=.8)==bool(int(q['meet']))
  values.append(dict(trial='C2c',p=12,h=120,n=n,hits=i,lo=lo,hi=hi,decision=int(lo>=.8),actual=int(i==k)))
 return values
def main():
 tag='C2d';folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 p=getplan();cfg=L/'C2d.json'
 if cfg.exists():assert J(cfg)==p
 else:dum(cfg,p)
 checkdir(R/'beam',p['tables'])
 a=npz(R/'beam/cases.npz');b=npz(R/'beam/design.npz')
 print(tag,dev,digest(cfg))
 o=[]
 tab(K/'C2c_临界计数.csv',critical_counts())
 for arm,s,sd,g in p['arms']:
  print(arm,s,sd,g,flush=True)
  sub=folder/arm;sub.mkdir(exist_ok=True)
  r,j,a1,z=setup(arm)
  assert s==j and a1==sd and r['sgeo']==g
  ca=score(r,z,b,a,s,2,sub)
  th=sub/'cuts.json'
  if not th.exists():dum(th,calibrate(r,z,b,a,s,ca))
  c=J(th);assert c['sha']==digest(ca)
  f=score(r,z,b,a,s,1,sub)
  seal=sub/'seal.json'
  sig={item.name:digest(item) for item in [ca,th,f]}
  if not seal.exists():dum(seal,sig)
  assert sig==J(seal)
  out=verify(r,z,b,a,s,f,c)
  o.extend([dict(arm=arm,sd_um=sd,geo_mm=g,**w) for w in out])
  tab(T/'C2d.csv',o)
  print('verified',arm,len(o),[(w['h'],round(w['lo'],4)) for w in out if w['form']=='bow'])
 assert len(o)*2==p['M']
 dum(K/(tag+'_动作摘要.json'),dict(plan=digest(cfg),actions=integrity(folder)))
if __name__=='__main__':main()

