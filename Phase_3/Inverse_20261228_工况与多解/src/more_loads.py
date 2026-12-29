"""B9. Nuisance-adjusted order, 16 load nodes excluded. Nominal data only."""
from disjoint_design import sequence
from conditions import *
def kit(g,r,eta):
 m=stage(g);return Design(m,9.95,1.25*math.sqrt(1+(r-1)*eta),'XYZ',r,16)
def build_order(g):
 p={25:65,35:29,45:22}[g];seed=pick(J(L/'Budget.json')['designs'],g=g,compare='search_k16')
 m,s,l,*_=parse(seed);v=kit(g,4,.1)
 source=v.starts();source.append(l);t=time.perf_counter()
 for lv in source.copy():
  _,x=v.improve(lv,p,1.,2,4);source.append(x)
 options=list(dict.fromkeys(tuple(sorted(map(int,u)))for u in source))
 base=R/'sixteen';base.mkdir(exist_ok=True,parents=True)
 rec=[]
 for j,h in enumerate(options):
  l=np.asarray(h);s=np.setdiff1d(np.arange(len(m.nodes)),l)
  assert len(l)==16 and len(s)==len(m.nodes)-16
  dest=base/f'g{g}_{j}.json'
  design=v.asdict(s,l)
  if dest.exists():
   a=J(dest);assert a['cfg']==design
  else:
   path,ob,er=sequence(setting(design),p,p)
   a=dict(g=g,ref=p,cfg=design,obj=ob[-1],err=max(er),index=j)
   dum(dest,a)
  rec.append(a)
  print(g,j,len(options),a['obj'],round(time.perf_counter()-t,1),flush=True)
 best=max(rec,key=lambda x:x['obj'])
 z=setting(best['cfg']);st,obj,check=sequence(z,p)
 assert abs(obj[p-1]-best['obj'])<1.e-8
 dum(base/f'g{g}.json',dict(choices=rec,d=v.asdict(st,z.l),seq=obj,err=max(check)))
 return rec
def single():
 # For each of 17 sites compare the same three time sequences at 8 independent frames.
 v=kit(100,8,.0);m=stage(100);rec=[]
 for i in range(17):
  loads=np.delete(np.arange(17),i)
  for alt,ix in enumerate((np.arange(16),np.r_[0:16:2,1:16:2],np.column_stack([np.arange(8),np.arange(15,7,-1)]).ravel())):
   d=v.asdict(np.array([i]),loads[ix]);z=setting(d)
   H=z.A*z.tau
   Q=np.linalg.qr(np.vstack([H,np.eye(z.k)]),mode='reduced')[0]
   norm=np.sqrt(np.maximum(0.,(z.T0**2).sum(1)-((z.T0@Q[:48])**2).sum(1)))
   score=np.mean([ndtr(norm*x/(1-x*m.rho)-3.)@m.w for x in (.1,.175,.25)])
   rec.append(dict(station1=d['stations1'][0],order=alt,d=d,obj=score))
 b=R/'sixteen';b.mkdir(exist_ok=True,parents=True)
 dum(b/'g100.json',rec)
def main():
 single()
 out=sum([build_order(g) for g in [25,35,45]],[])
 tab(K/'B9_十六载选站.csv',[{k:v for k,v in r.items()if k!='cfg'}for r in out])
if __name__=='__main__':main()
