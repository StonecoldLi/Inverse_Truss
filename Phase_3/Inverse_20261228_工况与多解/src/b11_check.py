"""Sensitivity of the B11 conclusions to rounding; independent dense verification."""
from practical_bound import *
from upper_recheck import physical,integration,mc
def edge(s,rho,w,lam):
 # Upper endpoints of 240 intervals; bracket the maximizing common reservation q.
 d=.1+.15*np.arange(1,241)/240
 F=(s[:,None]+1.e-8)*d[None,:]/(1-rho[:,None]*d)
 low=np.full(75,-20.);high=np.full(75,ndtri(.05))
 for _ in range(32):
  z=.5*(low+high);test=w*np.exp(np.minimum(300.,(-z[:,None]-.5*F)*F)).mean(1)>lam
  low=np.where(test,z,low);high=np.where(test,high,z)
 return .15*lam+np.sum(w*ndtr(high[:,None]+F).mean(1)-lam*np.where(low<=-20.,0.,ndtr(low)))+1.e-7
def examine(m,k,r,eta,original,log):
 H=info(m);x=np.array(list(itertools.combinations(range(17),k)));tables=[];ee=np.arange(75)
 for h in H:
  a=np.zeros((75,321))
  for i,t in h.tab:a[i]=t
  tables.append(a)
 A,B=inputs(m,9.95,1.25,r,'XYZ',eta);V=B[x].sum(1)
 excluded=0.;count=0;refined=0.;ref0=0.;n=0;base=dict(k=k,r=r,eta=eta)
 for i in range(17):
  j=np.flatnonzero((x!=i).all(1));d=V[j]*A[i]
  ids=np.minimum(320,np.floor(np.sqrt(d)*(320/13)+1.e-10)).astype('i')
  ub=np.min([t[ee,ids].sum(1)+.15*h.lam+1.e-7 for h,t in zip(H,tables)],axis=0)
  count+=int((ub>=.80).sum())
  under=ub<.80
  if under.any():excluded=max(excluded,ub[under].max())
  if (ub<.7995).any():ref0=max(ref0,ub[ub<.7995].max())
  for h in np.flatnonzero(under&(ub>=.7995)):
   item=dict(sensors=' '.join(str(m.nodes[i]+1)+ax for ax in 'XYZ'),loads=' '.join(map(str,m.nodes[x[j[h]]]+1)))
   s,t,rho,w,gap=physical(item,9.95,r,eta)
   assert abs(s*.175-np.sqrt(d[h])).max()<1.e-7
   chk=edge(s,rho,w,.205)
   if chk>.799:chk=min([chk]+[edge(s,rho,w,q)for q in (.15,.08,.245,.038,.4)])
   u=min(ub[h],chk);refined=max(refined,u);n+=1
   log.append(dict(**base,**item,NP=ub[h],recalc=chk,err=gap))
 assert abs(float(original['by_NP'])-excluded)<1.e-9 and count==int(original['joint'])
 return dict(**base,revisited=n,first=excluded,recomputed=refined,untouched=ref0,new=max(refined,ref0,float(original['by_common'])))
def main():
 records=rows(T/'B11.csv');m=stage(100);log=[];res=[];q=[]
 data=rows(K/'B11_布置.csv')
 for j,row in enumerate(records):
  x=dict(k=int(row['k']),r=int(row['r']),eta=float(row['eta']))
  a=examine(m,**x,original=row,log=log);q.append(a)
  print(a,flush=True)
  items=sorted((v for v in data if all(v[h]==str(n)for h,n in x.items())),key=lambda y:abs(float(y['upper'])-.80))
  for v in items[:2]:
   item=dict(sensors=' '.join(v['station1']+ax for ax in 'XYZ'),loads=v['loads1'])
   s,V,rho,w,gap=physical(item,9.95,x['r'],x['eta'])
   l=float(v['lam']);u,c,g=integration(s,rho,w,l,96)
   b=integration(s,rho,w,l,144)[0];db=abs(b-u);dx=b-float(v['base'])
   assert dx>0 and db<1.e-8
   avg,se=mc(V,w,c,g,l,218300+j*100000+int(v['i']))
   res.append(dict(**x,**item,err=gap,quad=dx,diff=db,n=131072,emp=1+.15*l-b-avg,se=se,conf_old=v['upper']))
 tab(K/'B11_独立积分.csv',res);tab(K/'B11_临界反算.csv',log);tab(T/'B11_check.csv',q)
if __name__=='__main__':main()
