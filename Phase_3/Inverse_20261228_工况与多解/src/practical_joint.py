"""B11: common decision inequality for G100, disjoint single-station designs. B10 determines the eligible menu."""
from practical_bound import info,inputs,itertools
import common_test as ct
from common_test import *
groups=[(8,8,.10),(16,4,.10),(16,3,0.),(16,4,0.),(8,5,0.)]
def eligible(m,k,r,eta):
 x=np.array(list(itertools.combinations(range(17),k)))
 A,B=inputs(m,9.95,1.25,r,'XYZ',eta)
 V=B[x].sum(1);floor0=0.;ss=[];ls=[];ub=[];ee=np.arange(75);h0=info(m);tables=[]
 for h in h0:
  t=np.zeros((75,321))
  for i,v in h.tab:t[i]=v
  tables.append(t)
 for i in range(17):
  j=np.flatnonzero((x!=i).all(1));d=V[j]*A[i]
  ids=np.minimum(320,np.floor(np.sqrt(d)*(320/13)+1.e-10)).astype('i')
  upper=np.ones(len(j))
  for h,t in zip(h0,tables):upper=np.minimum(upper,t[ee,ids].sum(1)+.15*h.lam+1.e-7)
  ok=upper>=.80
  if (~ok).any():floor0=max(floor0,float(max(upper[~ok])))
  if ok.any():
   ss+=[i]*ok.sum();ls.extend(x[j[ok]]);ub.extend(upper[ok])
 a=pick(rows(T/'B10_truss.csv'),k=k,r=r,eta=eta)
 assert int(a['remaining'])==len(ss) and abs(float(a['upper'])-max(ub))<1.e-9
 return NS(S=np.array(ss),L=np.array(ls),UB=np.array(ub),screened=floor0,k=k,r=r,eta=eta)
def truss_init(m,z,ids):
 t=np.stack([fullT(m,[z.S[i]],z.L[i],9.95,'XYZ',1.25*math.sqrt(1+(z.r-1)*z.eta),z.r)for i in ids])
 s=np.linalg.norm(t,axis=2)
 vec=t/np.maximum(s[:,:,None],1.e-170)
 bad=s<1.e-120
 if np.any(bad):vec[bad]=np.eye(3*z.k)[0]
 assert abs(np.linalg.norm(vec,axis=2)-1).max()<1.e-11
 return np.stack(np.broadcast_arrays(s,m.rho,m.w),axis=2),vec
def quicktest():
 m=stage(100);st=time.perf_counter()
 for j,(k,r,e)in enumerate(groups):
  z=eligible(m,k,r,e)
  ids=np.argsort(-z.UB)[:3];y=draws(6144,2160,j,dimension=k*3)
  print('q',k,r,e,len(z.S),round(z.UB.max(),5))
  for v in [.10,.145,.205,.29]:
   l=np.full(len(ids),v);b=np.full_like(l,.5)
   s,u,x=calc(m,z,ids,192,96,l,b,y,True,truss_init)
   lo,col=lower(u,x,b,y.size)
   print(v,'base',round((1+.15*l-s).max(),5),'pen',round(u.mean(),5),'est',round((1+.15*l-s-u).max(),5),'bound',round((1+.15*l-s-lo).max(),5),round(time.perf_counter()-st,1),flush=True)
if __name__=='__main__':quicktest()
