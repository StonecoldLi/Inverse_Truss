"""B7. Rank all disjoint one-station designs with eight upward-indexed load nodes.
This is a proxy score, not a statistical guarantee.
"""
from conditions import *
import itertools
def a1(sites,r,eta,loads,m=None):
 m=m or stage(100)
 z=Design(m,9.95,1.25*math.sqrt(1+(r-1)*eta),'XYZ',r,8)
 d=z.asdict(np.array(sites),np.array(loads))
 return dict(noise_width=6,frame_sd=1.25,eta=eta,**d)
def search(r):
 m=stage(100)
 st=time.perf_counter();out=[];check=[]
 q=8;nl=17
 ds=np.array([.10,.175,.25])[:,None]
 c=ds/(1.-ds*m.rho);a=np.linspace(-1,1,q)
 for i in range(nl):
  b=setting(a1([i],r,0.,np.arange(nl),m))
  table=b.T0.reshape(75,nl,3).transpose(1,2,0)
  allA=(b.A*b.tau).reshape(nl,3,-1)
  W=np.take_along_axis(allA,np.arange(nl)[:,None,None],axis=2)[:,:,0]
  path=np.array(list(itertools.combinations(np.delete(np.arange(nl),i),q)))
  vals=[];mx=0.
  for start in range(0,len(path),192):
   u=path[start:start+192];n=len(u)
   AA=np.zeros((n,8,3,15))
   AA[:,:,:,:8]=W[u,:,None]*np.eye(8)[None,:,None,:]
   AA[:,:,:,8:]=allA[u,:,nl:];AA[:,:,:,-1]=allA[u,:,nl]*a[None,:,None]
   B=AA.reshape(n,24,-1)
   t=table[u].reshape(n,24,75)
   Z=B.transpose(0,2,1);h=Z@B+np.eye(15);f=Z@t
   e=np.sum(t**2,axis=1)-np.sum(f*np.linalg.solve(h,f),1)
   assert e.min()>-1.e-6
   if start==0:
    b1=setting(a1([i],r,0.,u[0],m));assert np.max(abs(B[0]-b1.A*b1.tau))<1.e-7
    basis0=np.linalg.qr(np.vstack([b1.A*b1.tau,np.eye(15)]),mode='complete')[0][:24,15:]
    test=((b1.T0@basis0)**2).sum(1)
    mx=np.max(abs(e[0]-test));assert mx<1.e-6
   dist=np.sqrt(np.maximum(0,e))[:,None,:]*c
   vals.append(np.stack([(ndtr(dist-x)@m.w).mean(1)for x in [2.5,3.,3.5,4.]],axis=1))
  v=np.vstack(vals);out.append(np.c_[np.full(len(v),i),path,v])
  check.append(dict(station1=int(m.nodes[i])+1,r=r,n=len(v),maxproxy=v[:,1].max(),err=mx))
  print('1 station',r,i,round(v[:,1].max(),4),round(time.perf_counter()-st,1),flush=True)
 vals=np.vstack(out);assert vals.shape==(218790,13)
 ix=np.unique(np.r_[np.argsort(-vals[:,9:],axis=0,kind='stable')[:30].ravel(),
  np.concatenate([np.argmax(-1.*(vals[:,0]!=i)[:,None]+vals[:,9:],axis=0)for i in range(nl)])])
 return [a1([int(row[0])],r,0,row[1:9].astype(int),m)for row in vals[ix]],check
if __name__=='__main__':
 pool=[];all0=[]
 for r in [8,16]:
  a,b=search(r);pool+=a;all0+=b
 tab(K/'B7_单站筛选.csv',all0);dum(R/'one_station.json',pool)
 print(len(pool))
