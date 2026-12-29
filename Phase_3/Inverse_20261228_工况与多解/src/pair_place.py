"""B12, nominal proxy search. Only the 3-level quadrature is used for choosing positions."""
from station_search import *
def candidates():
 m=stage(100);out=[];check=[];q=8;nl=17;st=time.perf_counter()
 ds=np.array([.10,.175,.25])[:,None]
 c=ds/(1.-ds*m.rho);a=np.linspace(-1,1,q)
 for j,sites in enumerate(itertools.combinations(range(17),2)):
  b=setting(a1(sites,8,.1,np.arange(nl),m))
  table=b.T0.reshape(75,nl,6).transpose(1,2,0)
  allA=(b.A*b.tau).reshape(nl,6,-1)
  W=np.take_along_axis(allA,np.arange(nl)[:,None,None],axis=2)[:,:,0]
  path=np.array(list(itertools.combinations(np.delete(np.arange(nl),list(sites)),q)))
  vals=[];mx=0.
  for start in range(0,len(path),96):
   u=path[start:start+96];n=len(u)
   AA=np.zeros((n,8,6,15))
   AA[:,:,:,:8]=W[u,:,None]*np.eye(8)[None,:,None,:]
   AA[:,:,:,8:]=allA[u,:,nl:];AA[:,:,:,-1]=allA[u,:,nl]*a[None,:,None]
   B=AA.reshape(n,48,-1);t=table[u].reshape(n,48,75)
   Z=B.transpose(0,2,1);h=Z@B+np.eye(15);f=Z@t
   e=np.sum(t**2,axis=1)-np.sum(f*np.linalg.solve(h,f),1)
   assert e.min()>-1.e-6
   if start==0:
    b1=setting(a1(sites,8,.1,u[0],m));assert np.max(abs(B[0]-b1.A*b1.tau))<1.e-7
    basis0=np.linalg.qr(np.vstack([b1.A*b1.tau,np.eye(15)]),mode='complete')[0][:48,15:]
    test=((b1.T0@basis0)**2).sum(1)
    mx=np.max(abs(e[0]-test));assert mx<1.e-6
   dist=np.sqrt(np.maximum(0,e))[:,None,:]*c
   vals.append(np.stack([(ndtr(dist-x)@m.w).mean(1)for x in [2.5,3.,3.5,4.]],axis=1))
  v=np.vstack(vals);out.append(np.c_[np.tile(sites,(len(v),1)),path,v])
  check.append(dict(stations1=' '.join(map(str,m.nodes[list(sites)]+1)),n=len(v),maxproxy=v[:,1].max(),err=mx))
  if j%8==0:print('two',sites,round(v[:,1].max(),4),round(time.perf_counter()-st,1),flush=True)
 vals=np.vstack(out);assert vals.shape==(875160,14)
 starts=np.arange(len(out))*len(v)
 ix=np.unique(np.r_[np.argsort(-vals[:,10:],axis=0,kind='stable')[:30].ravel(),starts+[p[:,11].argmax()for p in out]])
 return [a1(row[:2].astype(int),8,.1,row[2:10].astype(int),m)for row in vals[ix]],check
if __name__=='__main__':
 data,log=candidates();print('selected',len(data))
 tab(K/'B12_站载筛选.csv',log);dum(R/'two_stations.json',data)
