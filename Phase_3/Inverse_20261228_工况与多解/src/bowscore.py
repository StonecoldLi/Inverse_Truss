"""Inference for C2. Reads design library only; no case library or labels."""
from core import *
from score import tt,npy,torch,dev
from bowcases import surfaces
def B0(x):
 # log I0 of the nonnegative argument x.
 return torch.log(torch.special.i0e(x))+x
def angle(vector,norm):
 return B0(torch.linalg.vector_norm(vector,dim=-1))-.5*norm
class Bow:
 def __init__(self,z,lib,p):
  self.m=z.m;self.p=p
  self.codes=np.arange(1,len(lib.kind));self.nc=len(self.codes)
  assert lib.kind[0]==0 and (lib.kind[1:]>0).all()
  self.kind=lib.kind[self.codes]
  self.ids={i:tt(np.flatnonzero(self.kind==i)).long() for i in (1,2,3)}
  scale=-np.log(3*np.bincount(self.kind)[self.kind])[None,:]+np.log(z.w)[:,None]
  def get(x):return np.ascontiguousarray(x[self.codes,:,:z.q].transpose(1,0,2))
  X=get(lib.X);W=z.W[:,z.s].reshape(z.m,-1)
  T=(X[:,:,:,None]*W[:,None,None,:]).reshape(-1,z.T.shape[1])
  self.T=tt(T);self.pr=tt(scale-.5*np.einsum('ij,ij->i',T,T).reshape(z.m,-1))
  self.X=tt(X);self.mean=tt(get(lib.mean));self.amp=tt(get(lib.amp))
  self.link=tt(1.e6*z.H/(z.E*z.A)[:,None])
  r,ix=np.unique(lib.r[self.codes],return_inverse=True)
  self.G=tt(1000*z.L[:,None]*r)
  self.gix=tt(ix.ravel()).long()
 def nominate(self,cube):
  mass=torch.logsumexp(cube,dim=-1)
  return torch.topk(mass,3,dim=1).indices
 def outcome(self,cube,J,straight=False):
  vals=[];params=[]
  for k in ([1]if straight else [1,2,3]):
   q=self.ids[k];sc=cube[:,:,q]
   vals.append(torch.logsumexp(sc,2))
   params.append(q[sc.argmax(2)]+1)
  ll=torch.stack(vals,2).flatten(1)
  win=ll.argmax(1);nclass=len(vals)
  d=torch.gather(torch.stack(params,2).flatten(1),1,win[:,None])[:,0]
  rod=torch.gather(J,1,(win//nclass)[:,None])[:,0]
  return dict(score=npy(ll.max(1).values),rod=npy(rod).astype(np.int16),form=npy(1+win%nclass).astype(np.int8),
      point=npy(d).astype(np.int16),short=npy(J).astype(np.int16))
 def local(self,J,G,E,sigma):
  # Competing candidate i changes the mean strain in the other two rods j via H[j,i].
  p=self.p
  mean,half=surfaces(E);me=tt(mean);he=tt(half)
  idx=torch.arange(len(J),device=dev)
  pred=self.link[J[:,:,None],J[:,None,:]].transpose(1,2)[:,:,:,None,None]*self.X[J][:,:,None,:,:]
  for k in range(3):pred[:,k,k]=self.mean[J[:,k]]
  vm=p['se']**2/2 # variance of mean of four independent paired channels, each with variance 2 se²
  vh=p['se']**2   # paired half-difference
  lmean=(pred*(me[:,None,:,None,:]-.5*pred)).sum((2,4))/vm
  t=self.amp[J]
  vec=(t[:,:,:, :,None]*he[:,:,None,:,:]).sum(3)/vh
  sq=(t*t).sum(3)/vh
  g=self.G[J][:,:,self.gix]
  gvec=g[:,:,:,None]*tt(G)[:,:,None,:]/sigma**2
  gsq=(g/sigma)**2
  return lmean,angle(vec,sq),angle(gvec,gsq),angle(vec+gvec,sq+gsq)
 def predict(self,y,survey,reader):
  p=self.p;b=len(y)
  ii=torch.arange(b,device=dev)[:,None]
  base=(tt(y)@self.T.T).reshape(b,self.m,-1)+self.pr
  code=self.ids[1]
  JK=torch.topk(torch.logsumexp(base[:,:,code],2),3,dim=1).indices
  J=self.nominate(base)
  u=base[ii,J]
  a={'K_only':self.outcome(base[ii,JK],JK,True),'U':self.outcome(u,J)}
  geo,e=reader(npy(J))
  mu,fl,gg,joint=self.local(J,geo,e,p['sgeo'])
  for k,v in [('G',gg),('mean',mu),('four',mu+fl),('Gmean',mu+gg),('Gfour',mu+joint)]:
   a[k]=self.outcome(u+v,J)
  value=torch.linalg.vector_norm(tt(survey),dim=2)
  sig=p['swide']
  hint=B0(value[:,:,None]*(self.G[None]/sig**2))-.5*(self.G[None]/sig)**2
  complete=base+hint[:,:,self.gix]
  JJ=self.nominate(complete)
  a['survey']=self.outcome(complete[ii,JJ],JJ)
  sv=survey[np.arange(b)[:,None],npy(JJ)]
  _,ee=reader(npy(JJ))
  mm,_,_,both=self.local(JJ,sv,ee,p['swide'])
  a['survey4']=self.outcome(base[ii,JJ]+mm+both,JJ)
  return {k+'_'+key:v for k,d in a.items() for key,v in d.items()}

