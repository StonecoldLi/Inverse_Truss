"""C1c. Joint severity region with an independently noisy observation at an adaptively chosen site.
All indices inside numerical routines are zero-based. No damaged-model labels in inference.
"""
from core import *
from scipy.stats import chi2
MESH=600
def shape_basis(z,I,extra=None):
 i,j=I[:,0],I[:,-1]
 W=z.W[:,z.s][I].reshape(len(I),len(I[0]),-1) if extra is None else z.W[I,extra[:,None]]
 def vec(a,col):return (z.N[a,:,None]*W[:,col,None,:]).reshape(len(a),-1)
 A=vec(i,0)
 if I.shape[1]==1:return A[:,:,None]
 T1=z.H[i,j,None]*vec(j,0);T2=z.H[j,i,None]*vec(i,1)
 return np.stack([A,vec(j,1),T1+T2],axis=2)
def reduce(z,I,y,extra=None,a=None):
 def project(X,Y):
  Q,G=np.linalg.qr(X,mode='reduced')
  assert np.max(abs(Q@G-X))<1.e-7
  return G,np.einsum('bik,bi->bk',Q,Y)
 r=[project(shape_basis(z,I),y)]
 if extra is not None:r.append(project(shape_basis(z,I,extra),a))
 G,v=[np.concatenate(q,axis=1) for q in zip(*r)]
 rho=z.rho[I];lo=.10/(1.-.10*rho);hi=.25/(1.-.25*rho)
 h=z.H[tuple(I.T)]*z.H[tuple(I[:,::-1].T)] if I.shape[1]==2 else np.zeros(len(I))
 assert (h>=-1.e-10).all()and (abs(h)<.26).all()
 return NS(A=G,y=v,rho=rho,lo=lo,hi=hi,h=h,radius=math.sqrt(chi2.ppf(.975,v.shape[1])))
def distance(c,d):
 x=d/(1-c.rho*d)
 if x.shape[1]==2:
  ab=x[:,0]*x[:,1]
  x=np.c_[x,ab]/(1-c.h*ab)[:,None]
 residual=c.y-np.einsum('bij,bj->bi',c.A,x)
 return np.linalg.norm(residual,axis=1)
def change(rho,x):return x/(1+rho*x)
def single(c):
 T=c.A[:,:,0];n=(T*T).sum(1)
 xy=(c.y*T).sum(1);delta=c.radius**2-(c.y*c.y).sum(1)
 a0=c.lo[:,0];a1=c.hi[:,0]
 disc=xy**2+n*delta;root=np.sqrt(np.maximum(0,disc));safe=np.maximum(1.e-26,n)
 lo=np.maximum(a0,(xy-root)/safe);hi=np.minimum(a1,(xy+root)/safe)
 tiny=n<1.e-22;lo[tiny]=a0[tiny];hi[tiny]=a1[tiny]
 ok=np.where(tiny,delta>=-1.e-8,(disc>=-1.e-9)&(lo<=hi+1.e-10))
 lo=np.where(ok,lo,0.);hi=np.where(ok,hi,0.)
 return change(c.rho,lo[:,None]),change(c.rho,hi[:,None]),ok
def outer(c,mesh=MESH):
 if c.rho.shape[1]==1:return single(c)
 n=len(c.h)
 lo=np.zeros((n,2));hi=np.zeros_like(lo);ok=np.ones(n,bool)
 h=c.h[:,None];B=c.A
 assert (h>=-1.e-10).all() and (abs(h)*c.hi[:,0,None]*c.hi[:,1,None]<.11).all()
 for i,j in [(0,1),(1,0)]:
  l=c.lo[:,i,None];s=(c.hi[:,i,None]-l)/mesh
  A=B[:,:,i];F=B[:,:,j];G=B[:,:,2]
  t=l+s*(np.arange(mesh)+.5)
  q=c.hi[:,j,None]
  bound=(np.linalg.norm(A,axis=1)[:,None]+q*np.linalg.norm(G,axis=1)[:,None]+abs(h)*q*q*np.linalg.norm(F,axis=1)[:,None])/(1.-abs(h)*q*c.hi[:,i,None])**2
  def endpoint(v):
   return (A[:,None,:]*t[:,:,None]+v[:,:,None]*(F[:,None,:]+t[:,:,None]*G[:,None,:]))/(1.-h*v*t)[:,:,None]
  a=endpoint(c.lo[:,j,None]);b=endpoint(q)-a;x=c.y[:,None,:]-a
  frac=np.clip(np.einsum('bij,bij->bi',b,x)/np.maximum(1.e-30,np.einsum('bij,bij->bi',b,b)),0.,1.)
  x-=b*frac[:,:,None]
  allow=np.linalg.norm(x,axis=2)<=c.radius+bound*s/2+1.e-8
  ok&=allow.any(1)
  lo[:,i]=l[:,0]+s[:,0]*np.argmax(allow,axis=1)
  hi[:,i]=l[:,0]+s[:,0]*(mesh-np.argmax(allow[:,::-1],axis=1))
 lo[~ok]=0;hi[~ok]=0
 return change(c.rho,lo),change(c.rho,hi),ok
def estimate(z,y,I,st=None,extra=None,mesh=MESH):
 ids=np.asarray(I,int)
 k=ids.shape[1];n=len(ids)
 lo,hi=np.zeros((n,k)),np.zeros((n,k));ok=np.zeros(n,bool)
 for a in range(0,n,96):
  h=slice(a,a+96)
  loc=None if st is None else st[h];E=None if extra is None else extra[h]
  c=reduce(z,ids[h],y[h],loc,E)
  lo[h],hi[h],ok[h]=outer(c,mesh)
 return lo,hi,ok
def intervals(z,y,o,station=None,add=None):
 # This display deliberately preserves the original support set and the separate common-rod action.
 typ=len(o['best']['members1'])
 if not typ:return dict(support1=[],proposal=[],note='最高分为名义模型。')
 x=o['best'];I=np.array([x['members1']])-1
 a=None if station is None else np.array([station]);v=None if add is None else add[None]
 lo,hi,ok=estimate(z,y[None],I,a,v)
 ret=[]
 if ok[0]and o['size']==1 and o['alarm']:
  for bridge,h,t,u in zip(o['common_update'],x['dhat'],lo[0],hi[0]):
   if max(abs(h-t),abs(u-h))<=.05:ret.append(bridge)
 return dict(support1=x['members1'],bounds=np.c_[lo[0],hi[0]].tolist()if ok[0]else None,
   proposal=ret,empty=bool(not ok[0]),limit_pp=5.,
   note='在最高分杆号组合给定时的联合 97.5% 残差区域外包络。选首名后无条件覆盖保证不再适用于单例。仅在唯一报警组合中，估计到两端均不超过 5 个百分点的杆进入更严格建议。')
