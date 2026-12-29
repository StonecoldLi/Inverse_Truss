"""Two-member condensation. Input and output length units are SI, whitened for observation."""
from core import *
from conditions import frozen
from design import parse,greedy,Design
from itertools import combinations
def basis(d):
 m,s,l,P,axes,sd,r=parse(d);z=model(d['g'])
 z.m0=m;z.s=s;z.l=l;z.k0=P;z.spec=d
 z.sd=sd*1e-6*np.sqrt(2/r);z.h=len(s)*3;z.q=len(l)
 z.N=(m.N1[l]*np.array(d['down_kN'])[:,None]).T
 z.W=z.V[m.xyz].transpose(2,0,1)/z.sd
 z.H=z.k[:,None]*(z.B@z.V)
 assert np.allclose(np.diag(z.H),z.rho) and np.max(abs(z.H))<10
 z.pairs=np.stack(np.triu_indices(z.m,1),axis=1)
 z.catalog=np.vstack((np.full((1,2),z.m),np.stack((np.arange(z.m),np.full(z.m,z.m)),1),z.pairs))
 z.card=(z.catalog<z.m).sum(1)
 z.cost=np.log(np.bincount(z.card))
 z.T=tensor(z,z.s)
 # Pre-specified protected set of pairs with very similar initial signatures.
 norm=np.linalg.norm(z.T,axis=1)
 U=z.T/np.maximum(norm[:,None],1.e-12)
 z.cos=(U@U.T)[tuple(z.pairs.T)]
 z.hard=np.argsort(-z.cos,kind='stable')[:int(np.ceil(.01*len(z.pairs)))]
 # Fixed supplement and repeat site chosen only from nominal responses.
 design=Design(m,P,sd,axes,r,len(l));L=design.A*design.B[l].sum(0)
 z.fixed_add=greedy(L,m.w,len(s)+1,seed=s)[-1]
 e=L[s].sum(0)
 z.repeat=s[np.argmin((1/(1+L[s]+e))@m.w)]
 z.unseen=np.setdiff1d(np.arange(z.Nsite),s)
 return z
def tensor(z,s):
 return np.ascontiguousarray((z.N[:,:,None,None]*z.W[:,s][:,None,:,:]).reshape(z.m,-1))
def address(m,ids):
 a=np.minimum(ids[:,0],ids[:,1]);b=np.maximum(ids[:,0],ids[:,1])
 return np.where(a==m,0,np.where(b==m,a+1,1+m+a*(2*m-a-1)//2+b-a-1))
def pseudo(z,I,D,N=None):
 # I has last axis [i,j], missing item = m, D has zero for missing; N matrix [members, loads]
 N=z.N if N is None else N
 ix=I.clip(0,z.m-1)
 assert np.all((I<z.m)|(D==0))
 i,j=ix[...,0],ix[...,1]
 c=D/(1-z.rho[ix]*D)
 ab=c[...,0]*c[...,1]
 f=z.H[i,j];h=z.H[j,i]
 det=1-ab*f*h;assert np.min(det)>.89
 x=(c[...,0,None]*N[i]+(ab*f)[...,None]*N[j])/det[...,None]
 y=(c[...,1,None]*N[j]+(ab*h)[...,None]*N[i])/det[...,None]
 return ix,np.stack((x,y),-2)
def response(z,I,D,s):
 # batch signatures for common s, or one adaptive station per case
 ix,p=pseudo(z,I,D)
 if isinstance(s,tuple):
  W=z.W[ix,s[0][:,None]]
 else:W=z.W[:,s][ix].reshape(*ix.shape,-1)
 return np.einsum('biq,bih->bqh',p,W).reshape(len(I),-1)
def kit(z,s):
 T=tensor(z,s)
 W=z.W[:,s].reshape(z.m,-1);N=z.N
 i,j=z.pairs.T
 X=(W[i,None,:]*(N[j]*z.H[i,j,None])[:,:,None]+W[j,None,:]*(N[i]*z.H[j,i,None])[:,:,None]).reshape(len(i),-1)
 A=np.einsum('ij,ij->i',T,T)
 ij=np.einsum('ij,ij->i',T[i],T[j]);xx=np.einsum('ij,ij->i',X,X)
 ix=np.einsum('ij,ij->i',T[i],X);jx=np.einsum('ij,ij->i',T[j],X)
 h=z.H[i,j]*z.H[j,i]
 assert np.min(h)>-1e-12 and np.max(h)<1.0001
 w=A[i]>A[j]
 l=.1/(1-.1*z.rho);r=.25/(1-.25*z.rho)
 return NS(T=T,X=np.ascontiguousarray(X),A=A,ij=ij,xx=xx,ix=ix,jx=jx,u=h,l=l,r=r,flip=w)
GRID=16;FAC=6;DEPTH=2
def profile(bi,bj,bx,ai,aj,ij,xx,ix,jx,h,lo,hi,vl,vh,grid=GRID,dep=DEPTH):
 # First coordinate is chosen to have the smaller template norm.
 def terms(t):
  y=t*t*h
  a=aj+2*t*jx+t*t*xx+2*y*(ij+t*ix)+y*y*ai
  b=bj+t*bx+y*bi-t*(ij+t*ix+y*ai)
  s=np.clip(b/np.maximum(a,1e-25),vl/(1-h*t*vl),vh/(1-h*t*vh))
  return t*(bi-.5*t*ai)+s*(b-.5*s*a),s/(1+h*t*s)
 f=-np.inf;alpha=0.;beta=0.;delta=(hi-lo)/grid
 for k in range(dep+1):
  if k:old=alpha;delta=delta/FAC
  for a in (range(-FAC+1,FAC) if k else range(grid+1)):
   if k and a==0:continue
   t=np.clip(old+a*delta,lo,hi)if k else lo+a*delta
   val,b=terms(t);best=(val>f)
   f=np.where(best,val,f);alpha=np.where(best,t,alpha);beta=np.where(best,b,beta)
 return f,alpha,beta
def pairs_cpu(z,w,bi,bj,bx,idp,grid=GRID,dep=DEPTH):
 a,b=z.pairs[idp].T
 flip=w.flip[idp];i=np.where(flip,b,a);j=np.where(flip,a,b)
 f,x,y=profile(np.where(flip,bj,bi),np.where(flip,bi,bj),bx,w.A[i],w.A[j],w.ij[idp],w.xx[idp],
     np.where(flip,w.jx[idp],w.ix[idp]),np.where(flip,w.ix[idp],w.jx[idp]),w.u[idp],w.l[i],w.r[i],w.l[j],w.r[j],grid,dep)
 dx=x/(1+z.rho[i]*x);dy=y/(1+z.rho[j]*y)
 return f,np.where(flip,dy,dx),np.where(flip,dx,dy)
def selected_fit(z,w,Y,index,grid=GRID,dep=DEPTH):
 # Independently evaluate one selected candidate per row, used by calibration and grading.
 v=np.zeros(len(Y));d=np.zeros((len(Y),2))
 ss=(index>0)&(index<=z.m)
 if ss.any():
  k=index[ss]-1
  b=np.einsum('ij,ij->i',Y[ss],w.T[k]);a=w.A[k]
  c=np.clip(b/np.maximum(1e-25,a),w.l[k],w.r[k])
  v[ss]=c*(b-.5*a*c)-z.cost[1];d[ss,0]=c/(1+z.rho[k]*c)
 ids=np.flatnonzero(index>z.m)
 if len(ids):
  ii=index[ids]-1-z.m
  i,j=z.pairs[ii].T
  def dot(A):return np.einsum('ij,ij->i',Y[ids],A)
  f,x,y=pairs_cpu(z,w,dot(w.T[i]),dot(w.T[j]),dot(w.X[ii]),ii,grid,dep)
  v[ids]=f-z.cost[2];d[ids,0]=x;d[ids,1]=y
 return v,d

