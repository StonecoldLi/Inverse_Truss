"""Joint nuisance and single/double loss. Small-system CPU implementation with optional batched GPU ranking."""
from core import *
from conditions import setting
from multi import basis,kit,selected_fit
from scipy.stats import chi2
from scipy.linalg import qr
def design(p):
 assert p in (4,6)
 return pick(J(L/'B2.json')['designs'],g=100,p=p)
def setup(p):
 d=design(p);z=basis(d);w=setting(d);z.b=w
 assert w.k==11 and w.nz==4 and z.q==4
 z.tau=np.r_[w.tau,.05]
 z.fold=np.array([1.,-1.,-1.,1.])
 z.auxnames=[*w.names,'fold_K']
 z.S=np.column_stack([w.A,(w.A[:,z.q].reshape(z.q,z.h)*z.fold[:,None]).ravel()])
 z.Jp=np.concatenate([w.Jx,w.Jx[:,:,z.q:z.q+1]*z.fold[None,:,None]],axis=2)
 z.Z=np.concatenate([z.N[:,:,None],z.Jp],axis=2)
 z.Ws=z.W[:,z.s].reshape(z.m,-1)
 assert np.max(abs(z.N-w.N0))<1.e-6
 return z
def change(z,I,D):
 # Differential offset and linear map in all disturbance coordinates at fixed damage.
 I=np.asarray(I,int);D=np.asarray(D,float)
 assert np.all((I<z.m)|(D==0)) and np.min(I)>=0
 a=I.clip(0,z.m-1);i,j=a.T
 w=D/(1-z.rho[a]*D);v=w[:,0]*w[:,1]
 u=z.H[i,j];t=z.H[j,i];den=1-u*t*v
 assert den.min()>.89
 x=(w[:,0,None,None]*z.Z[i]+(v*u)[:,None,None]*z.Z[j])/den[:,None,None]
 y=(w[:,1,None,None]*z.Z[j]+(v*t)[:,None,None]*z.Z[i])/den[:,None,None]
 U=z.Ws[i,None,:,None]*x[:,:,None,:]+z.Ws[j,None,:,None]*y[:,:,None,:]
 return U.reshape(len(I),z.q*z.h,z.Z.shape[-1])
def mean(z,I,D,phi):
 U=change(z,I,D)
 return U[:,:,0]+np.einsum('bik,bk->bi',U[:,:,1:],phi)+phi@z.S.T
def check(z,n=90):
 r=rng(885,len(z.s))
 phi=r.normal(size=(n,len(z.tau)))*np.r_[np.full(4,.4),1.,.5,np.full(4,30.),.35,.12]
 I=z.catalog[r.integers(len(z.catalog),size=n)]
 I[:n//3]=z.m;I[n//3:2*n//3,1]=z.m
 D=r.uniform(.1,.25,I.shape)*(I<z.m)
 e=mean(z,I,D,phi);b=z.b
 maxerr=0.
 for a in range(n):
  ph=phi[a];F=forces(z,z.l,10*(1+.01*ph[:4]))
  t=b.temp[:,0,None]*(ph[4]+b.a*ph[10]+z.fold*ph[11])[None,:]+b.temp[:,1,None]*ph[5]
  s=np.zeros((len(z.fixed),z.q));s[b.iz]=ph[6:10,None]*1.e-6
  j=I[a]<z.m
  u,_=direct(z,F,I[a,j],D[a,j],thermal=t,support=s)
  y=(u-b.U0)[b.p].T.ravel()/b.delta
  maxerr=max(maxerr,np.max(abs(y-e[a])))
 assert maxerr<1.e-5
 return dict(p=len(z.s),n=n,white_max=maxerr)
def inner(a,b):return np.einsum('ij,ij->i',a,b)
def projector(z,k):
 assert k in (0,11,12)
 w=kit(z,z.s)
 n=z.q*z.h
 A=z.S[:,:k]*z.tau[:k]
 if k:
  Q,_=qr(np.vstack([A,np.eye(k)]),mode='full')
  P=Q[:,k:]
 else:P=np.eye(n)
 assert np.max(abs(P.T@P-np.eye(n)))<1.e-9
 if k:assert np.max(abs(np.vstack((A,np.eye(k))).T@P))<1.e-8
 T=w.T@P[:n];X=w.X@P[:n];i,j=z.pairs.T
 a=inner(T,T)
 w.T=T;w.X=X;w.A=a;w.ij=inner(T[i],T[j]);w.ix=inner(T[i],X);w.jx=inner(T[j],X)
 w.xx=inner(X,X);w.flip=a[i]>a[j];w.P=P;w.k=k;w.tau=z.tau[:k];w.limit=chi2.ppf(.995,n)
 return w
def transform(w,y,b):
 return np.c_[y,b[:,:w.k]/w.tau]@w.P
def residual(z,w,y,b,I,D):
 # Condition on the highest scoring set, refit only the disturbance parameters in the damaged system.
 out=[];err=[];k=w.k;eye=np.eye(k)
 for u in range(0,len(I),256):
  a=slice(u,u+256);d=change(z,I[a],D[a])
  Y=y[a]-d[:,:,0]
  if k:
   A=(z.S[None,:,:k]+d[:,:,1:k+1])*w.tau
   aux=b[a,:k]/w.tau
   At=A.transpose(0,2,1)
   X=np.linalg.solve(At@A+eye,At@Y[:,:,None]+aux[:,:,None])
   r=Y-(A@X)[:,:,0]
   rr=(X[:,:,0]-aux)
   err.append((r*r).sum(1)+(rr*rr).sum(1));out.append(X[:,:,0]*w.tau)
  else:err.append((Y*Y).sum(1));out.append(np.empty((len(Y),0)))
 return np.concatenate(err),np.vstack(out)
if __name__=='__main__':
 print([check(setup(p))for p in [4,6]])

