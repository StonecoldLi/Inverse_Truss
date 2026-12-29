"""Projected profiles over all G100 subsets of up to three changed members.
The NumPy implementation is also the portable inference path.
"""
from core import *
from conditions import setting
from multi import basis
from itertools import combinations
from scipy.linalg import qr
from scipy.stats import chi2
def scheme(p):
 assert p in (3,9)
 d=pick(J(L/'B6.json')['designs'],g=100,p=p).copy()
 d.update(key='C3_p'+str(p),sigma=1.25,eta=0.,frame_sd=1.25)
 return d
def prepare3(p,build=True):
 d=scheme(p);z=basis(d);a=setting(d);z.b=a
 assert z.m==75 and a.k==15 and not set(d['load_nodes1'])&set(d['stations1'])
 z.S=np.vstack((a.A*a.tau,np.eye(a.k)));qmat,rmat=np.linalg.qr(z.S,mode='complete')
 z.P=qmat[:,a.k:];z.limit=chi2.ppf(.995,a.n)
 z.Sym=z.H*np.sqrt(z.k[None,:]/z.k[:,None])
 assert np.max(abs(z.Sym-z.Sym.T))<1.e-11 and np.max(abs(z.Sym.diagonal()-z.rho))<1.e-11
 z.Sym=(z.Sym+z.Sym.T)*.5
 z.Ws=z.W[:,z.s].reshape(z.m,z.h)
 N=z.N/np.sqrt(z.k)[:,None];V=z.Ws*np.sqrt(z.k)[:,None]
 i,j=z.pairs.T
 # Dictionary index 0 is padding, then the 75 diagonal and 2775 cross terms.
 F=np.vstack([np.zeros((1,a.n)),a.T0,(N[i,:,None]*V[j,None,:]+N[j,:,None]*V[i,None,:]).reshape(len(i),-1)])
 z.F=F@z.P[:a.n]
 ix=np.zeros((z.m+1,z.m+1),int)
 ix[i,j]=ix[j,i]=z.m+np.arange(1,len(i)+1);ix[np.arange(z.m),np.arange(z.m)]=np.arange(1,z.m+1)
 z.catalog=np.vstack([np.pad(z.catalog,((0,0),(0,1)),constant_values=z.m),np.asarray(list(combinations(range(z.m),3)),int)])
 z.card=(z.catalog<z.m).sum(1);z.cost=np.log(np.bincount(z.card))
 assert list(np.bincount(z.card))==[1,75,2775,67525]
 x,y=np.array([0,1,2,0,0,1]),np.array([0,1,2,1,2,2])
 l=z.catalog[:,x];r=z.catalog[:,y]
 z.features=ix[l,r];z.H6=np.pad(z.Sym,((0,1),(0,1)))[l,r]
 z.sizes=np.bincount(z.card)
 if build:
  G=z.F@z.F.T
  z.norm=G[z.features[:,:,None],z.features[:,None,:]]
  assert np.isfinite(z.norm).all()
 return z
def project3(z,y,aux):
 return np.column_stack((y,aux/z.b.tau))@z.P
def six(d,H):
 a,b,c,q,v,w=H.T
 a=1./d[:,0]-a;b=1./d[:,1]-b;c=1./d[:,2]-c
 # inverse of [a -q -v; -q b -w; -v -w c]
 t=np.column_stack([b*c-w*w,a*c-v*v,a*b-q*q,q*c+v*w,v*b+q*w,w*a+q*v])
 den=a*t[:,0]-q*t[:,3]-v*t[:,4]
 return t/den[:,None]
def inner(a,b):return np.einsum('ij,ij->i',a,b)
def profile3(H,G,b,loops=5,seed=.175):
 d=np.full((len(b),3),seed,dtype=float)
 for it in range(loops):
  for jj,ids in enumerate([[0,3,4],[3,1,5],[4,5,2]]):
   x=six(d,H);r=x[:,ids]
   w=np.column_stack([r*r,r[:,0]*r[:,1],r[:,0]*r[:,2],r[:,1]*r[:,2]])
   u=np.einsum('ijk,ik->ij',G,w)
   wt=inner(w,u);num=inner(w,b)-inner(x,u)
   alpha=num/np.maximum(wt,1.e-28)
   inv=1./d[:,jj];xx=x[:,jj];a=inv-10.;v=inv-4.
   lam=np.clip(alpha,a/(1.-a*xx),v/(1.-v*xx))
   d[:,jj]=np.clip(1./(inv-lam/(1.+lam*xx)),.10,.25)
 x=six(d,H)
 f=inner(b,x)-.5*inner(x,np.einsum('ijk,ik->ij',G,x))
 return f,d
def score3(z,Y,loops,selected=None,seed=.175):
 bx=Y@z.F.T
 if selected is None:
  selected=np.arange(len(z.card))[None,:].repeat(len(Y),axis=0)
 index=selected.ravel()
 out=[];mag=[]
 for step in range(0,len(index),32768):
  s=slice(step,step+32768);ii=index[s]
  V=bx[np.arange(step,step+len(ii))[:,None]//selected.shape[1],z.features[ii]]
  f,d=profile3(z.H6[ii],z.norm[ii],V,loops,seed)
  out.append(f-z.cost[z.card[ii]]);mag.append(d*(z.catalog[ii]!=z.m))
 return np.concatenate(out).reshape(selected.shape),np.vstack(mag).reshape((*selected.shape,3))
def interaction(z,I,d):
 a=I.clip(0,z.m-1);H=z.H[a[:,:,None],a[:,None,:]]
 D=np.eye(3)[None,:,:]*d[:,:,None]
 return np.linalg.solve(np.eye(3)-d[:,:,None]*H,D)
def offsets(z,I,d):
 # Exact mean and Jacobian with respect to nuisances for fixed d. Raw physical nuisance values.
 idx=I.clip(0,z.m-1);M=interaction(z,I,d)
 v=z.Ws[idx];N=np.concatenate([z.N[idx][...,None],z.b.Jx[idx]],axis=-1)
 return np.einsum('bij,bjqa,bih->bqha',M,N,v,optimize=True).reshape(len(I),z.b.n,-1)
def forward(z,I,d,phi):
 idx=I.clip(0,z.m-1);M=interaction(z,I,d)
 force=z.N[idx]+np.einsum('bijk,bk->bij',z.b.Jx[idx],phi)
 offset=np.einsum('biq,bih->bqh',M@force,z.Ws[idx])
 return phi@z.b.A.T+offset.reshape(len(I),-1)
def post(z,I,d,y,aux):
 out=[];beta=[]
 for start in range(0,len(y),256):
  h=slice(start,start+256);w=offsets(z,I[h],d[h])
  A=(z.b.A[None,:,:]+w[:,:,1:])*z.b.tau
  At=A.transpose(0,2,1);u=y[h]-w[:,:,0]
  theta=np.linalg.solve(At@A+np.eye(z.b.k),At@u[:,:,None]+(aux[h]/z.b.tau)[:,:,None])[:,:,0]
  fit=u-np.einsum('bij,bj->bi',A,theta)
  r=aux[h]/z.b.tau-theta
  out.append(inner(fit,fit)+inner(r,r));beta.append(theta*z.b.tau)
 return np.concatenate(out),np.vstack(beta)
def actual(z,I,d,Y):
 # Independent verification of candidate scores through exact nominal response increments.
 mx=I.clip(0,z.m-1);u=interaction(z,I,d)@z.N[mx]
 Z=np.einsum('biq,bih->bqh',u,z.Ws[mx]).reshape(len(mx),-1)@z.P[:z.b.n]
 return inner(Z,Y-.5*Z)-z.cost[(I<z.m).sum(1)]
def check(z):
 g=rng(124,len(z.s));m=128
 ids=g.integers(0,len(z.catalog),size=m);ids[:6]=[0,1,5,30,76,900]
 I=z.catalog[ids];d=g.uniform(.1,.25,I.shape)*(I<z.m)
 co=six(np.where(I<z.m,d,.175),z.H6[ids])
 L=np.einsum('bj,bjk->bk',co,z.F[z.features[ids]])
 u=np.zeros((m,z.b.k));v=forward(z,I,d,u)@z.P[:z.b.n]
 e=np.max(abs(L-v));assert e<1.e-7
 phi=g.normal(size=(m,z.b.k))*np.r_[np.full(8,.33),.8,.4,np.full(4,40.),.24]
 mu=forward(z,I,d,phi)
 A=offsets(z,I,d)
 err=np.max(abs(A[:,:,0]+np.einsum('bik,bk->bi',A[:,:,1:],phi)+phi@z.b.A.T-mu))
 assert err<1.e-7
 b=z.b;wide=0.
 for q in range(m):
  t=phi[q];F=forces(z,z.l,9.95*(1+.01*t[:8]));a=I[q]<z.m
  temp=b.temp[:,0,None]*(t[8]+b.a*t[-1])[None,:]+b.temp[:,1,None]*t[9]
  supp=np.zeros((len(z.fixed),z.q));supp[b.iz]=t[10:-1,None]*1.e-6
  eq,ax=direct(z,F,I[q,a],d[q,a],thermal=temp,support=supp)
  wide=max(wide,np.max(abs((eq-b.U0)[b.p].T.ravel()/z.sd-mu[q])))
 assert wide<1.e-5
 return dict(p=len(z.s),n=m,max_white=wide,projected=e,aux_error=err)
if __name__=='__main__':
 for num in [3,9]:
  z=prepare3(num)
  print(check(z))
  y=rng(211).normal(size=(1,z.b.n));q,d=score3(z,y,4)
  f=np.concatenate([actual(z,z.catalog[j:j+512],d[0,j:j+512],np.repeat(y,len(z.catalog[j:j+512]),axis=0))for j in range(0,len(z.card),512)])
  print('maximum difference',np.max(abs(f-q[0])))
  assert np.max(abs(f-q[0]))<1.e-6
