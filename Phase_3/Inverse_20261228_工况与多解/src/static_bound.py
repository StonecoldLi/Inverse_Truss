"""G100 static combination of load errors, temperatures and simultaneous displacements of four supports.
Augment observations by exact force values and the shifted six-vector. See B37.
"""
from conditions import *
from contact_probe import trival
def setting0(stations):
 base=J(L/'B35.json')['designs'][0]
 z=setting(dict(base,stations1=list(map(int,stations)),p=len(stations),noise_width=3*len(stations),scalar_reads=378*len(stations)))
 t=slice(z.q,-1);h=z.h
 z.activeA=A=np.vstack([z.A[:,t],np.diag(1./z.tau[t])])
 assert z.k==10 and z.q==3 and z.nz==4
 z.j=z.Jx[:,0,t]
 assert np.array_equal(z.Jx[:,:,t],np.broadcast_to(z.j[:,None,:],(75,3,6)))
 z.U=U=np.zeros((75,len(A),3))
 for i in range(3):U[:,i*h:i*h+h,i]=z.V
 z.H=H=np.linalg.pinv(A)@U
 z.W=W=U-A@H
 z.G=W.transpose(0,2,1)@W
 z.je=np.einsum('ij,ijk->ik',z.j,H)
 z.b=np.array([.25,.15]+[20.]*4);z.t=np.array([1.25,.65]+[100.]*4)
 z.weight=z.m.w
 z.rho=z.m.rho
 assert np.min(1.+.25/(1.-.25*z.rho)*z.je.sum(1))>.90
 return z
def draw(z,block,seed,part):
 gen=rng(3100,seed,part)
 y=gen.uniform(z.b,z.t,(block,6))*gen.choice([-1,1],(block,6))
 e=gen.normal(size=(block,len(z.activeA)))
 dx=gen.uniform(.1,.5,(block,3))*gen.choice([-1.,1.],(block,3))
 f=gen.uniform(0.,1.,block)
 return y,e,dx,f
def evaluate(z,y,e,dx,f,bins=4):
 n=len(y);K=z.N0[None]*(1.+.01*dx[:,None])
 pr=(e@z.W.transpose(1,0,2).reshape(len(z.activeA),-1)).reshape(n,75,3)
 j=y@z.j.T;jh=(K*z.je).sum(2)
 lp=(K*pr).sum(2);ls=pr.sum(2)
 q1=(K*(K.transpose(1,0,2)@z.G).transpose(1,0,2)).sum(2)
 q2=2*(K*z.G.sum(2)).sum(2);q3=z.G.sum((1,2))
 he=z.H.sum(2);hk=[(K*z.H[:,j0]).sum(2) for j0 in range(6)]
 result=0.
 for i in range(bins):
  d=.10+.15*(f[:,None]+i)/bins;c=d/(1.-d*z.rho);det=1.+c*z.je.sum(1);v=(j-c*jh)/det
  ok=np.ones_like(j,dtype=bool)
  for a in range(6):
   u=np.abs(y[:,a,None]-c*(hk[a]+v*he[:,a]))
   ok&=(u>=z.b[a]+1.e-10)&(u<=z.t[a]-1.e-10)
  arg=c*(lp+v*ls)-.5*c*c*(q1+v*(q2+v*q3))
  result=result+ok*np.exp(np.minimum(20.,arg-1.e-8))/det
 return result*(z.weight/bins)
def explore():
 for stations in [[3,10,11,21],[3,10,14,21],[3,11,13,21],[3,10,11,16,21],[3,8,10,14,16,21]]:
  z=setting0(stations);v=[]
  for part in range(28):
   y,e,f,r=draw(z,1024,3101,part)
   v.append(np.column_stack(trival(evaluate(z,y,e,f,r,5))))
  rest,top=np.vstack(v).T;lam=np.quantile(top,.95)
  print(stations,lam,[float(1.+.05*lam-np.minimum(cap,rest+np.minimum(lam,top)).mean())for cap in [1.,2.,4.]],flush=True)
if __name__=='__main__':explore()
