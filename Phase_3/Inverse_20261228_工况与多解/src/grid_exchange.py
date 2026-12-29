"""Grid search for Phase_3. Development uses nominal models only.
Search score is never a certificate. The grouped re-evaluation uses new independent Monte Carlo streams.
"""
from conditions import *
from scipy.special import ndtr,ndtri
from scipy.linalg import cho_factor,cho_solve
import argparse
class Grid:
 def __init__(self,g,k=8,r=8,eta=0.,sd=1.25):
  self.g=g;self.k=k;self.r=r;self.eta=eta;self.sd=sd
  self.m=m=stage(g);self.eff=eff=sd*np.sqrt(1+(r-1)*eta)
  self.D=Design(m,9.95,eff,'XYZ',r,k)
  assert m.limit.min()>9.95
  self.z=z=setting(self.cfg(np.array([k]),np.arange(k)))
  self.n=n=len(m.nodes);self.ix=np.arange(n);self.w=m.w;self.rho=m.rho;self.delta=z.delta
  self.N=m.N1*9.95
  self.V=m.V[m.xyz]/z.delta
  u,n0=direct(z.M,forces(z.M,self.ix,9.95))
  self.U=u[m.xyz].transpose(2,0,1)*(.01*.05/z.delta)
  assert np.max(abs(n0.T-self.N))<1.e-7
  t=np.pad(z.temp,((0,0),(0,z.nz)))
  s=np.zeros((len(z.M.fixed),z.nz+2));s[z.iz,np.arange(z.nz)+2]=1.e-6
  self.H=direct(z.M,np.zeros((len(z.M.free),t.shape[1])),thermal=t,support=s)[0][m.xyz]*z.tau[None,None,k:-1]/z.delta
  self.bias=-ndtri(.06*m.w)
  c=.170/(1.-.170*m.rho)
  self.A=(self.V**2).sum(1)*(c/self.bias)**2
  self.B=self.N**2
  self.sumB=self.B.sum(0)
  self.am=np.linspace(.1,.25,13)[:,None];self.cc=self.am/(1-self.am*m.rho[None])
 def cfg(self,s,l):
  return dict(key='candidate',noise_width=3*len(s),eta=self.eta,frame_sd=self.sd,**self.D.asdict(s,l))
 def criterion(self,e):
  return float(ndtr(self.cc*np.sqrt(np.maximum(e,0.))-self.bias).mean(0)@self.w)
 def exact(self,s,l):
  # Per load first eliminate the force measurement, then all common nuisance variables.
  V=self.V[s].reshape(3*len(s),-1)
  H=self.H[s].reshape(3*len(s),-1)
  U=self.U[l][:,s].reshape(len(l),-1);U=U/np.sqrt(1+(U**2).sum(1,keepdims=True))
  N=self.N[l];Z=U@V;W=U@H
  E=(N*N).sum(0)*(V*V).sum(0)-((Z*N)**2).sum(0)
  G=H.T@H;B=H.T@V
  C=self.k*G-W.T@W
  F=B*N.sum(0)-W.T@(Z*N)
  a=self.z.a
  J=a.sum()*G[0]-(W[:,0]*a)@W
  H0=a@a*G[0,0]-np.sum((a*W[:,0])**2)
  A=np.block([[C,J[:,None]],[J[None],np.array([[H0]])]])+np.eye(len(C)+1)
  X=np.vstack([F,B[0]*(a@N)-(a*W[:,0])@(Z*N)])
  val=E-(X*cho_solve(cho_factor(A),X)).sum(0)
  assert val.min()>-1e-6
  return np.maximum(val,0)
 def check(self,s,l):
  z=setting(self.cfg(s,l));U=np.linalg.qr(np.vstack([z.A*z.tau,np.eye(z.k)]))[0]
  val=(z.T0*z.T0).sum(1)-((z.T0@U[:z.n])**2).sum(1)
  e=self.exact(s,l);err=abs(val-e).max()
  assert max(abs(val-e)/np.maximum(1.,e))<1e-7
  return self.criterion(e),err
 def rank(self,s,l):return self.criterion(self.exact(s,l))
 def select(self,gen,p,start,scale,iters):
  # Rational approximation to the Gaussian detection curve, efficient for thousands of swaps.
  A=self.A/scale;B=self.B;w=self.w
  s,l=map(lambda t:np.array(t,dtype=int),start)
  assert len(s)==p and len(l)==self.k and len(set(s)|set(l))==p+self.k
  def f(e):return 1-((1./(1.+e**2))@w)
  X=A[s].sum(0);Y=B[l].sum(0);v=f(X*Y)
  for epoch in range(iters):
   free=np.ones(self.n,dtype=bool);free[s]=free[l]=False
   opt=v;sl=None
   # Load substitution, including a direct swap with a station.
   for b,t in enumerate(l):
    cand=self.ix[free | np.isin(self.ix,s)]
    q=X+np.where(free[cand,None],0.,A[t]-A[cand])
    score=f((Y-B[t]+B[cand])*q)
    j=score.argmax();nv=score[j]
    if nv>opt+1.e-10:
     opt=nv;sl=s.copy(),l.copy();j0=cand[j]
     if not free[j0]:sl[0][s==j0]=t
     sl[1][b]=j0
   if free.any():
    costs=f((X-A[s])*Y)
    idx=np.argsort(-costs)[:min(p,6)]
    other=self.ix[free];dv=f((X+A[other])*Y)
    add=other[np.argsort(-dv)[:min(len(other),6)]]
    for side,indices,players in ((0,idx,other),(1,add,s)):
     for k in indices:
      val=f((X-A[s[k]]+A[players])*Y)if not side else f((X+A[k]-A[players])*Y)
      b0=val.argmax()
      if val[b0]>opt+1.e-10:
       opt=val[b0];sl=s.copy(),l.copy()
       if side:sl[0][b0]=k
       else:sl[0][k]=players[b0]
   if sl is None:break
   s,l=sl;X=A[s].sum(0);Y=B[l].sum(0);v=opt
   assert abs(v-f(X*Y))<1.e-10 and len(set(s)|set(l))==p+self.k
  return s,l,v
 def starts(self,p,count,seed):
  gen=rng(2740,seed,self.g,p,self.k)
  base=J(L/('B5.json' if self.k==8 else 'B9.json'))
  d=next(u for u in base['designs']if u['g']==self.g)
  s,l=indices(self.m,d);s=np.r_[s,np.setdiff1d(self.ix,np.r_[s,l])]
  yield s[:p],l
  for i in range(max(0,count-1)):
   v=gen.permutation(self.n);l=v[:self.k];s=v[self.k:self.k+p]
   yield s,l
 def search(self,p,starts,seed,steps=34):
  seq=[];gen=rng(2741,self.g,p,self.r,seed);st=time.perf_counter()
  for i,(s,l)in enumerate(self.starts(p,starts,seed)):
   if i==0:
    f,e=self.check(s,l);seq.append(self.rec('original',s,l,f,0.,i,e))
   scale=[1.,1.,1.,.88,1.08,.95][i%6]
   ss,ll,y=self.select(gen,p,(s,l),scale,steps)
   sc=self.rank(ss,ll);seq.append(self.rec('opt',ss,ll,sc,scale,i,0.))
  print(self.g,p,'best',round(max(q['proj']for q in seq),6),'before',round(seq[0]['proj'],6),'seconds',round(time.perf_counter()-st,1),flush=True)
  return seq
 def rec(self,stage,s,l,score,scale,init,error):
  return dict(g=self.g,k=self.k,r=self.r,eta=self.eta,p=len(s),stage=stage,proj=score,scale=scale,init=init,error=error,
    stations=' '.join(map(str,self.m.nodes[s]+1)),loads=' '.join(map(str,self.m.nodes[l]+1)))
 def fromrow(self,row):
  return tuple(np.searchsorted(self.m.nodes,np.array([int(i)for i in row[k].split()])-1)for k in ('stations','loads'))
def run():
 keys=[(25,50),(35,23),(45,17),(25,40),(35,20),(45,14),(25,30),(35,17),(45,12)]
 objects={};rec=[]
 for g,p in keys:
  if g not in objects:objects[g]=Grid(g)
  x=objects[g];rec+=x.search(p,12,0)
  tab(K/'B24_网架交换预选.csv',rec)
if __name__=='__main__':run()
