"""Compare prospective scalar layouts on design samples only."""
from channel_bounds import *
from sample import truth,observe
from scipy.special import erfcx,erf
def spec(m,C,L):
 U=m.V[m.xyz.ravel()[C]]*math.sqrt(2)*1e6/1.25
 N=m.N1[L]*10
 return (N[:,None,:]*U[None,:,:]).reshape(-1,len(m.w)).T.copy()
def sc(m,T,Y):
 x=T@Y.T;A=np.sum(T**2,1)[:,None];s=np.sqrt(A);lo=.1/(1-.1*m.rho[:,None]);hi=.25/(1-.25*m.rho[:,None])
 w=hi-lo;u=np.clip(x/np.maximum(A,1.e-100),lo,hi)
 p=u*(x-.5*A*u);dx=x-u*A;e=abs(dx)*((u==lo)|(u==hi));v=e/np.maximum(np.sqrt(2)*s,1.e-100)
 m1=erfcx(v)-np.exp(-e*w-.5*A*w*w)*erfcx(v+s*w/np.sqrt(2))
 m2=erf(s*(hi-u)/math.sqrt(2))+erf(s*(u-lo)/math.sqrt(2))
 mass=np.where(e>0,m1,m2)*np.sqrt(math.pi/2)/np.maximum(w*s,1.e-100)
 ix=(s[:,0]*w[:,0])<.001
 if ix.any():
  h,g=np.polynomial.legendre.leggauss(4);a=0
  for q,t in zip(h,g/2):
   l=lo[ix]+w[ix]*(q+1)/2-u[ix];a+=t*np.exp(l*dx[ix]-.5*l*l*A[ix])
  mass[ix]=a
 logp=np.log(mass)+p+np.log(m.w[:,None])
 ids=np.argpartition(-logp,3,axis=0)[:3]
 return logsumexp(np.take_along_axis(logp,ids,axis=0),axis=0),ids
def run(m,C,L,n,pop):
 T=spec(m,C,L);i,d=truth(m,n,151,pop)
 H=np.concatenate([sc(m,T,y)[0] for y in observe(T,m.rho,n,None,None,[151,pop,1],768)])
 s=[];idx=[]
 for y in observe(T,m.rho,n,i,d,[151,pop,2],768):
  q,v=sc(m,T,y);s.append(q);idx.append(v)
 h=(np.concatenate(idx,1)==i).any(0);a=np.concatenate(s)
 return [np.mean(h&(a>np.quantile(H,u,method='higher')))for u in [.96,.951]]+[np.mean(h)]
def choose(kind,p):
 m=stage(100);f=npz(R/f'channels/{kind}{p}.npz')
 x=f.table;ts=time.perf_counter();out=[]
 for n,pop,num in [(2400,1,100),(22000,2,12),(130000,3,4)]:
  if pop==1:idx=np.unique(np.r_[np.argsort(-x[:,2])[:num],np.argsort(-x[:,3])[:num]])
  else:idx=[r['id'] for r in sorted([a for a in out if a['pop']==pop-1],key=lambda d:-d['score'])[:num]]
  for j in idx:
   C=f.ss[int(x[j,0])];L0=f.L[int(x[j,1])];u=run(m,C,L0,n,pop)
   out.append(dict(id=int(j),n=n,pop=pop,score=u[1],standard=u[0],any=u[2],channels0=C,nodes1=m.nodes[C//3]+1,axes=''.join('XYZ'[i%3]for i in C),loads1=m.nodes[L0]+1))
  print(n,len(idx),'best',max((a for a in out if a['pop']==pop),key=lambda d:d['score']),round(time.perf_counter()-ts,2),flush=True)
  dum(R/f'channels/design_{kind}{p}.json',out)
if __name__=='__main__':
 for what in sys.argv[1:]or['Z4']:choose(what[:-1],int(what[-1]))
