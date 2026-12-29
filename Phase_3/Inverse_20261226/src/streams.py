"""Generator only. Does not import the scorer. Masters are unique per batch."""
from config import *
def rng(*a):return np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261226,*map(int,a)])))
def counts(plan):
 L=len(plan['graphs']); return np.stack([rng(plan['key'],10,j).multinomial(n,[1/L]*L) for j,n in enumerate(plan['n'])],1)
def roster(M,plan,nn):
 g=int(M.g);seed=plan['key'];N=sum(nn);role=rng(seed,20,g).integers(3,size=N)
 ix=np.zeros(N,int)
 for i,name in enumerate(('upper_chord','lower_chord','web')):
  J=role==i;ix[J]=rng(seed,21,g,i).choice(np.where(M.role==name)[0],size=J.sum())
 d=rng(seed,22,g).uniform(.1,.25,size=N)
 if 'levels' in plan:d=rng(seed,23,g).choice(plan['levels'],size=N)
 st=np.repeat(np.arange(3),nn);d[st<2]=0;ix[st<2]=-1
 o=rng(seed,24,g).permutation(N);token=rng(seed,25,g).integers(0,2**63,size=N,dtype=np.uint64)
 assert len(np.unique(token))==N
 return token,st[o],ix[o],d[o]
def error(M,key,l,rep,frame):
 return rng(key,30,int(M.g),l,rep,frame)
def noise(M,plan,n,configs):
 # Dictionary rows [free displacement; lower-chord extension / L], per physical load and repeat.
 data={}; width=len(M.free)+len(M.lower)
 for c in configs:
  for i,l in enumerate(c.ld):
   rep=(c.ld[:i]==l).sum()
   if (l,rep) in data:continue
   r=[error(M,plan['key'],l,rep,j) for j in range(2)]
   a=np.empty((n,width))
   for k in range(0,n,512):
    block=a[k:k+512];r[1].standard_normal(out=block);block-=r[0].standard_normal(block.shape);block/=np.sqrt(2)
   data[l,rep]=a
 return data
def released(M,c,err,ix,t,d,alt=None):
 slots=np.r_[c.rows,len(M.free)+np.searchsorted(M.lower,c.me)]
 if len(c.me):assert np.array_equal(M.lower[np.searchsorted(M.lower,c.me)],c.me)
 y=signal(M,c,t,d,alt).reshape(len(d),len(c.ld),-1)
 for k,l in enumerate(c.ld):
  rep=(c.ld[:k]==l).sum();y[:,k,:]+=err[l,rep][ix][:,slots]
 return np.ascontiguousarray(y.reshape(len(d),-1))
def replay(M,c,plan,seq,t,d):
 # Regenerate a single pair of frame errors, without regenerating other cases.
 W=len(M.free)+len(M.lower);slots=np.r_[c.rows,len(M.free)+np.searchsorted(M.lower,c.me)]
 a=[]
 for frame in range(2):
  y=[]
  for k,l in enumerate(c.ld):
   rep=(c.ld[:k]==l).sum()
   u=error(M,plan['key'],l,rep,frame)
   for j in range(0,seq,512):u.standard_normal((min(seq-j,512),W))
   y.append(u.standard_normal(W)[slots])
  a.append(np.array(y))
 return np.array(a)
