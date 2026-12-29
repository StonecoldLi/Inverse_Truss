"""Independent measurements of sparse load/temperature/restraint changes. CPU-only definitions."""
from conditions import *
from scipy.stats import chi2,norm,ncx2
from scipy.integrate import quad
from functools import lru_cache
from grid_gate import filtered
WEAK=('one_F','one_T','one_G','one_slope','one_Z','small_mix')
ALL=tuple(scenarios)+WEAK
def cutoff(k):return norm.isf(-math.expm1(math.log1p(-.0001)/k)/2)
def detect_sum(z,k,q=1):return ncx2.sf(chi2.isf(.0001,k),k,z*z*q)
def detect_max(z,k,q=1):
 t=cutoff(k);a=z*math.sqrt(q)
 return 1.-(norm.cdf(t-a)-norm.cdf(-t-a))*(1.-.0001)**((k-1.)/k)
def detect_temp(z,q=1):return ncx2.sf(4.2**2,3,z*z*q)
def detect_z(z,n,q=1):
 a=z*math.sqrt(q)
 # X is the absolute standardized reading on the active support.
 def f(x):return (norm.pdf(x-a)+norm.pdf(x+a))*(1.-2.*norm.sf(x))**(n-1)
 return quad(f,5.,max(a+11.,16.),epsabs=2.e-13,epsrel=2.e-13)[0]
def bmin(fn,goal=.999):
 for i in range(1,128):
  if fn(i)>=goal:return i
 raise ValueError(goal)
@lru_cache(None)
def repeats(k,n):return bmin(lambda j:detect_max(2.,k,j)),bmin(lambda j:detect_temp(2.,j)),bmin(lambda j:detect_z(2.5,n,j))
def counts(z):
 nf,nt,ns=z.d['repeats']
 return np.r_[np.full(z.q,nf),nt,nt,np.full(z.nz,ns),nt]
def configure(z):
 z.tau=z.tau/np.sqrt(counts(z));z.noise_width=z.d['noise_width']
 return z
def events(z,aux):
 j=z.q;W=aux/z.tau;B=abs(W[:,j+2:-1])
 if z.d['test_load']=='maximum':f=np.max(abs(W[:,:j]),axis=1)>cutoff(j)
 else:f=np.square(W[:,:j]).sum(1)>chi2.isf(.0001,j)
 t=(W[:,[j,j+1,-1]]**2).sum(1)>4.2**2
 v=np.where(B.max(1)>5.,B.argmax(1)+1,0)
 return np.column_stack([f,t,v]).astype(np.uint8)
def get_block(z,aux):
 info=events(z,aux)
 code=info[:,2].astype(int)+(z.nz+1)*info[:,1]
 if z.d['rule']=='full':code[:]=-1
 return info,code
def marked(z,code):return z if code<0 else filtered(z,int(code))
def power():
 a=[];b=[]
 for k in (2,4,8,16,32,64):
  t=cutoff(k)
  for pct in [0.,.05,.1,.15,.20,.25,.30,.4,.5]:
   w=pct/.05
   a.append(dict(k=k,pct=pct,critical=t,one_sum=detect_sum(w,k),one_max=detect_max(w,k),all_sum=detect_sum(w*math.sqrt(k),k),
      all_max=1.-(norm.cdf(t-w)-norm.cdf(-t-w))**k,one_known=norm.cdf(norm.ppf(.0001)+w),
      one_known_5pc=norm.cdf(norm.ppf(.05)+w)))
  for label,f in [('sum_F',lambda j:detect_sum(2.,k,j)),('max_F',lambda j:detect_max(2.,k,j))]:
   m=bmin(f)
   b.append(dict(name=label,channels=k,error=.05,shift=.10,q=m,one=f(1),previous=f(m-1),prob=f(m),sd=.05/math.sqrt(m)))
 for name,k,sd,amp,f in [('T',3,.05,.10,lambda j:detect_temp(2.,j))]+[('Z',z,2.,5.,lambda j,z=z:detect_z(2.5,z,j))for z in (4,22,26)]:
  m=bmin(f)
  b.append(dict(name=name,channels=k,error=sd,shift=amp,q=m,one=f(1),previous=f(m-1),prob=f(m),sd=sd/math.sqrt(m)))
 assert all(x['one_max']<=x['one_known']+1.e-12 and x['one_sum']<=x['one_known']+1.e-12 for x in a)
 assert all(x['previous']<.999<=x['prob'] for x in b)
 tab(T/'B27_power.csv',a);tab(T/'B27_repeats.csv',b)
 print([v for v in b if v['channels']in (3,8,26)],flush=True)
if __name__=='__main__':power()
