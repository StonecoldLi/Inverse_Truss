"""A8. Lower bounds on the common alarm probability required by multiple alternatives."""
from guarantee import *
from functools import lru_cache
from scipy.optimize import minimize,root
@lru_cache(maxsize=15)
def mesh(n):
 x=ndtri(np.arange(1,n)/n)
 return np.r_[-np.inf,x],np.r_[x,np.inf]
def alt(x,d,r,t,u):
 # conditional expected min(1,L1*w1+L2*w2), L1 at x and L2 conditioned on u
 a,b=d;g,h=t;s=b*np.sqrt(1-r*r)
 X=np.exp(np.minimum(0,a*(x-g)))
 cap=1-X
 loc=b*(r*u-h) if r else np.full_like(x,-b*h)
 z=(np.log(np.maximum(cap,1e-90))-loc)/s
 return X+np.where(cap>0,cap*ndtr(-z)+np.exp(np.minimum(loc+.5*s*s,680))*ndtr(z-s),0.)
def dual(d,r,t,n=256,approx=False):
 w=np.exp(d*(d*.5-t))
 if approx:
  m=ndtri((np.arange(n)+.5)/n)
  return alt(m,d,r,t,m).mean()-.2*w.sum()
 a,b=mesh(n)
 return alt(a,d,r,t,a if r>=0 else b).mean()-.2*w.sum()
def optimize(d,r,n=512):
 t0=d-ndtri(.8)
 f=minimize(lambda t:-dual(d,r,t,n,True),t0,method='Nelder-Mead',options=dict(xatol=1.e-6))
 return f.x,-f.fun
def pair(k,cut=.05):
 m=stage(100);series=all8(k,m)
 out=[]
 for w,s,l in series:
  d,c,u=pattern(m,s,l);ix=d.argsort()[:2];i,j=ix
  v=d[ix];r=c[i,j];t=v-ndtri(.8)
  lb=dual(v,r,t,1024)
  if lb<cut:
   t,app=optimize(v,r)
   lb=dual(v,r,t,16384)
  out.append(dict(k=k,first=i+1,second=j+1,d1=d[i],d2=d[j],r=r,t1=t[0],t2=t[1],
     sites1=(m.nodes[s]+1).tolist(),loads1=(m.nodes[l]+1).tolist(),lower=lb))
 out.sort(key=lambda x:x['lower'])
 tab(T/f'A8_pair{k}.csv',out);print(k,len(out),sum(x['lower']<cut+1.e-8 for x in out),out[0],flush=True)
if __name__=='__main__':
 for k in (11,12,13):pair(k)
