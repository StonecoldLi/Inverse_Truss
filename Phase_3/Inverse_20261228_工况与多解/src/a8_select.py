"""Choose nominal detection weights before a separate trial.
Speeds of equal-variance evidence coordinates and conservative nonnegative alarm increments.
"""
from a8_probe import *
def noise(z,power=18,seed=158):
 # Sobol coordinates assigned by weakest-first, for DESIGN ONLY.
 n=len(z.t);ix=z.d.argsort()
 mat=z.r[ix][:,ix];q=np.linalg.cholesky(mat+np.eye(n)*1.e-12)
 r=stats.qmc.Sobol(n,scramble=True,seed=seed)
 return q[np.argsort(ix)]@ndtri(r.random_base2(power)).T
def cond(z,t,b,e,i):
 h=e.max(1)
 v=z.d[i]*z.r[i];a=v+b
 own=e[i]+a[i];idx=np.arange(len(t))
 comp=np.flatnonzero((a+h>=own.min())&(idx!=i))
 k=np.zeros_like(own,dtype=np.int16)
 for j in comp:k+=e[j]+a[j]>=own
 # A sufficient alarm at all greater severities. Use own and other positive directions.
 x=np.zeros_like(own)
 for j in np.flatnonzero((v>=1.e-7)&(h+v>t-18/z.d)&(idx!=i)):
  x+=np.exp(np.minimum(0.,(e[j]+v[j]-t[j])*z.d[j]))
 cutoff=np.where(k>2,-50.,own-b[i]-np.log(np.maximum(1.e-150,1.-x))/z.d[i])
 return cutoff
def healthy(z,t,seed,n=32):
 sx=[]
 for u in range(n):
  e=gaussian(z,65536,seed+u)
  sx.append(alarm(z,t,e))
 return np.mean(sx),np.std(sx)/np.sqrt(n)
def design_t(c,t,b,e,tgt):
 # Fixed ordering; update all thresholds by quantile, only the weak arms are expected to bind.
 ix=np.where(c.d<5.6)[0];expected={}
 for i in ix:
  s=cond(c,t,b,e,i)
  q=np.quantile(s,1.-tgt[i])
  expected[int(i)]=[round((s>t[i]).mean(),6),q]
  if q>-10.:t[i]=q
 return t,expected
def go(j):
 z=prepare_design(j)
 e=noise(z,18,202+j)
 t=z.t.copy();b=-np.minimum(t,4.3)
 b[18]+=.28;b[72]+=.22
 goal=np.where(z.d<4.1,.803,np.where(z.d<4.7,.804,.812))
 for k in range(3):
  t,ex=design_t(z,t,b,e,goal)
  ix=sorted(ex,key=lambda x:ex[x][0])[:5]
  print(j,k,[(i+1,ex[i][0])for i in ix],min(t),flush=True)
 print('health',j,healthy(z,t,11500+100*j,24),flush=True)
 dum(R/f'A7/a8_sel{j}.json',dict(t=t,b=b,goal=goal))
 del e
 y=noise(z,16,170+j);v,miss,_=potency(z,t,b,y)
 ix=v.argsort()[:10]
 print('min',ix+1,v[ix],'rank',miss[ix],flush=True)
if __name__=='__main__':
 for j in [1,0]:go(j)
