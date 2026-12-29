"""G100 matching-direction designs for the minimum-over-rods objective.
D, correlations and bounds use only the nominal system and the noise model.
"""
from every_test import *
from scipy.special import ndtr,ndtri
def all8(k,m):
 A,B=powers(m);u,V=subsets(17,8)
 D=np.sqrt((V@A)*B.sum(0));req=ndtr(ndtri(.8)-D);s=u[(D.min(1)>2.4864)&(req.sum(1)<=.150001)]
 l,N=subsets(17,k)
 val=N@B;d=np.sqrt(val*A.sum(0));ok=(d.min(1)>2.4864)&(ndtr(ndtri(.8)-d).sum(1)<=.150001)
 w=val[ok];l=l[ok]
 vals=[]
 for x in s:
  q,r=requirements(w,A[x].sum(0));u=(q>=2.4864)&(r<=.150001)
  for j in np.where(u)[0]:vals.append((r[j],x,l[j]))
 return sorted(vals,key=lambda x:x[0])
def intersect(a,b,r,n=512):
 # lower bound P(X>=a,Y>=b) by left-endpoint rectangles in probability.
 assert 0<=r<1
 z=-ndtri(ndtr(-a)*(1.-np.arange(n)/n))
 return ndtr(-a)*ndtr((r*z-b)/np.sqrt(1-r*r)).mean()
def upper(d,r,t,b=512):
 ix=d.argsort()[:2];i,j=ix
 z=intersect(t[i],t[j],r[i,j],b)if r[i,j]>0 else 0.
 return ndtr(-t).sum()-z
def prob(d,r,t,bias,i,n=96):
 # Integral of a lower bound on list entry for i. Monotone in the true (own-score) mean.
 a=d[i];w=r[i].copy();w[i]=-1.;s=np.sqrt(np.maximum(0,1-w*w))
 good=ndtr(a-t[i])
 z=(a-ndtri(good*(1-np.arange(n)/n)))[:,None]
 e=bias[i]-bias
 v=np.maximum(z,t-e)
 tmp=(w*np.where(w>=0,v,z)-v-e)/np.maximum(s,1.e-16)
 q=ndtr(tmp)
 q[:,w>1-1e-12]=1;q[:,i]=0
 top=np.partition(q,-2,axis=1)[:,-2:]
 total=q.sum(1)
 loss=np.minimum(np.minimum(total/3,(total-top[:,1])/2),total-top.sum(1))
 return good*(1.-np.mean(np.minimum(1.,loss)))
def lower(d,r,t,bias,n=96):
 return np.asarray([prob(d,r,t,bias,i,n)for i in range(len(d))])
def design(d,r,bias,tgt=.801,n=80,it=7):
 t=d-ndtri(tgt)
 for _ in range(it):
  g=lower(d,r,t,bias,n)
  c=ndtr(d-t)
  if g.min()>=tgt-.00005:break
  t=d-ndtri(np.minimum(.9999,c*tgt/g))
 return t,upper(d,r,t),lower(d,r,t,bias,n)
def stats():
 m=stage(100)
 for k in [12,13,14,15,17]:
  vv,s,l=all8(k,m)[0];d,r,_=pattern(m,s,l);z=np.argsort(d)
  print('k',k,'lower',vv,'r',r[z[0],z[1]],'base',upper(d,r,d-ndtri(.8)))
  for b in [0,.35,.75,1.2,2]:
   bias=np.where(d<3.2,b,0.)
   t,up,pr=design(d,r,bias)
   print('bias',b,'upper',round(up,6),'min',round(pr.min(),5),'req',ndtr(d[z[:6]]-t[z[:6]]).round(4))
if __name__=='__main__':stats()

