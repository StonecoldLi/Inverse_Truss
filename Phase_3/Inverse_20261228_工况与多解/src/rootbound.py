"""An independent separable supporting-plane relaxation on the geometric mean of modal energies."""
from practical_bound import *
class Root(Power):
 def __init__(self,m,lam,grid=320,bins=80,levels=16):
  self.w=m.w;self.lam=lam;self.parts=[];n=np.rint(1/(3*self.w)).astype(int);codes=np.ceil(m.rho*levels)
  assert np.max(abs(self.w-1/(3*n)))<1.e-12
  for c,j in np.unique(np.c_[codes,n],axis=0):
   ix=np.flatnonzero((c==codes)&(j==n))
   y,_=gridpower(int(c),int(j),lam,grid,bins,levels)
   self.parts.append((ix,*support(np.linspace(0.,13.,grid+1),y)))
def separable(A,B,k,p,H,steps=96,disjoint=True):
 mx=A.sum(0);my=B.sum(0);d=np.sqrt(mx*my)
 an=np.divide(A,mx,out=np.zeros_like(A),where=mx>0)
 bn=np.divide(B,my,out=np.zeros_like(B),where=my>0)
 x=np.full(A.shape[1],p/len(A));y=np.full(B.shape[1],k/len(B))
 best=1.;arg=-1
 for i in range(steps):
  a,b=H.tangent(d*np.sqrt(x*y))
  coef=np.sqrt((y+1.e-12)/(x+1.e-12))
  s=.5*b*d
  rows=bn@(s/coef);cols=an@(s*coef)
  if disjoint:l,t=assignment(rows,cols,k,p)
  else:l,t=top(k,rows),top(p,cols)
  val=a+rows[l].sum()+cols[t].sum()
  if val<best:best=val;arg=i
  xx=an[t].sum(0);yy=bn[l].sum(0)
  if val-(a+b@(d*np.sqrt(x*y)))<1.e-6:break
  step=2./(i+4);x+=step*(xx-x);y+=step*(yy-y)
 return dict(upper=min(1.,best+1.e-7),iteration=arg,lam=H.lam)
def probe():
 m=stage(25);A,B=inputs(m,9.95,1.25,8,'XYZ',0.);t=time.perf_counter()
 hs=[Root(m,lam)for lam in (.15,.08,.25,.03,.40)]
 for p in [5,10,20,30,40,50,60,65]:
  r=[separable(A,B,8,p,h,70)for h in hs]
  print(p,min(r,key=lambda a:a['upper']),round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':probe()
