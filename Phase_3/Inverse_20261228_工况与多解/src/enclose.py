"""Interval projections for all proposals supported by the competing explanations."""
from confidence import *
def hull(c,mesh=MESH):
 # Same boxes as confidence.outer, using analytic dot products for the line segment.
 if c.rho.shape[1]==1:return single(c)
 H=c.h[:,None];q=c.hi
 B=c.A;Y=c.y
 ok=np.ones(len(B),bool);lo=np.zeros_like(q);hi=np.zeros_like(q)
 def prod(v,w):return np.einsum('ij,ij->i',v,w)[:,None]
 for i,j in ((0,1),(1,0)):
  A,U,V=[B[:,:,k]for k in (i,j,2)]
  th=c.lo[:,i,None];sh=(c.hi[:,i,None]-th)/mesh
  x=th+sh*(np.arange(mesh)+.5)
  l=c.lo[:,j,None];h=c.hi[:,j,None]
  aa,bb,cc=prod(A,A),prod(U,U),prod(V,V)
  ab,ac,bc=prod(A,U),prod(A,V),prod(U,V)
  bound=(np.sqrt(aa)+h*np.sqrt(cc)+abs(H)*h*h*np.sqrt(bb))/(1-abs(H)*h*c.hi[:,i,None])**2
  u,v,w=prod(A,Y),prod(U,Y),prod(V,Y)
  base=prod(Y,Y)+x*(x*aa-2*u)
  # y0-xA - b*(U + xV + H*x*xA), b = c_j/(1-H*x*c_j).
  dot=v+x*(w-ab+x*(H*u-ac-x*H*aa))
  mag=bb+x*(2*bc+x*(cc+2*H*ab+x*(2*H*ac+x*H*H*aa)))
  b=np.clip(dot/np.maximum(1.e-28,mag),l/(1.-H*x*l),h/(1.-H*x*h))
  norm=base+b*(b*mag-2*dot)
  # Slight outward allowance for cancellation in the expanded product.
  eps=1.e-9+5.e-13*(prod(Y,Y)+aa+bb+cc+1.)
  allow=norm<=(c.radius+bound*sh*.5+1.e-8)**2+eps
  ok&=allow.any(1)
  lo[:,i]=th[:,0]+sh[:,0]*np.argmax(allow,axis=1)
  hi[:,i]=th[:,0]+sh[:,0]*(mesh-np.argmax(allow[:,::-1],axis=1))
 lo[~ok]=0;hi[~ok]=0
 return change(c.rho,lo),change(c.rho,hi),ok
def intersect(low,high,active,est):
 good=active&(high>=low)
 tight=good&(abs(est-low)<=.05)&(abs(est-high)<=.05)
 use=good&(high-low<=.1)
 limit=np.where(use,np.clip(est,np.maximum(.10,high-.05),np.minimum(.25,low+.05)),0.)
 return tight,use,limit
def shared(z,y,o,st=None,a=None):
 raw=o['common_update']
 out=dict(members=[],proposal=[],note='仅考察所有解释的共有杆。合并非空解释的幅值范围，最小改动点估计，使与整个包络相差不超过 5 个百分点。包络宽于 10 个百分点或没有非空解释时暂缓。用于独立同方差的同载模拟，未给工程限值。')
 if not raw:return out
 n=o['size'];assert o['alarm'] and n>0
 l=np.full(len(raw),1.);u=np.zeros(len(raw))
 for r in o['retained']:
  I=np.array(r['members1'])-1
  c=reduce(z,I[None,:],y[None,:],None if st is None else np.array([st]),None if a is None else a[None,:])
  left,right,p=hull(c)
  if not p[0]:continue
  for j,b in enumerate(raw):
   i=r['members1'].index(b['member1'])
   l[j]=min(l[j],left[0,i]);u[j]=max(u[j],right[0,i])
 t=np.array([a0['dhat']for a0 in raw]);exact,save,w=intersect(l,u,np.ones_like(t,dtype=bool),t)
 for j,b in enumerate(raw):
  out['members'].append(dict(member1=b['member1'],bounds=[l[j],u[j]]if l[j]<=u[j]else None,d_orig=t[j],inside_tolerance=bool(exact[j])))
  if save[j]:out['proposal'].append(dict(member1=b['member1'],dhat=w[j],EA_before_N=b['EA_before_N'],EA_updated_N=b['EA_before_N']*(1-w[j])))
 return out
