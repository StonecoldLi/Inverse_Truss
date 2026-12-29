"""A7a. Dense physical reassembly, independent tail bounds and frozen designs."""
from guarantee import *
from scipy.special import erfc,ndtri
def full(s,l):
 # independent direct solve, no flexibility response columns or effective force update.
 m=base_model(100);x=m.x;c=m.c
 ix=m.free
 R0=x[c[:,1]]-x[c[:,0]];L0=np.sqrt(np.sum(R0*R0,1));k=m.E*m.A/L0
 full=np.zeros((len(c),x.size))
 for j in range(len(c)):
  for h,sgn in enumerate((-1,1)):
   a=3*c[j,h];full[j,a:a+3]=sgn*R0[j]/L0[j]
 w=full[:,ix];eligible=ix[ix%3==2]//3
 indices=np.searchsorted(ix,3*eligible[np.asarray(s)][:,None]+np.arange(3)).ravel()
 fl=np.zeros((len(ix),len(l)))
 for j,v in enumerate(eligible[np.asarray(l)]):fl[np.where(ix==v*3+2)[0][0],j]=-10000.
 def solve(d):
  return np.linalg.solve(w.T@((k*(1-d))[:,None]*w),fl)[indices].T.ravel()
 base=solve(np.zeros(len(c)))
 raw=np.array([(solve(a)-base)/(1.25e-6/np.sqrt(2)) for a in .1*np.eye(len(c))])
 d=np.sqrt(np.sum(raw*raw,1));U=raw/d[:,None]
 return d,np.clip(U@U.T,-1,1),U
def verify_bounds(d,r,t,b,divs=2048,check_pair=False):
 # Calculate independently as erfc tails on equal *z* intervals rather than conditional mass.
 # Truncate at own mean plus 9 and ignore the omitted nonnegative success probability.
 scores=[]
 for i in range(len(d)):
  z=np.linspace(t[i],d[i]+9.,divs+1)
  masses=np.diff(.5*erfc((d[i]-z)/np.sqrt(2.)))
  own=z[:-1];js=np.flatnonzero(np.arange(len(d))!=i);u=r[i,js,None];a=b[i]-b[js,None]
  trigger=t[js,None];v=np.maximum(own,trigger-a)
  # for u >= 0, the most adverse point may be at the kink. Otherwise it is at the left endpoint.
  thr=np.maximum(trigger,own+a)
  S=thr-np.maximum(u*own,u*v)
  P=.5*erfc(S/np.sqrt(2.*np.maximum(1e-24,1.-u*u)))
  P[(u[:,0]>.999999999)]=1.
  # k-overflow: remove the largest one or two singular event probabilities at each abscissa.
  order=np.sort(P,axis=0)
  ub=np.minimum.reduce([np.sum(order[:-2],axis=0),np.sum(order[:-1],axis=0)/2,np.sum(order,axis=0)/3,np.ones(len(own))])
  scores.append(np.dot(1.-ub,masses)-2.e-7)
 union=np.sum(.5*erfc(t/np.sqrt(2.)))
 joint=0.
 if check_pair:
  i,j=d.argsort()[:2];v=r[i,j];assert 0<v<1
  grid=np.linspace(t[j],9.,20001)
  joint=np.dot(-np.diff(.5*erfc(grid/np.sqrt(2.))),.5*erfc((t[i]-v*grid[:-1])/np.sqrt(2*(1-v*v))))
 return union-joint+2.e-7,np.asarray(scores),joint
def prepare7():
 m=stage(100);a=J(R/'A7/pairsearch.json')['loads'][0];s=a['sites'];l=a['loads']
 out=[];names=[]
 for k,s,l in [(10,s,l),(15,*all8(15,m)[0][1:])]:
  d,r,u=pattern(m,s,l)
  if k==10:
   t=d-ndtri(.833);bias=d*0
  else:
   bias=np.where(d<3.2,1.10,0.)
   t,_,_=design(d,r,bias,.8027,196)
  t=np.round(np.minimum(t,25.),10)
  x,y,U=full(s,l)
  print('cross',max(abs(d-x)),np.max(abs(r-y)),np.max(abs(u-U)),flush=True)
  assert np.max(abs(d-x))<1.e-6 and np.max(abs(r-y))<1.e-6 and np.max(abs(u-U))<1.e-6
  a0,l0,credit=verify_bounds(x,y,t,bias,4096,k==15)
  a1=upper(d,r,t,16384) if k==15 else ndtr(-t).sum()
  l1=lower(d,r,t,bias,4096)
  print(k,a0,a1,l0.min(),l1.min(),flush=True)
  assert max(a0,a1)<.05 and min(l0.min(),l1.min())>.80
  out.extend(dict(k=k,p=len(s),member1=i+1,role=m.role[i],D=d[i],threshold=t[i],bias=bias[i],area=ndtr(-t[i]),
     confirmed=x[i],rule_lb=l1[i],check_lb=l0[i])for i in range(len(d)))
  names.append(dict(**fixed_input(m,np.array(s),np.array(l),10.,'XYZ'),key=f'A7_k{k}',p=len(s),k=len(l),r=4,sigma=1.25,raw=24*len(l)*len(s),threshold=t.tolist(),bias=bias.tolist(),
   direct_D_error=max(abs(d-x)),direct_U_error=np.max(abs(u-U)),alpha_upper=a1,lower=l1.min(),confirmed_a=a0,confirmed_lower=l0.min(),overlap_lb=credit))
 path=L/'A7.json';obj=dict(nh=3000000,nd=2000000,pop=97,M=152,designs=names)
 if path.exists():assert J(path)==obj
 else:dum(path,obj)
 tab(T/'A7_power.csv',out)
if __name__=='__main__':prepare7()

