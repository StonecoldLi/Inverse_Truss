"""Separate numerical argument for G100 one-station lower bound. Does not import the envelope solver."""
from core import *
import itertools
from scipy.special import erfc
def bound():
 z=model(100)
 F=forces(z,np.arange(z.Nsite),10.)
 u=z.lu.solve(F)
 N=z.k[:,None]*(z.B@u)
 C=np.array(list(itertools.combinations(range(len(z.nodes)),4)))
 assert np.all(abs(N.T-stage(100).N1*10)<1.e-6)
 l2=(N.T[C]**2).sum(1)
 # Fix lambda in advance. Even allow a different healthy q_i for every severity.
 lam=.23;cost=lam/z.w
 nd=40;ds=.1+.15*(1+np.arange(nd))/nd
 def cdf(x):return erfc(-x/math.sqrt(2))/2
 ans=[]
 for k,pt in enumerate(z.xyz):
  v=np.sqrt((z.V[pt]**2).sum(0))/(1.25e-6*math.sqrt(2/4))
  a=np.sqrt(l2)*v
  val=np.zeros(len(C))
  for d in ds:
   e=a*(d/(1-z.rho*d))
   opt=np.minimum(-1.6448536269514722,-np.log(cost)/np.maximum(1.e-100,e)-.5*e)
   gain=cdf(opt+e)-cost*cdf(opt)
   val+=np.maximum(gain,0)@z.w
  v=val/nd+.15*lam+1.e-7;j=np.argmax(v)
  ans.append(dict(g=100,node1=z.nodes[k]+1,max_bound=v[j],max_layout=(z.nodes[C[j]]+1).tolist(),combinations=len(C),excluded=int(v[j]<.8)))
  print(k,v[j])
 assert max(x['max_bound']for x in ans)<.80
 tab(K/'G100_一站独立放松核查.csv',ans)
if __name__=='__main__':bound()

