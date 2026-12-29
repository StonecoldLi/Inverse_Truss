"""Refine the closest full-station upper bounds using actual rho, actual template lengths, and finer severity bins."""
from grid_discrete import *
from core import rows,pick
def exact(a,t,lam,n,probe=False):
 d=np.linspace(.10,.25,n+1)[None,1:]
 shift=t[:,None]*d/(.175*(1-(a.m.rho[:,None]+1.e-9)*d))
 # Upward cap at 1 on the power, rather than truncating any decision-relevant signal.
 hard=shift[:,0]>17.
 ix=np.flatnonzero(~hard)
 F=shift[ix];w=a.m.w[ix];item=lam/w
 left=np.full(len(ix),-32.)
 right=np.full(len(ix),ndtri(.05))
 for i in range(23 if probe else 35):
  z=(left+right)*.5
  big=(np.exp(np.minimum(90.,-z[:,None]*F-.5*F**2)).mean(1)>item)
  left[big]=z[big];right[~big]=z[~big]
 q=ndtr(left);q[left<=-32.]=0.
 r=ndtr(right[:,None]+F).mean(1)
 upper=.15*lam+a.m.w[hard].sum()+w@r-lam*q.sum()+1.e-7
 return upper,q.sum()
def run_one(a,g,k,eta,ids,n=2048):
 A=a.A*coeff(k,eta)
 X=(A.sum(0)[None,:]*(1.+2.e-12)-A[ids].sum(1))*a.B[ids].sum(1)
 distances=np.sqrt(X)*(1.+1.e-9)
 out=[]
 for nominal,t in zip(ids,distances):
  lo=.001;hi=.95
  for j in range(13):
   mid=(lo+hi)*.5
   if exact(a,t,mid,48,True)[1]>.15:lo=mid
   else:hi=mid
  lam=hi
  up,cost=exact(a,t,lam,n)
  out.append(dict(g=g,k=k,r=64//k,eta=eta,loads=' '.join(map(str,a.m.nodes[nominal]+1)),bins=n,lam=lam,upper=up,excluded=int(up<.80)))
 return out
def main():
 g=35;k=4;eta=.1
 ids=np.load(R/'G35_k4_e10_possible.npy',allow_pickle=False)
 a=setup(g)
 data=run_one(a,g,k,eta,ids);print([(x['loads'],x['upper'])for x in data])
 tab(T/'B29_close.csv',data)
if __name__=='__main__':main()
