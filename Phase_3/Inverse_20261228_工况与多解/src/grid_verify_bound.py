"""Verify grid certificates independently of the search. Uses base models only.
Dense stiffness solution, a separate score grid, direct suprema with no lookup, and dynamic programming.
"""
from core import *
from functools import lru_cache
def base(g):
 m=base_model(g)
 b=np.zeros((len(m.c),m.x.size));k=np.zeros(len(b))
 for j,(r,s)in enumerate(m.c):
  ray=m.x[s]-m.x[r];d=np.linalg.norm(ray)
  b[j,3*r:3*r+3]=-ray/d;b[j,3*s:3*s+3]=ray/d;k[j]=m.E[j]*m.A[j]/d
 b=b[:,m.free];v=np.linalg.solve(b.T@(k[:,None]*b),b.T)
 rho=(b*v.T).sum(1)*k;sites=m.free[m.free%3==2]//3
 axes=np.searchsorted(m.free,3*sites[:,None]+np.arange(3))
 assert np.array_equal(m.free[axes],3*sites[:,None]+np.arange(3))
 load=-9950.*np.eye(len(m.free))[:,axes[:,2]]
 N=k[:,None]*(b@np.linalg.solve(b.T@(k[:,None]*b),load))
 R=(v[axes]*v[axes]).sum(1);C=N.T**2
 return NS(R=R,C=C,m=m,rho=rho,w=weight(m.role))
@lru_cache(maxsize=256)
def tabulate(code,n,lam,grid,bins,levels):
 # Bracket a maximum in z=Phi^{-1}(q), upper endpoints in relative stiffness loss.
 coeff=lam*3*n;d=np.linspace(.10,.25,bins+1)[1:]
 delta=np.linspace(0.,13.,grid+1)[1:,None]*d/(.175*(1-code*d/levels))
 lo=np.full(grid,-32.);hi=np.full(grid,ndtri(.05))
 for _ in range(33):
  mid=(lo+hi)*.5
  a=-delta*(mid[:,None]+.5*delta)
  pos=np.sum(np.exp(np.minimum(a,100.)),axis=1)>bins*coeff
  hi=np.where(pos,hi,mid);lo=np.where(pos,mid,lo)
 # Since true optimum cannot be left of a low endpoint (unless not bracketed for tiny d), subtract only the known cost.
 qlo=np.where(lo==-32.,0.,ndtr(lo))
 val=ndtr(hi[:,None]+delta).mean(1)-coeff*qlo
 return np.r_[np.clip(val+2.e-11,0.,1.),1.]
def assign_dp(charge,n,p,k):
 v=np.full((p+1,k+1),-np.inf,dtype=np.longdouble);v[0,0]=charge[-1]
 for i in range(n):
  a=v.copy()
  v[1:]=np.maximum(v[1:],a[:-1]+charge[i])
  v[:,1:]=np.maximum(v[:,1:],a[:,:-1]+charge[i+n])
 return float(v[p,k])
def single(c,base0):
 m=base0;G=int(c.grid);B=int(c.bins);lvl=int(c.levels);lam=float(c.lam)
 e=float(c.eta);r=int(c.r);p=int(c.stations);k=int(c.k)
 A=m.R*(.175e6)**2/(2*1.25**2*(e+(1.-e)/r))
 X=A.sum(0);Y=m.C.sum(0);d=np.sqrt(X*Y)
 a=np.divide(A,X,out=np.zeros_like(A),where=X>0)*d
 b=np.divide(m.C,Y,out=np.zeros_like(m.C),where=Y>0)*d
 n,ny=a.shape
 assert c.rsite.shape==c.rload.shape==c.height.shape==(len(c.weights),ny) and len(c.charge)==2*n+1
 assert np.all(c.weights>=0.)and abs(np.sum(c.weights)-1.)<1.e-12
 assert np.all((c.height>=0.)&(c.height<=1.))
 # rho is a diagonal of the weighted compatibility projection, hence no larger than one.
 assert m.rho.max()<=1.+1.e-10 and m.rho.min()>0.
 relay=np.r_[np.zeros(2*n),.15*lam]
 v=np.arange(G+1)*13./G
 mx=-np.inf;count=0;planes=0
 for i in range(ny):
  C=min(lvl,int(np.ceil(m.rho[i]*lvl+1.e-10)));q=int(round(1./(3.*m.w[i])))
  bound=tabulate(C,q,lam,G,B,lvl)
  vals,inv=np.unique(np.column_stack([c.rsite[:,i],c.rload[:,i],c.height[:,i]]),axis=0,return_inverse=True)
  w=np.bincount(inv.ravel(),weights=c.weights)*m.w[i]
  xx=c.scales[vals[:,0].astype(int)];yy=c.scales[vals[:,1].astype(int)];H=vals[:,2]
  gamma=np.sqrt(xx*yy)
  line=(1.-H[:,None])+np.outer(H*gamma,v)
  mx=max(mx,float((bound[None]-line).max()))
  assert mx<1.e-9,(i,mx)
  planes+=len(vals)
  def charge(signal,scale):
   nonlocal count
   u=np.outer(scale,signal)
   r0,j=np.where((u>1.)&(H[:,None]>0))
   count+=len(j)
   if len(j):
    factor=(.5*H[r0]*gamma[r0]**2)/u[r0,j]
    # Maximize the full one-dimensional table afresh for each node, without the search-time rounding.
    for lo in range(0,len(j),256):
     seg=slice(lo,lo+256);row=r0[seg];col=j[seg]
     val=(bound[None]-np.outer(factor[seg],v*v)).max(1)
     u[row,col]=np.maximum(1.,2.+2.*(val-1.)/H[row])
   return (.5*w*H)@u
  relay+=np.r_[charge(a[:,i],xx),charge(b[:,i],yy),w@(1.-H)]
 orig=assign_dp(c.charge,n,p,k);check=assign_dp(relay,n,p,k)
 err=np.max(relay-c.charge)
 assert err<2.e-9 and check<.799999 and orig+1.e-7<.7999999,(err,check,orig)
 return dict(g=int(c.g),k=k,p=p,r=r,eta=e,mix=len(c.weights),line_count=planes,n_sup=count,max_line_excess=mx,
     max_node_excess=err,stored_DP=orig,checked_DP=check,verified=int(orig+1.e-7<.80))
def main():
 data=[];d0={}
 source=rows(T/'B24_bound.csv')
 for rec in source:
  g=int(rec['g'])
  if g not in d0:d0[g]=base(g)
  path=K/rec['file'];assert rec['sha256']==digest(path)
  x=single(npz(path),d0[g])
  assert abs(x['stored_DP']+1.e-7-float(rec['upper']))<1.e-10
  assert x['p']==int(rec['excluded_through'])==int(rec['necessary'])-1 and x['k']==int(rec['k'])and x['r']==int(rec['r'])and x['eta']==float(rec['eta'])
  print(rec['file'],x['p'],x['stored_DP'],x['checked_DP'],x['max_node_excess'],flush=True)
  data.append(x)
 assert len(data)==12
 tab(K/'B24_必要站数独立复核.csv',data)
if __name__=='__main__':main()
