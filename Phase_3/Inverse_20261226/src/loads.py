"""Held-back synthetic service load shapes. Evaluate only after locking actions."""
from base import *
def service(M):
 x=M.x;top=np.unique(M.c[M.role=='upper_chord'])
 length,width=np.ptp(x[:,:2],0); a=length*width/len(top)
 loc=(x[top,:2]-x[:,:2].min(0))/np.array([length,width]);p=loc[:,0]
 F=np.zeros((len(x),3,3))
 F[top[p>=.5],2,0]=-500*a
 F[top,:,1]=a*(.5+p[:,None])*np.array([300/math.sqrt(2),300/math.sqrt(2),400])
 # The second coordinate helps disambiguate the nearest upper node on wide roofs.
 near=top[np.lexsort((top,((loc-[.31,.69])**2).sum(1)))[0]]
 F[near,2,2]=-1000
 return F.reshape(-1,3)[M.free],int(near)+1
def validation(M):
 F,near=service(M);L,B=area(M.x,M.c);B=B[:,M.free];K=(B.T@diags(M.k)@B).tocsc()
 U=splu(K).solve(F);N=M.k[:,None]*(B@U)
 assert abs(N-M.k[:,None]*(M.V.T@F)).max()<1e-4
 relative=lambda A: np.linalg.norm(F-A@np.linalg.lstsq(A,F,rcond=None)[0],axis=0)/np.linalg.norm(F,axis=0)
 residual=relative(M.F[:,:2]);assert residual.min()>1e-4
 sel=[]
 for j in range(3):
  o=N[:,j].argsort();cnt=np.count_nonzero(N[:,j]<-1.e-7);sel.append(o[:max(1,math.ceil(.10*cnt))])
  assert max(N[sel[-1],j])<0
 return NS(F=F,U=U,N=N,S=sel,B=B,near=near,residual=residual,menu_residual=relative(M.F))
def validation_table(gs):
 rows=[]
 for g in gs:
  M=model(g);s=validation(M)
  for l in range(3):
   idx=s.S[l]
   rows.append(dict(g=g,load=l+1,norm_N=np.linalg.norm(s.F[:,l]),outside_fit=s.residual[l],outside_menu=s.menu_residual[l],point1=s.near if l==2 else '',ncritical=len(idx),critical1=' '.join(map(str,idx+1)),max_compression_N=-s.N[:,l].min(),sha=tag(s.F[:,l])))
 tab(OUT/'tables/held_loads.csv',rows)
if __name__=='__main__':validation_table([*range(25,55),*range(100,110)])
