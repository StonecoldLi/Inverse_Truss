"""Necessary power for every possible rod. G100, one or more loads, four paired readings."""
from core import *
from itertools import combinations
import scipy.special as sp
def powers(m):
 A=(m.V[m.xyz]**2).sum(1)*(.1/(1-.1*m.rho)/1.25e-6)**2*2;B=(10*m.N1)**2
 assert m.limit.min()>10 and len(A)==17
 return A,B
def subsets(n,k):
 v=np.asarray(list(combinations(range(n),k)),dtype=int)
 return v,np.bincount((v+n*np.arange(len(v))[:,None]).ravel(),minlength=len(v)*n).reshape(len(v),n)
def requirements(A,B):
 D=np.sqrt(A*B)
 req=ndtr(ndtri(.8)-D)
 return D.min(1),req.sum(1)
def screen():
 m=stage(100);A,B=powers(m);n=len(A)
 zmin=ndtri(.8)+ndtri(.95)
 out=[];F={};G={}
 for key,x,y,st in [('loads',B,A,F),('p',A,B,G)]:
  for k in range(1,n+1):
   v,V=subsets(n,k);W=V@x
   a=W*y.sum(0);D=np.sqrt(a);q,r=requirements(W,y.sum(0));ix=q.argmax()
   assert (q==D.min(1)).all()
   ok=(q>=zmin-1e-9)&(r<=.15+1e-9)
   st[k]=v[ok],W[ok]
   out.append(dict(which=key,count=k,fixed_all=17,n=len(v),survive=int(ok.sum()),best_min=q[ix],lowest_need=r.min(),
     best_worst_power=ndtr(q[ix]-ndtri(.95)),least_weak=(D<zmin-1.e-9).sum(1).min(),arg1=(m.nodes[v[ix]]+1).tolist()))
   if ok.any():print(key,k,int(ok.sum()),q[ix],r.min(),flush=True)
 tab(T/'A7_margins.csv',out)
 return m,F,G
def layers():
 m,F,G=screen();out=[]
 p0=min(k for k,(i,_)in G.items()if len(i));k0=min(k for k,(i,_)in F.items()if len(i))
 result={}
 for tag,X,Y,j in [('loads',F,G,k0),('p',G,F,p0)]:
  I,A=X[j]
  print('minimizing',tag,j,len(I))
  cand=[]
  for k,(v,B) in Y.items():
   if not len(v):continue
   nz=0;dz=0;rz=1000
   for l,a in zip(I,A):
    q,r=requirements(a,B)
    ok=(q>=ndtri(.8)+ndtri(.95)-1.e-9)&(r<=.15+1.e-9)
    dz=max(dz,q.max());rz=min(rz,r.min());nz+=ok.sum()
    for i in np.where(ok)[0]:
     s,t=(v[i],l)if tag=='loads'else(l,v[i])
     cand.append(dict(k=len(t),p=len(s),sites=s.tolist(),loads=t.tolist(),minimum=q[i],required=r[i],overlap=len(set(s)&set(t))))
   out.append(dict(priority=tag,first=j,second=k,compared=len(I)*len(v),survive=nz,best_min=dz,min_required=rz))
   print(tag,j,k,nz,dz,rz,flush=True)
   if nz:break
  cand=sorted(cand,key=lambda x:x['required'])
  result[tag]=cand
  print('first',cand[:1])
 tab(T/'A7_pairs.csv',out)
 path=R/'A7';path.mkdir(exist_ok=True);dum(path/'pairsearch.json',result)
if __name__=='__main__':layers()

