"""Exhaust all 2- and 4-load node sets for the three grids, no coincidence.
Additional deterministic necessary conditions, no resampling or change to trial protocols.
"""
from tight import capq,stage,inputs,tab,T,K,R,J,ROOT,NS
from functools import lru_cache
import itertools,math,sys,time
import numpy as np
from scipy.special import ndtri,ndtr

LEVELS=48;BINS=160;GRID=1360
LAM={25:.145,35:.205,45:.132}
def strata(rho,w):
 # rho<=1 by the diagonal of the stiffness projector. Round upward, consistently also at boundaries.
 code=np.minimum(LEVELS,np.floor(np.asarray(rho)*LEVELS+1.e-8).astype(int)+1)
 assert (np.asarray(rho)<=code/LEVELS+1.e-12).all()
 roles=np.rint(1./(3.*w)).astype(int)
 assert abs(w-1./(3*roles)).max()<1.e-11
 return np.column_stack([code,roles])
def steps(c,m,lam):
 t=np.linspace(0.,13.,GRID+1)
 return np.r_[np.minimum(1.,capq(t[1:],c/LEVELS,m,lam,BINS)+1.e-9),1.]
def setup(g):
 m=stage(g);lam=LAM[g];assert m.limit.min()>9.95
 A,B=inputs(m,9.95,1.25,1,'XYZ',0.)
 p=strata(m.rho,m.w);unique,I=np.unique(p,axis=0,return_inverse=True)
 values=np.stack([steps(int(c),int(n),lam)for c,n in unique])
 area=(values/(3.*unique[:,1,None])).ravel()
 return NS(m=m,g=g,lam=lam,A=A,B=B,n=len(A),codes=p,base=I.ravel()*(GRID+1),values=values,unique=unique,weights=area)
def chunks(n,k,block=1024):
 # Lexicographic order. Sum two disjoint pairs for k=4.
 i,j=np.triu_indices(n,1)
 if k==2:
  for z in range(0,len(i),block):yield None,None,i[z:z+block],j[z:z+block]
 else:
  for u,v in zip(i,j):
   for start in range(np.searchsorted(i,v+1),len(i),block):
    yield u,v,i[start:start+block],j[start:start+block]
def coeff(k,eta):return 1./(eta+(1-eta)*k/64.)
def bundle(a,k,block=1024):
 i,j=np.triu_indices(a.n,1);A=a.A;B=a.B
 left=A.sum(0)*(1.+2.e-12)
 for u,v,x,y in chunks(a.n,k,block):
  if u is None:
   ll=np.column_stack((x,y));lo=left;zz=0.
  else:
   ll=np.column_stack((np.full_like(x,u),np.full_like(x,v),x,y))
   lo=left-A[u]-A[v];zz=B[u]+B[v]
  E=lo-A[x]-A[y];E*=B[x]+B[y]+zz
  assert E.min()>=0.
  yield ll,E
def scan(a,k,keep=False):
 n0=0;rec={};survivors={}
 for e in [0.,.1]:
  rec[e]=dict(g=a.g,k=k,eta=e,r=64//k,n=a.n,p=a.n-k,sets=math.comb(a.n,k),lam=a.lam,levels=LEVELS,bins=BINS,grid=GRID,upper=-1.,loads='',remaining=0,at_75=0,at_85=0)
  survivors[e]=[]
 t=time.perf_counter()
 for ll,E in bundle(a,k):
  n0+=len(E);u=np.sqrt(E)
  for e,r in rec.items():
   I=u*(math.sqrt(coeff(k,e))*GRID/13.*(1.+1.e-10))
   np.minimum(I,GRID,out=I)
   J=I.astype(np.int32);J+=a.base
   score=a.weights[J].sum(1)+.15*a.lam+1.e-7
   good=score>=.8;r['remaining']+=int(good.sum());r['at_75']+=int((score>=.75).sum());r['at_85']+=int((score>=.85).sum())
   if keep and good.any():survivors[e].append(ll[good].copy())
   b=score.argmax()
   if score[b]>r['upper']:
    r['upper']=float(score[b]);r['loads']=' '.join(str(int(l))for l in a.m.nodes[ll[b]]+1)
 assert n0==math.comb(a.n,k)
 for e,r in rec.items():
  r['all_excluded']=int(r['upper']<.8);assert (r['remaining']==0)==bool(r['all_excluded'])
  print(a.g,k,e,n0,r['remaining'],round(r['upper'],9),r['loads'],round(time.perf_counter()-t,2),flush=True)
 return list(rec.values()),survivors
def main():
 start=time.perf_counter();res=[]
 for g in [25,35,45]:
  a=setup(g)
  for k in [2,4]:
   if '--pair-only'in sys.argv and k!=2:continue
   b,_=scan(a,k)
   res.extend(b)
   tab(R/'grid_scan_progress.csv',res)
 if len(res)==12:tab(T/'B29_full.csv',res)
 print('complete',len(res),round(time.perf_counter()-start,2))
if __name__=='__main__':main()
