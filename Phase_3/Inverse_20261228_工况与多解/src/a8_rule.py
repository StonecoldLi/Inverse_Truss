"""A8 composite detection and top-three list. Operates only on matched measurements."""
from core import *
def rule(z,d,c,t,b):
 # z shape (cases,75), no truth input. Exact ties broken by lower ID.
 logv=(z-t)*d
 u=np.exp(np.minimum(logv,1.))
 alarm=u.sum(1)>1.
 ix=np.flatnonzero(alarm)
 n=len(z);ids=np.zeros((n,3),np.uint8);valid=np.zeros((n,3),bool)
 if len(ix)==0:return ids,valid
 val=z[ix]+b
 a=np.arange(len(ix))
 for j in range(3):
  pick=val.argmax(1);val[a,pick]=-np.inf
  ids[ix,j]=pick+1
  # If the other positively correlated alternatives are ignored, can the alarm survive?
  valid[ix,j]=np.einsum('ij,ij->i',u[ix],(c[pick]>1.e-8))>1.0000001
 return ids,valid
def optimized(z,d,c,t,b):
 # Vectorized version for repeated batches. Clipping above log 1 leaves all cut decisions unchanged.
 n=len(z)
 L=(z-t)*d
 np.minimum(L,1.,out=L);np.exp(L,out=L)
 active=L.sum(1)>1.
 ids=np.zeros((n,3),np.uint8)
 if not active.any():return ids
 val=z+b;u=np.arange(n)
 for k in range(3):
  p=val.argmax(1);val[u,p]=-np.inf
  live=np.einsum('ij,ij->i',L,c[p])>1.0000001
  ids[:,k]=(1+p)+128*live
 ids[~active]=0
 return ids
