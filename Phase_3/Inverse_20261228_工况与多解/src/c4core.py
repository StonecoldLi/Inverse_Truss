"""Closed-form local sensitivities and calibrated action envelopes. No labels in this module."""
from c3core import *
def scales(z,index,d,ret=False):
 index=np.asarray(index);w=np.where(d>0,d,.175)
 x=six(w,z.H6[index]);mask=z.catalog[index]<z.m
 rows=[]
 for j,k in enumerate([[0,3,4],[3,1,5],[4,5,2]]):
  r=x[:,k]
  dx=np.column_stack([r*r,r[:,0]*r[:,1],r[:,0]*r[:,2],r[:,1]*r[:,2]])/w[:,j,None]**2
  rows.append(dx*mask[:,j,None])
 jac=np.stack(rows,axis=1)
 if ret:return jac
 g=jac@z.norm[index]@jac.transpose(0,2,1)
 v=np.max(g,axis=(1,2));g+=np.eye(3)[None]*((~mask)*v[:,None])[:,:,None]
 eig=np.linalg.eigvalsh(g)
 keep=(eig[:,0]>np.maximum(eig[:,2]*1.e-12,1.e-16))&mask.any(1)
 a=np.full_like(w,np.inf)
 a[keep]=np.sqrt(np.diagonal(np.linalg.inv(g[keep]),axis1=1,axis2=2))
 a[~mask]=np.inf
 assert (a>0).all()
 return a
def action4(z,win,d,common,okrows,okix,okmag,width):
 """Envelope over all retained supports, returned in the best support's order."""
 n=len(win);lo=np.full((n,3),.25);hi=np.full((n,3),.1)
 I=z.catalog[win];idx=np.asarray(okix);r=np.asarray(okrows)
 rad=scales(z,idx,okmag)*np.asarray(width)[z.card[idx],None]
 cand=z.catalog[idx]
 lower=np.maximum(.1,okmag-rad);upper=np.minimum(.25,okmag+rad)
 for j in range(3):
  active=common[r,j];a=r[active]
  matches=cand[active]==I[a,j,None]
  assert (matches.sum(1)==1).all()
  k=matches.argmax(1)
  np.minimum.at(lo[:,j],a,lower[active,k]);np.maximum.at(hi[:,j],a,upper[active,k])
 assert ((lo[common]<=d[common]+1.e-8)&(hi[common]>=d[common]-1.e-8)).all()
 ok=common&((hi-lo)<=.10)
 trusted=np.where(ok,np.clip(d,np.maximum(.1,hi-.05),np.minimum(.25,lo+.05)),0.)
 assert (np.abs(trusted[ok]-lo[ok])<=.0500000001).all()
 assert (np.abs(trusted[ok]-hi[ok])<=.0500000001).all()
 return dict(mask=ok,trusted=trusted,lo=np.where(common,lo,0.),hi=np.where(common,hi,0.))
def labels4(z,b):
 mark=abs(b/z.b.tau)>ndtri(1-.01/(2*z.b.k))
 return np.column_stack((mark[:,:8].any(1),mark[:,8:10].any(1)|mark[:,-1],mark[:,10:14].any(1)))
def derivatives(z):
 r=rng(2049,len(z.s))
 index=r.integers(len(z.catalog),size=128);index[:24]=np.arange(1,25);index[24:64]=r.integers(76,2851,size=40)
 I=z.catalog[index];d=r.uniform(.105,.245,I.shape)*(I<z.m);jac=scales(z,index,d,True)
 templates=z.F[z.features[index]];err=[]
 for j in range(3):
  dx=np.eye(3)[j][None,:]*2.e-6*(I<z.m)
  def fx(v):return forward(z,I,v,np.zeros((len(v),15)))@z.P[:z.b.n,:]
  df=(fx(d+dx)-fx(d-dx))/(4.e-6)
  val=np.einsum('bi,bij->bj',jac[:,j],templates)
  err.append(float(np.max(abs(df-val))))
 assert max(err)<2.e-5
 return dict(n=128,d1=err[0],d2=err[1],d3=err[2])

