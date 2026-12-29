"""Score every allowed support set, with no case label. Independently checked CPU and CUDA paths."""
from multi import *
from score import tt,npy,torch,dev,cat
import cuda_solver
def params(z,w):
 a,b=z.pairs.T
 flip=w.flip;i=np.where(flip,b,a);j=np.where(flip,a,b)
 return np.ascontiguousarray([i,j,w.A[i],w.A[j],w.ij,w.xx,np.where(flip,w.jx,w.ix),np.where(flip,w.ix,w.jx),w.u,
    w.l[i],w.r[i],w.l[j],w.r[j],z.rho[i],z.rho[j]],dtype=np.float64)
class All:
 def __init__(self,z,w):
  self.z=z;self.w=w
  self.T=tt(w.T);self.X=tt(w.X)
  self.pa=tt(params(z,w))
  self.TT=tt(w.A);self.l=tt(w.l);self.r=tt(w.r)
  self.rho=tt(z.rho)
  self.cat=tt(z.catalog).long();self.card=tt(z.card).long()
 def fits(self,y,grid=GRID,depth=DEPTH):
  z=self.z;w=self.w
  b=tt(y)@self.T.T;bx=tt(y)@self.X.T
  cs=(b/self.TT.clamp(min=1.e-25)).clip(self.l,self.r)
  single=cs*(b-.5*cs*self.TT)-z.cost[1]
  ds=cs/(1+cs*self.rho)
  if b.is_cuda:
   p,d1,d2=cuda_solver.evaluate(b,bx,self.pa,grid,depth,FAC,float(z.cost[2]))
  else:
   bn=npy(b);i,j=z.pairs.T;bc=npy(bx)
   v,s,t=pairs_cpu(z,w,bn[:,i],bn[:,j],bc,np.arange(len(i)),grid,depth)
   p=tt(v-z.cost[2]);d1=tt(s);d2=tt(t)
  zero=b[:,:1]*0
  score=torch.cat((zero,single,p),dim=1)
  c1=torch.cat((zero,ds,d1),dim=1)
  c2=torch.cat((zero,torch.zeros_like(ds),d2),dim=1)
  return score,c1,c2
 def infer(self,y,cut=None,top=10):
  score,d1,d2=self.fits(y)
  z=self.z
  val,ix=torch.topk(score,top,dim=1)
  d=torch.stack((torch.gather(d1,1,ix),torch.gather(d2,1,ix)),dim=2)
  sb=score[:,1:z.m+1].argmax(1)+1
  ds=torch.gather(d1,1,sb[:,None]).flatten()
  best=ix[:,0]
  o=dict(top=npy(ix).astype(np.int32),vals=npy(val),d=npy(d),single=npy(sb).astype(np.int32),ds=npy(ds))
  assert np.isfinite(o['vals']).all() and np.isfinite(o['d']).all()
  if cut is not None:
   # Include all numerical ties at the calibrated boundary.
   select=val[:,:1]-score<=tt(cut)[self.card]+1e-8
   n=select.sum(1)
   best_rods=self.cat[best]
   shared=[]
   for j in range(2):
    r=best_rods[:,j]
    belongs=(r[:,None]==self.cat[:,0])|(r[:,None]==self.cat[:,1])
    shared.append((r!=z.m)&~(select&~belongs).any(1))
   assert bool((n>=1).all())
   o.update(size=npy(n).astype(np.int32),common=npy(torch.stack(shared,dim=1)),alarm=npy(~select[:,0]))
  return o
def run(z,Y,s,cut=None,size=None,w=None):
 w=kit(z,s) if w is None else w
 f=All(z,w);size=size or min(1500,max(12,(6200000 if dev!='cpu'else 110000)//len(z.pairs)))
 return cat([f.infer(Y[j:j+size],cut)for j in range(0,len(Y),size)])
def select_station(z,o,temperature=1.,batch=64):
 # Weighted variance over ten leading predicted means. Weights are design scores only.
 cand=z.unseen;loc=[]
 for k in range(0,len(o['top']),batch):
  ids=o['top'][k:k+batch];l=o['vals'][k:k+batch]
  w=np.exp((l-l[:,0,None])/temperature)
  w/=w.sum(1,keepdims=True)
  ix,p=pseudo(z,z.catalog[ids],o['d'][k:k+batch])
  v=z.W[:,cand][ix]
  # pairwise difference formulation avoids cancellation for dominant models.
  pred=np.einsum('ntiq,ntijp->ntjqp',p,v)
  mean=np.einsum('nt,ntjqp->njqp',w,pred)
  diff=pred-mean[:,None,...]
  gain=np.einsum('nt,ntjqp,ntjqp->nj',w,diff,diff,optimize=True)
  loc.append(cand[gain.argmax(1)])
 return np.concatenate(loc)
def tied_score(z,Y,s,truth):
 v,d=selected_fit(z,kit(z,s),Y,truth)
 return v,d
def grouped(z,Y,extra,loc,cut=None):
 # Score every support after re-acquisition, grouped by measurement location.
 grouped=[];out=[]
 for h in np.unique(loc):
  a=np.flatnonzero(loc==h)
  s=np.r_[z.s,h]
  y=np.concatenate([Y[a].reshape(len(a),z.q,-1),extra[a].reshape(len(a),z.q,3)],axis=2).reshape(len(a),-1)
  w=kit(z,s)
  o=run(z,y,s,cut,w=w)
  out.append(o);grouped.append(a)
 order=np.argsort(np.concatenate(grouped))
 return {k:v[order]for k,v in cat(out).items()}

