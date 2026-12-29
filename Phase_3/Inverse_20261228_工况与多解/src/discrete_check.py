"""Independent enumeration check. Separate dense assembly and two-sided bisection on the false inclusion quantile.
Traverse load subsets in reverse order by their two/three leading indices. Never read formal action arrays."""
import math,itertools,time,sys
from grid_verify_bound import base,tabulate
from core import NS,rows,K,T,R,tab,ROOT,pick,npz,digest,np
def init(g,info):
 z=base(g);lvl=int(info['levels']);bins=int(info['bins']);grid=int(info['grid'])
 lam=float(info['lam'])
 A=z.R*(.175e6/1.25)**2/2
 tags=np.minimum(lvl,1+np.floor(z.rho*lvl+1.e-8)).astype(int)
 assert (tags/lvl+1.e-11>=z.rho).all()
 nw=np.rint(1/(3*z.w)).astype(int)
 classes,idx=np.unique(np.stack((tags,nw),axis=1),axis=0,return_inverse=True)
 vals=np.stack([tabulate(int(c),int(n),lam,grid,bins,lvl)for c,n in classes])
 W=vals[idx.ravel()]*z.w[:,None]
 n=len(A)
 names=z.m.free[z.m.free%3==2]//3 + 1
 assert n==int(info['n']) and abs(vals[:,-1]-1.).max()<=1.e-11
 return NS(**locals())
def grouping(n,k,number=720):
 # Batched gather into accumulators. Each subset is traversed once by itertools.
 u=itertools.combinations(range(n-1,-1,-1),k)
 while True:
  block=list(itertools.islice(u,number))
  if not block:break
  yield np.array(block,dtype=int)
def recheck(a,k,res,keep=False):
 q=np.full((2,),0.);passed=np.zeros(2,int);ncase=0
 t=time.time();top=a.A.sum(0)*(1.+5.e-13);ys=a.z.C
 col=(1+a.grid)*np.arange(len(top),dtype=np.int32);levels=a.W.ravel()
 table=[pick(res,g=a.g,k=k,eta=e)for e in (0.,.1)]
 used={0.:[],.1:[]};unretained=np.zeros(2,float)
 for j in grouping(a.n,k):
  ncase+=len(j);U=ys[j[:,0]].copy();V=top-a.A[j[:,0]]
  for i in range(1,k):U+=ys[j[:,i]];V-=a.A[j[:,i]]
  U*=V;np.maximum(0.,U,out=U);np.sqrt(U,out=U);U*=a.grid/13.*(1.+2.e-11)
  for l,e in enumerate((0.,.1)):
   at=U*math.sqrt(64/(k+(64-k)*e));np.clip(at,0,a.grid,out=at)
   xr=at.astype(np.int32)+col
   val=levels[xr].sum(1)+.15*a.lam+1.e-7
   q[l]=max(q[l],val.max())
   good=val>=.8
   passed[l]+=int(good.sum())
   if (~good).any():unretained[l]=max(unretained[l],float(val[~good].max()))
   if keep and good.any()and int(table[l]['remaining'])<45000:used[e].append(j[good,::-1].copy())
 assert math.comb(a.n,k)==ncase
 results=[]
 for l,e in enumerate((0.,.1)):
  v=table[l];k0=int(v['sets'])
  assert ncase==k0 and int(v['p'])==a.n-k
  diff=q[l]-float(v['upper'])
  print(a.g,k,e,ncase,q[l],passed[l],diff,round(time.time()-t,1),flush=True)
  assert diff<1.e-6 and bool(int(v['all_excluded']))==(q[l]<.8)
  results.append(dict(g=a.g,k=k,eta=e,count=ncase,main_upper=float(v['upper']),check_upper=q[l],check_minus_main=diff,check_remaining=int(passed[l]),max_fully_excluded=unretained[l],verified=1))
 return results,used
def main():
 summary=[];res=rows(T/'B29_full.csv');assert len(res)==12
 for g in [25,35,45]:
  a=init(g,pick(res,g=g,k=2,eta=0.))
  for k in [2,4]:
   vv,used=recheck(a,k,res,True)
   for i,e in enumerate([0.,.1]):
    if used[e]:
     ids=np.concatenate(used[e]).astype(np.int16);ids=ids[np.lexsort(ids[:,::-1].T)]
     assert len(ids)==vv[i]['check_remaining']
     np.save(R/('G%d_k%d_e%d_possible.npy'%(g,k,round(100*e))),ids)
   summary.extend(vv)
   tab(R/'grid_dense_progress.csv',summary)
 tab(K/'B29_遍历独立核对.csv',summary)
if __name__=='__main__':main()
