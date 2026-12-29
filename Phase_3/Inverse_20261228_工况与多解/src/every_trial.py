"""A7a: projected-observation inference and separate scoring of frozen rod-wise schemes."""
from guarantee_check import full,stage,J,R,ROOT,K,L,T,digest,tab,dum,integrity,checkdir,npz,store,cp,rng,indices,NS
import numpy as np
import time,sys
def short(Z,t,b):
 # Z is the vector of measured matched projections, in columns. No truth parameter.
 passed=Z>t
 q=np.where(passed,Z+b,-np.inf)
 ix=np.argsort(-q,kind='stable',axis=-1)[...,:3]
 return np.where(np.take_along_axis(passed,ix,axis=-1),ix+1,0).astype('uint8')
def fast(e,maxe,offset,t,b):
 # e is a batch shared across arbitrary (unlabelled) projected response means.
 # Skip columns that cannot reach the threshold anywhere in this batch.
 mask=(maxe+offset)>t
 idx=np.flatnonzero(mask)
 z=e[idx]+offset[idx,None]
 n=e.shape[1];ans=np.zeros((3,n),dtype='uint8')
 if len(idx)==0:return ans
 r=z>t[idx,None];a=r.sum(axis=0)
 i=(a==1)
 if i.any():ans[0,i]=idx[r.argmax(axis=0)[i]]+1
 k=(a>=2)
 if k.any():
  v=np.where(r[:,k],z[:,k]+b[idx,None],-np.inf)
  order=np.argsort(-v,axis=0,kind='stable')[:3]
  ans[:len(order),k]=np.where(np.isfinite(np.take_along_axis(v,order,axis=0)),idx[order]+1,0)
 return ans
def perm(k,j):return rng(97,k,j,1).permutation(75)
def issue(p,v,path):
 key=v['key'];k=v['k'];t0=time.perf_counter()
 m=stage(v['g']);s,l=indices(m,v);d,_,u=full(s,l)
 # Rows of means are computed from dense reassembly. Test the rule fitted to the nominal formula.
 from guarantee import pattern
 D,C,U=pattern(m,s,l)
 t=np.asarray(v['threshold']);b=np.asarray(v['bias']);n=len(t)
 assert np.allclose(d,D)and n==75
 means=(d[:,None]*u)@U.T
 folder=path/key;folder.mkdir(exist_ok=True,parents=True)
 for part in ('nh','nd'):
  for j in range(0,p[part],20000):
   a=folder/(part+'_'+str(j)+'.npz')
   if a.exists():continue
   M=min(20000,p[part]-j)
   e=np.ascontiguousarray((rng(p['pop'],k,j,2 if part=='nh'else 3).standard_normal((M,U.shape[1]))@U.T).T)
   h=e.max(1)
   if part=='nh':X=np.zeros((1,n))
   else:X=means[perm(k,j)]
   out=np.stack([fast(e,h,x,t,b)for x in X])
   sample=short(e[:,:16].T[None]+X[:,None,:],t,b).transpose(0,2,1)
   assert np.array_equal(sample,out[:,:,:16])
   assert np.all((out[:,0]!=0)|(out[:,1:].sum(1)==0))
   store(a,top=out)
   if j%200000==0:print(key,part,j,'of',p[part],round(time.perf_counter()-t0,2),flush=True)
def grade(p,base,seal,tag):
 path=L/'A7.json'
 assert seal['config']==digest(path)
 checkdir(base,seal['actions'])
 tbl=[];m=stage(100)
 for v in p['designs']:
  key=v['key'];folder=base/key;k=v['k']
  for part in ('nh','nd'):
   n=1 if part=='nh'else 75
   hit=np.zeros(n,dtype=int);first=hit.copy();alarm=hit.copy();total=0
   for j in range(0,p[part],20000):
    arr=npz(folder/(part+'_'+str(j)+'.npz')).top
    assert arr.shape[:2]==(n,3)
    total+=arr.shape[-1]
    if n==1:alarm[0]+=(arr[0,0]>0).sum()
    else:
     order=perm(k,j)
     target=order[:,None,None]+1
     hit[order]+=(arr==target).any(1).sum(1)
     first[order]+=(arr[:,0]==target[:,0]).sum(1)
     alarm[order]+=(arr[:,0]>0).sum(1)
   assert total==p[part]
   for j in range(n):
    val=alarm[j]if n==1 else hit[j]
    lo,hi=cp(int(val),total,.05/(2*p['M']))
    tbl.append(dict(key=key,k=k,p=v['p'],member1=0 if n==1 else j+1,role='healthy'if n==1 else m.role[j],
       n=total,alarms=alarm[j],target=val,rate=val/total,first=first[j],lo=lo,hi=hi,met=int(hi<=.05 if n==1 else lo>=.8)))
  u=[i for i in tbl if i['key']==key]
  print(key,'fa',u[0]['rate'],u[0]['hi'],'min',min(x['rate']for x in u[1:]),min(x['lo']for x in u[1:]),'pass',sum(x['met']for x in u))
 assert len(tbl)==p['M']
 tab(T/(tag+'.csv'),tbl)
def main(test=False):
 path=L/'A7.json';p=J(path)
 if test:p.update(nh=1087,nd=1298,pop=98)
 tag='A7test' if test else 'A7'
 folder=R/'observed'/tag;file=K/(tag+'_动作摘要.json')
 if not file.exists():
  for v in p['designs']:issue(p,v,folder)
  dum(file,dict(config=digest(path),actions=integrity(folder)))
 grade(p,folder,J(file),tag)
if __name__=='__main__':main('test' in sys.argv[1:])

