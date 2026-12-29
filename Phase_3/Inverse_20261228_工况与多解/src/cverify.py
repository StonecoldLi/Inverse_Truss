from multiscore import *
def test(g):
 t0=time.perf_counter()
 z=basis(frozen(g,'lean'));gen=rng(900,g)
 n=64;m=z.m
 assert np.array_equal(address(m,z.catalog),np.arange(len(z.catalog)))
 C=gen.choice(len(z.pairs),n,replace=False);ids=z.pairs[C];d=gen.uniform(.10,.25,(n,2))
 ix,b=pseudo(z,ids,d);F=forces(z,z.l,z.spec['down_kN'])
 U,N=direct(z,F)
 eU,eN=0,0
 for j in range(n):
  ud,nd=direct(z,F,ids[j],d[j]);delta=z.V[:,ids[j]]@b[j]
  pred=N+z.k[:,None]*(z.B@delta);pred[ids[j]]-=b[j]
  eU=max(eU,np.max(abs(ud-U-delta)));eN=max(eN,np.max(abs(nd-pred)))
 assert eU<1.e-12 and eN<1.e-5
 y=response(z,ids,d,z.s)
 y2=y+gen.standard_normal(y.shape)
 econd=0.;err=0.;ed=0.;loss=0.;counts=0;flag=0;emerge=0.
 for extra in [False,True]:
  s=z.s if not extra else np.r_[z.s,z.fixed_add]
  Z=response(z,ids,d,s)
  if extra:
   add=response(z,ids,d,(np.full(n,z.fixed_add),))
   assert np.max(abs(Z-np.concatenate([y.reshape(n,4,-1),add.reshape(n,4,3)],2).reshape(n,-1)))<1e-9
  Y=Z+gen.standard_normal(Z.shape)
  w=kit(z,s);f=All(z,w)
  # Direct inverse vs reduced three-template expansion
  c=d/(1-z.rho[ids]*d)
  op=(c[:,0,None]*w.T[ids[:,0]]+c[:,1,None]*w.T[ids[:,1]]+c.prod(1)[:,None]*w.X[C])/(1-w.u[C,None]*c.prod(1)[:,None])
  econd=max(econd,np.max(abs(Z-op)))
  qt=16 if g!=100 else n
  score,dx,dy=f.fits(Y[:qt])
  ii=np.arange(qt)
  F0=npy(score)[ii,C[:qt]+1+m]
  D0=np.stack([npy(x)[ii,C[:qt]+1+m]for x in [dx,dy]],1)
  vals,dd=selected_fit(z,w,Y[:qt],C[:qt]+1+m)
  err=max(err,np.max(abs(F0-vals)));ed=max(ed,np.max(abs(D0-dd)))
  # Independent exhaustive enumeration of the entire CPU table on the first case
  cp=AllCPU(z,w,Y[0:1])
  emerge=max(emerge,np.max(abs(npy(score)[0]-cp)))
  out=f.infer(Y[:qt],np.array([2.,4.,6.]))
  loc=select_station(z,out)
  assert not(set(loc)&set(z.s))
  base,_=selected_fit(z,w,Y,C+1+m)
  deep,_=selected_fit(z,w,Y,C+1+m,grid=145,dep=3)
  loss=max(loss,np.max(deep-base));counts+=n
  flag+=(deep-base>.01).sum()
  del f,w,score,dx,dy
 print(g,'U',eU,'N',eN,'response',econd,'GPU',err,emerge,ed,'refinement',loss,flag,'sec',round(time.perf_counter()-t0,2))
 assert econd<1e-7 and max(err,emerge,ed)<1e-6
 return dict(g=g,full_solve=n,eU_m=eU,eN_N=eN,mean_err=econd,score_abs=err,full_score=emerge,d_abs=ed,refined=counts,max_gap=loss,over_01=flag)
def AllCPU(z,w,Y):
 b=(Y@w.T.T)[0];a=w.A
 x=np.clip(b/np.maximum(a,1.e-25),w.l,w.r)
 single=x*(b-.5*a*x)-z.cost[1]
 i,j=z.pairs.T
 p,_,_=pairs_cpu(z,w,b[i],b[j],(Y@w.X.T)[0],np.arange(len(i)))
 return np.r_[0.,single,p-z.cost[2]]
if __name__=='__main__':
 print('device',dev)
 details=[test(g)for g in (100,35)]
 tab(K/('C1_二杆检验_'+dev+'.csv'),details)

