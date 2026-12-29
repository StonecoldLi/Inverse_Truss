"""Post-submission only. Holdout force patterns are never passed to a solver."""
from evaluate import *
from loads import validation
pol=['none','broad','strict','soft'];fields=['z_um','force_N','under_N','peak_under_N']
def scoregraph(M,s,z,grey,soft):
 # Keep evaluations vectorized and finite for zero updates. A parallel unchanged
 # vector with c=0 handles both healthy and deferred cases.
 D=z.D;truth=z.y.t.clip(0);d=z.y.d;o=z.o
 w=(o.write-1).clip(0);a=o.dwrite
 c=d/(1-d*M.rho[truth]);h=a/(1-a*M.rho[w])
 V=M.V[M.z,:].T; n=len(c); R=np.empty((n,4,3,4))
 j=np.flatnonzero(grey); vf=M.V.T@M.V
 def fy(ix,m):return m[ix]**2
 def err(x,y,A):
  return np.maximum(0,x*x*np.diag(A)[truth]**2+y*y*np.diag(A)[w]**2-2*x*y*A[truth,w]**2)
 x=c*M.k[truth];y=h*M.k[w]
 F0=x*np.diag(vf)[truth]; F1=np.sqrt(err(x,y,vf))
 F1[w==truth]=abs(x-y)[w==truth]*np.diag(vf)[truth[w==truth]]
 EF=np.column_stack((F0,F1,np.where(o.strict,F1,F0),np.where(o.strict,F1,F0)))
 if len(j):
  b=soft*M.k;A=vf**2
  val=np.sum((b@A)*b,axis=1)+F0[j]**2-2*x[j]*np.sum(b*A[truth[j]],axis=1)
  EF[j,3]=np.sqrt(np.maximum(0,val))
 del vf
 for k in range(3):
  idx=s.S[k];F=s.N[:,k];U=F[:,None]*V*1.e6
  force=(M.k[idx,None]*(s.B[idx]@M.V))
  force[np.arange(len(idx)),idx]-=1.
  force=force.T*F[:,None]
  for i in range(0,n,512):
   a1=slice(i,min(i+512,n));td=truth[a1];fw=w[a1]
   for l,op in enumerate((U,force)):
    v=c[a1,None]*op[td];zq=h[a1,None]*op[fw]
    for a2,diff in enumerate((-v,zq-v)):
     R[a1,a2,k,l]=np.sqrt(np.mean(diff**2,axis=1))
     if l==1:
      under=np.maximum(0,np.maximum(0,-F[idx]-v)-np.maximum(0,-F[idx]-v-diff))
      R[a1,a2,k,2]=np.mean(under,axis=1);R[a1,a2,k,3]=np.max(under,axis=1)
  R[:,2,k,:]=np.where(o.strict[:,None],R[:,1,k,:],R[:,0,k,:]);R[:,3,k,:]=R[:,2,k,:]
  if len(j):
   for l,op in enumerate((U,force)):
    v=c[j,None]*op[truth[j]];diff=soft@op-v
    R[j,3,k,l]=np.sqrt(np.mean(diff**2,axis=1))
    if l==1:
     under=np.maximum(0,np.maximum(0,-F[idx]-v)-np.maximum(0,-F[idx]-v-diff))
     R[j,3,k,2]=np.mean(under,axis=1);R[j,3,k,3]=np.max(under,axis=1)
 assert np.isfinite(R).all() and np.isfinite(EF).all()
 return R,EF
def evalpol(name):
 r=OUT/'runs'/name;pl=check(r);rows=[];records=[];rev=[];counts=[];per=[];t0=time.time()
 for g in pl['graphs']:
  M=model(g);s=validation(M);z=one(r,g,'B');w=z.wrong&z.D
  with np.load(r/f'issued/B_{g}.npz') as f:grey=f['grey'];soft=f['soft']
  R,EF=scoregraph(M,s,z,grey,soft)
  np.savez_compressed(r/f'validation{g}.npz',token=z.y.token,R=R,EF=EF)
  dif=R[:,1,:,0]-R[:,0,:,0];good=dif<-1.e-5;bad=dif>1.e-5
  fbad=EF[:,1]>EF[:,0];flip=w&good.any(1)&bad.any(1);conflict=w&good.any(1)&fbad
  counts.append(dict(g=g,damage=z.D.sum(),health=z.H.sum(),broad_ok=z.right.sum(),strict_ok=(z.right&z.o.strict).sum(),broad_wrong=w.sum(),strict_wrong=(w&z.o.strict).sum(),broad_H=(z.H&z.o.alarm).sum(),strict_H=(z.H&z.o.strict).sum(),wrong_any_gain=(w&good.any(1)).sum(),wrong_any_conflict=conflict.sum(),wrong_flip=flip.sum(),wrong_flip_strict=(flip&z.o.strict).sum(),correct_lost=(z.right&~z.o.strict).sum(),missed_all=(w&~good.any(1)).sum()))
  for i in np.where(w)[0]:
   rev.append(dict(g=g,row=i,member1=z.y.t[i]+1,d=z.y.d[i],picked1=z.o.write[i],estimate=z.o.dwrite[i],strict=int(z.o.strict[i]),flip=int(flip[i]),conflict=int(conflict[i]),flex0=EF[i,0],flex1=EF[i,1],**{f'{v}_{l+1}_{m}':R[i,m,l,vv] for vv,v in enumerate(fields) for l in range(3) for m in (0,1)}))
  ar=[]
  for kind,ix in [('health',z.H),('damage',z.D)]:
   u=R[ix].mean(0);ar.append(u)
   for i,m in enumerate(pol):
    for k in range(3):
     rr=R[ix,i,k,0];v=rr-R[ix,0,k,0]
     rows.append(dict(g=g,kind=kind,action=m,load=k+1,n=len(v),**dict(zip(fields,u[i,k])),z_p95=np.quantile(rr,.95),worse=(v>0).mean(),worse_tol=(v>1e-5).mean(),F_error=EF[ix,i].mean(),F_rel=(EF[ix,i]/EF[ix,0]).mean() if kind=='damage' else np.nan))
  records.append(ar)
  print(name,g,round(time.time()-t0,1),flush=True)
  del M,s,z,soft,R,EF
 tab(r/'performance.csv',rows);tab(r/'wrong.csv',rev);tab(r/'counts.csv',counts)
 tab(r/'totals.csv',[{k:sum(a[k] for a in counts) for k in counts[0] if k!='g'}])
 ar=np.array(records);res=[];comparison=[]
 for rate in [0,1,.001,.01,.05,.1,.5]:
  mix=ar[:,0]*(1-rate)+ar[:,1]*rate
  for k in [-1,0,1,2]:
   ar2=mix.mean(2) if k==-1 else mix[:,:,k]
   for i,m in enumerate(pol):
    res.append(dict(rate=rate,load=k+1,method=m,**dict(zip(fields,ar2[:,i].mean(0)))))
   for i,b in [(1,0),(2,0),(2,1),(3,2),(3,1)]:
    for v,metric in enumerate(fields):
     q,l,u=boot(ar2[:,i,v]-ar2[:,b,v],pl['key'])
     comparison.append(dict(rate=rate,load=k+1,method=pol[i],base=pol[b],metric=metric,delta=q,lo=l,hi=u))
 tab(r/'risk.csv',res);tab(r/'risk_ci.csv',comparison)
 for l,metric in enumerate(fields):
  a=ar.mean((0,3))[:,:,l]
  for i,b in [(1,0),(2,0),(2,1),(3,2)]:
   h,d=a[:,i]-a[:,b]
   per.append(dict(metric=metric,method=pol[i],base=pol[b],H=h,D=d,intersection=h/(h-d) if h*d<0 else None))
 tab(r/'crossing.csv',per)
 dump(r/'validation_seal.json',dict(source=sha(r/'sealed.json'),loads=sha(DIR/'src/loads.py'),decision=sha(__file__),validation=frozen(r,'validation*.npz')))
if __name__=='__main__':evalpol(sys.argv[1])
