"""B22. Compare fixed prior weights on the most difficult interval of simulated stiffness reductions.
Only for design selection. Every evaluation uses separate data after protocol lock."""
from strata_focus import *
from nested import dynevidence
def logweights(f,y,b):
 X=tt(np.hstack((y,b/f.tau)));a=X@f.pinv.T
 R=X[:,:f.n]-a@f.A.T;N=(a@f.mat.T).view(len(y),f.m,f.q)+f.t0
 M=(R.reshape(-1,f.h)@f.E.T).reshape(len(y),f.q,f.m).transpose(1,2)
 B=(M*N).sum(2);G=(N*(N.transpose(0,1)@f.gram).transpose(0,1)).sum(2)
 return dynevidence(G,B,f.l,f.u,f.lw)[0]
def collect(z,f,sc,p):
 records=[]
 for phase in [0,2]:
  a=simulate(z,p,sc,phase)
  if phase==2:a.d=.10+(a.d-.10)/3.
  logits=[logweights(f,y,b)for y,b in obs(z,a,p['pop'],phase,4096)]
  records.append((a,torch.vstack(logits)))
 return records
def scan(z,data,priors,qt):
 (none,X),(a,Y)=data
 rel=np.array([ROLE.index(t)for t in z.M.role]);ix=tt(a.i)
 R=rel[a.i]
 def top3(a,w):
  e,prev=torch.topk(a+w,3,dim=1)
  return torch.logsumexp(e,1),prev
 for prior in priors:
  prior=np.array(prior);lw=tt(np.log(3*prior[rel]))
  zero=top3(X,lw)[0];s,idx=top3(Y,lw)
  a0=npy(zero);score=npy(s);success=npy((idx==ix[:,None]).any(1))
  for quant in qt:
   thr=float(np.quantile(a0,quant,method='higher'))
   good=success&(score>thr);rt=[np.mean(good[R==m]) for m in range(3)]
   yield dict(prior=' '.join(str(round(x,6))for x in prior),qt=quant,thr=thr,low=min(rt),u=rt[0],l=rt[1],w=rt[2])
def tryit():
 t=time.perf_counter();out=[]
 q=[u for u in rows(K/'B22_载序预选.csv')if int(u['p'])==4];p=dict(pop=2495,n0=80000,n2=180000)
 weights=[(a,b,1-a-b) for a in (.049,.059,.069,.079,.089) for b in (.185,.21,.235,.26,.285)]
 for j in [0,1,2,4,3,5,6,7,8,9,10,11]:
  d=aslay(q[j]);z=station(d);base=Reduced(z);base.u=tt(.15/(1-.15*z.m.rho))
  a=collect(z,base,'clean',p)
  v=list(scan(z,a,weights,[.9515]))
  top=max(v,key=lambda r:r['low'])
  print(j,q[j]['sites'],top,round(time.perf_counter()-t,1),flush=True)
  out.extend([dict(index=j,sites=q[j]['sites'],loads=q[j]['loads'],pop=p['pop'],n0=p['n0'],n2=p['n2'],**r) for r in v])
  tab(K/'B22_权重预试.csv',out)
if __name__=='__main__':tryit()
