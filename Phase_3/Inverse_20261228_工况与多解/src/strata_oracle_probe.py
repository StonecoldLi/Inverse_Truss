"""B22 development diagnostic. Uses ideal known conditions or projected nominal templates, never a bound."""
from strata_focus import *
from score import Solver
from scipy.special import logsumexp
def oracle(d,project,n0=60000,n=135000,seed=2494):
 z=station(d);gen=rng(seed,z.n);N=len(z.m.w)
 if project:
  A=np.vstack([z.A*z.tau,np.eye(15)])
  Q=np.linalg.qr(A)[0]
  t=np.pad(z.T0,((0,0),(0,15)));t=t-(t@Q)@Q.T
 else:t=z.T0
 i=gen.choice(N,size=n,p=z.m.w);role=np.array([ROLE.index(a)for a in z.M.role])
 amps=gen.uniform(.10,.15,n);c=amps/(1-z.m.rho[i]*amps)
 s=Solver(t,z.m.rho,np.full(N,1.),.1,.15)
 def compute(n,damage):
  ar=[]
  for start in range(0,n,8192):
   m=min(n-start,8192);x=gen.normal(size=(m,t.shape[1]))
   if damage:x+=t[i[start:start+m]]*c[start:start+m,None]
   ar.append(s.logs(tt(x)@s.T.T)[0])
  return torch.vstack(ar)
 h=compute(n0,False);v=compute(n,True);chosen=tt(i)
 records=[]
 for u,l in ((.11,.245),(.04,.18),(.05,.12),(.06,.245),(.07,.28),(.08,.22),(.15,.24),(.005,.15),(.01,.07),(.045,.24),(.05,.15),(.06,.19)):
  w=(u,l,1-u-l);lw=tt(np.log(weights(z,w)))
  def apply(vals):
   val,ii=torch.topk(vals+lw,3,sorted=True)
   return torch.logsumexp(val,dim=1),ii
  x,_=apply(h);f,pred=apply(v)
  cut=float(np.quantile(npy(x),.950,method='higher'))
  ok=npy((f>cut)&(pred==chosen[:,None]).any(1))
  rates=np.array([ok[role[i]==k].mean() for k in range(3)])
  records.append((min(rates),rates@np.asarray(w),w,rates,cut))
 best=max(records,key=lambda a:a[0]);worst=min(records,key=lambda a:a[1])
 return dict(p=d['p'],sites=' '.join(map(str,d['stations1'])),loads=' '.join(map(str,d['load_nodes1'])),projected=project,
  best=best[0],prior=str(best[2]),rU=best[3][0],rL=best[3][1],rW=best[3][2],critical_mix=str(worst[2]),min_weighted=worst[1],q=worst[4])
def explore():
 t0=time.time();out=[]
 for p in [3,4]:
  for projected in ([False,True] if p==3 else[True]):
   for u in [x for x in rows(K/'B22_载序预选.csv') if int(x['p'])==p][:22]:
    d=aslay(u)
    r=oracle(d,projected)
    out.append(r)
   q=[x for x in out if x['p']==p and x['projected']==projected]
   print(p,projected,max(q,key=lambda r:r['min_weighted']),round(time.time()-t0,1),flush=True)
   tab(K/'B22_理想检验预试.csv',out)
if __name__=='__main__':explore()
