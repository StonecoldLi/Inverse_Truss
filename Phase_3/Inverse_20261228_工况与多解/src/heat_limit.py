"""B38, 4 of 5 allowed loads with 3 XYZ stations. Independent thermal-only upper bound."""
from contact_heat import *
from common_upper import dev,converted,host,torch,use_cuda
def sources():
 return {k:digest(ROOT/k)for k in ['plans/B38.md','plans/B34.json','结果/B33_nodes.csv',*['src/'+s for s in ('core.py','b15.py','score.py','common_upper.py','contact_probe.py','contact_heat.py','heat_limit.py','heat_cuda.py','heat.cu')]]}
def lock():
 f=L/'B38.json';assert not f.exists()
 dum(f,dict(source=sources(),budget=.005,sites=[6,9,12,15,18],n=1430,block=8192,
  rate=[.60,.30,.15,.075,.030,.012,.004,.0015,.0005],lambda0=.65,guard=1.e-7,
  domain=list(range(3190,3196)),samples=[8192*4**r for r in range(6)],strata=[3,4,5,6,8,10]))
 print(digest(f))
def problem(m,sites):
 z=setup(m);ids=[];T=[];P=[]
 for l in combinations(np.searchsorted(m.nodes+1,sites),4):
  for s in combinations(np.setdiff1d(np.arange(len(m.z)),l),3):
   b=obj(m,z,s,l);ids.append((s,l))
   T.append(np.stack([b.x.T,b.v.T],axis=1))
   P.append(np.column_stack([b.j,b.h.T,b.u.T,b.a2,b.ab,b.b2,b.rho,b.jh,b.ju]))
 return ids,np.stack(T),np.stack(P)
def block(m,z,inputs,t,params,values,bins,test):
 y,e,f=values;n=len(f);k=len(inputs)
 def cpu(j,h):
  s,l=inputs[j];v=obj(m,z,s,l);a,b=trival(integrate(v,y[:h],e[:h],f[:h],bins))
  return a+np.minimum(.65,b)
 if use_cuda:
  from heat_cuda import dispatch
  v=converted(t.reshape(k*150,-1))@converted(e.T)
  a=torch.empty((k,n),dtype=torch.float64,device=dev)
  dispatch('heat_limit',[v,converted(params),converted(np.column_stack([y,f]).T),converted(m.w),a],[k,n,bins],k*n)
  out=host(a)
  if test:
   for j in [0,k-1]:
    h=min(120,n);w=cpu(j,h)
    assert np.max(abs(w-out[j,:h])/np.maximum(1.,w))<1.e-7
 else:out=np.array([cpu(j,n)for j in range(k)])
 assert np.isfinite(out).all()and np.min(out)>=0.
 return out
def label(m,a):
 return ' '.join(map(str,m.nodes[list(a)]+1))
def run():
 cfg=J(L/'B38.json');assert cfg['source']==sources()
 g=model(100);z=setup(g);start=time.perf_counter()
 pairs,t,h=problem(g,cfg['sites'])
 minjac=np.minimum(1.,(1+h[:,:,11]/(4-h[:,:,9])).min(1))
 assert minjac.min()>.8 and len(pairs)==cfg['n']and h.shape==(1430,75,12)
 n0=cfg['block'];rates=np.array(cfg['rate']);delta=cfg['budget']/(cfg['n']*len(cfg['samples'])*len(rates))
 active=np.arange(len(pairs));cur={};record=[];summary=[]
 print(dev,len(active),minjac.min(),flush=True)
 for rd,(n,bins)in enumerate(zip(cfg['samples'],cfg['strata'])):
  if len(active)==0:break
  batch=32 if use_cuda else 4;avg=np.zeros(len(active));logs=np.zeros((len(active),len(rates)))
  for j in range(n//n0):
   values=draws(rng(3161,cfg['domain'][rd],j),n0,3)
   for i in range(0,len(active),batch):
    sl=slice(i,i+batch);k=active[sl]
    v=block(g,z,[pairs[a]for a in k],t[k],h[k],values,bins,j==0 and i%256==0)
    avg[sl]+=v.sum(1)
    for b,r in enumerate(rates):logs[sl,b]+=np.log1p(r*(v/.2325-1)).sum(1)
  lowers=.2325*(1.+np.expm1((logs+math.log(delta))/n)/rates)
  upper=1.0325-lowers.max(1)+cfg['guard'];point=1.0325-avg/n
  passed=upper<.7999999;held=(rd>=2)&(point>.805)
  for j,k in enumerate(active):
   s,l=pairs[k]
   r=dict(index0=k,stations=label(g,s),loads=label(g,l),round=rd+1,n=n,domain=cfg['domain'][rd],bins=bins,delta=delta,det_low=minjac[k],
      mean=avg[j]/n,best_t=rates[lowers[j].argmax()],upper=upper[j],excluded=int(passed[j]),held=int(held[j]),
      **{'logsum'+str(a+1):logs[j,a]for a in range(len(rates))})
   record.append(r)
   if k not in cur or r['upper']<cur[k]['upper']:cur[k]=r
  res=dict(round=rd+1,n=n,count=len(active),excluded=int(passed.sum()),held=int(held.sum()),
   left=sum(1-y['excluded']for y in cur.values()),worst=max(y['upper']for y in cur.values()),max_point=point.max())
  summary.append(res);print(res,round(time.perf_counter()-start,3),flush=True)
  active=active[~(passed|held)]
  tab(K/'受压桁架_温变逐轮.csv',record)
 tab(K/'受压桁架_三站温变上界.csv',[cur[k]for k in range(len(pairs))])
 tab(T/'受压桁架_三站温变排除.csv',summary)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:run()
