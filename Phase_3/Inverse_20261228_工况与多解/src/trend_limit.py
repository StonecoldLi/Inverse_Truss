"""G100 proof by revealing part of the load and support information, B37.
No damaged outcomes or structurally selected labels are used in the inequality.
"""
from contact_mix import *
from conditions import setting
def stamps():
 return {s:digest(ROOT/s) for s in ['plans/B37.md','plans/B35.json','结果/B33_nodes.csv',*['src/'+x for x in (
   'trend_limit.py','contact_mix.py','static_bound.py','mix_cuda.py','mix.cu','score.py','common_upper.py','contact_probe.py','core.py','conditions.py','design.py')]]}
def lock():
 path=L/'B37.json';assert not path.exists()
 p=dict(stamp=stamps(),lam=.60,guard=1.e-7,domain=list(range(3140,3146)),budget=.005,
  layouts=9009,orders=[[9,12,15],[12,9,15],[9,15,12]],samples=[8192*4**t for t in range(6)],bins=[3,4,5,6,8,10],
  rates=[.60,.30,.15,.075,.030,.012,.004,.0015,.0005],extra=-1,block=8192)
 dum(path,p);print(digest(path))
def model0(loads):
 d=J(L/'B35.json')['designs'][-1];assert d['stations1']==[3,4,5,6,7,8,10,11,13,14,16,17,18,21]
 m=setting(dict(d,load_nodes1=list(loads)))
 assert m.q==3 and m.nz==4 and m.k==10 and m.h==42 and np.allclose(m.a,[-1.,0.,1.])
 return m
def samples(p,ord0,seed,part,n):
 gen=rng(3131,p,seed,ord0,part)
 y=gen.uniform(bounds_min,bounds_max,(n,10))*gen.choice([-1,1],(n,10))
 return y,gen.normal(size=(n,p*9+10)),gen.random(n)
def label(s):return ' '.join(map(str,s))
def assessment(terms,n,alpha,rates):
 a=terms/n
 values=.23*(1+np.expm1(a+math.log(alpha)/n)/rates)
 return 1.03-values.max(1)+1.e-7,np.argmax(values,axis=1)
def calculate():
 cfg=J(L/'B37.json');assert cfg['stamp']==stamps()
 print('B37',dev,flush=True)
 t=time.perf_counter();hist=[];final=[];summary=[];factor=np.array(cfg['rates']);size=cfg['block']
 delta=cfg['budget']/(cfg['layouts']*len(factor)*len(cfg['samples']))
 for p in (4,5):
  for ix,loads in enumerate(cfg['orders']):
   m=model0(loads);ss=np.array(list(combinations(m.d['stations1'],p)))
   best={};active=np.arange(len(ss))
   for rd,n in enumerate(cfg['samples']):
    if len(active)==0:break
    dd=cfg['domain'][rd];nbin=cfg['bins'][rd]
    sums=np.zeros((len(active),len(factor)));avg=np.zeros(len(active));jac=np.zeros(len(active))
    batch=16 if use_cuda else 4
    assert n%size==0
    for k in range(0,len(active),batch):
     ids=active[k:k+batch];sl=slice(k,k+len(ids));obj=setup(m,ss[ids],cfg['extra'])
     jac[sl]=[r.tol for r in obj[0]]
     for b in range(n//size):
      y,z,f=samples(p,ix,dd,b,size)
      v=evaluate_set(obj,(y,z,f),nbin,b==0 and k==0)
      x=v[:,0]+np.minimum(.6,v[:,1])
      avg[sl]+=x.sum(1)
      for a,h in enumerate(factor):
       sums[sl,a]+=np.log1p(h*(x/.23-1)).sum(1)
     if k%512==0 and len(active)>128:print(p,ix+1,rd+1,k,len(active),round(time.perf_counter()-t,2),flush=True)
    hi,options=assessment(sums,n,delta,factor)
    mid=1.03-avg/n
    skip=(rd>=2)&(mid>.805);excluded=hi<.7999999
    for j,a in enumerate(active):
     r=dict(p=p,sequence=ix+1,loads=label(loads),index0=a,stations=label(ss[a]),round=rd+1,n=n,domain=dd,bins=nbin,
       delta=delta,mu0=.23,max_norm=jac[j],mean=avg[j]/n,best_t=factor[options[j]],upper=hi[j],excluded=int(excluded[j]),held=int(skip[j]),
       **{'logsum'+str(v+1):sums[j,v]for v in range(len(factor))})
     hist.append(r)
     if a not in best or best[a]['upper']>r['upper']:best[a]=r
    total=dict(p=p,sequence=ix+1,loads=label(loads),round=rd+1,n=n,trials=len(active),excluded=int(excluded.sum()),held=int(skip.sum()),
     left=sum(1-s['excluded']for s in best.values()),worst=max(s['upper']for s in best.values()),highest_point=mid.max())
    summary.append(total);print(total,round(time.perf_counter()-t,2),flush=True)
    active=active[~(excluded|skip)]
    tab(K/'受压桁架_趋势逐轮.csv',hist)
   final.extend(best[q]for q in range(len(ss)))
 assert len(final)==cfg['layouts']
 tab(T/'受压桁架_顺序排除.csv',summary)
 tab(K/'受压桁架_趋势上界.csv',final)
def joint():
 data=[]
 for x in rows(ROOT/'结果/B35_rates.csv'):
  l,h=cp(int(x['fa']),int(x['nh']),.040/420);a,b=cp(int(x['hits']),int(x['nd']),.040/420)
  assert int(x['joint'])>=int(h<=.05 and a>=.8)
  data.append(dict(key=x['key'],p=x['p'],scenario=x['scenario'],nH=x['nh'],false=x['fa'],loH=l,hiH=h,nD=x['nd'],hits=x['hits'],loD=a,hiD=b,
     tested=210,batch_alpha=.040,passed=int(h<=.05 and a>=.8)))
 tab(T/'受压桁架_最终联合区间.csv',data)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:calculate();joint()
