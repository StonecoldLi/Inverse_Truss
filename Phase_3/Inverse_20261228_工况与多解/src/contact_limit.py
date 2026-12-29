"""Upper bounds via the density of an augmented observation. See plans/B36.md.
These tests are solely necessary conditions. The independent inference does not use this program.
"""
from contact_shift import pack,sample,trival
from common_upper import kl_lower,torch,converted,host,dev,use_cuda
from core import *
from itertools import combinations
def stamp():
 return {s:digest(ROOT/s)for s in ['plans/B35.json','plans/B36.md','结果/B33_nodes.csv',
  *['src/'+s for s in ['contact_limit.py','contact_shift.py','contact_probe.py','contact.cu','contact_cuda.py',
    'common_upper.py','core.py','b15.py','score.py']]]}
def lock():
 p=L/'B36.json';assert not p.exists()
 dum(p,dict(inputs=stamp(),samples=[16384,65536,262144,1048576],domain=[3060,3061,3062,3063],alpha=.005,count=1365,
  cap=1.,charge=.5,block=8192,guard=1.e-7,bins=4))
def problem(m,p):
 loads=[9,12,15];l=np.searchsorted(m.nodes+1,loads);s0=[j for j in range(17)if j not in l]
 index=np.array(list(combinations(s0,p)))
 T=[];P=[]
 for a in index:
  b=pack(m,a,l)
  assert np.max(abs(b.jh))<1.e5 and np.min(1.+.25/(1.-.25*b.rho)*b.je)>.9
  T.append(np.stack([b.x.T,b.u.T],axis=1))
  P.append(np.column_stack([b.j,b.h.T,b.e.T,b.aa,b.ab,b.bb,b.rho,b.jh,b.je]))
 return index,np.stack(T),np.stack(P),l

def batches(m,s,l,T,P,y,z,f,bins,verify):
 n=len(y);size=len(T)
 H=np.column_stack([y,f]);out=np.zeros((size,n))
 def cpu(i,a):
  b=pack(m,s[i],l);w=sample(b,y[:a],z[:a],f[:a],bins);x,q=trival(w)
  return np.minimum(1.,x+np.minimum(.50,q))
 if use_cuda:
  from contact_cuda import dispatch
  a=converted(T.reshape(size*150,-1))@converted(z.T)
  v=torch.empty((size,n),device=dev,dtype=torch.float64)
  assert T.shape==(size,75,2,z.shape[1])and P.shape==(size,75,18)and H.shape==(n,5)
  dispatch('support_limit',[a,converted(P),converted(H.T),converted(m.w),v],[size,n,bins],size*n)
  out=host(v)
  if verify:
   for j in {0,size-1}:
    r=min(n,160)
    assert np.max(abs(cpu(j,r)-out[j,:r]))<1.e-7
 else:
  for j in range(size):out[j]=cpu(j,n)
 assert np.isfinite(out).all()and out.min()>=0 and out.max()<=1.
 return out.sum(1)

def run():
 cfg=J(L/'B36.json');assert cfg['inputs']==stamp()
 m=model(100);hist=[];totals=[];summary=[];delta=.005/(4*1365)
 st=time.perf_counter()
 for p in (3,4):
  S,t,a,l=problem(m,p);q=np.arange(len(S));best={}
  print('B36',dev,p,len(q),t.shape,flush=True)
  for j,(n,pop)in enumerate(zip(cfg['samples'],cfg['domain'])):
   block=cfg['block'];assert n%block==0
   if not len(q):break
   u=np.zeros(len(q));batch=16 if use_cuda else 3
   for r in range(n//block):
    gen=rng(607,pop,p,r);y=gen.uniform(20,100,(block,4))*gen.choice([-1,1],(block,4))
    noise=gen.normal(size=(block,9*p+4));f=gen.random(block)
    for i in range(0,len(q),batch):
     v=q[i:i+batch]
     u[i:i+batch]+=batches(m,S[v],l,t[v],a[v],y,noise,f,cfg['bins'],r==0 and i%128==0)
   mean=u/n;low=kl_lower(mean,1.,n,delta)
   hi=1.025-low+cfg['guard'];mid=1.025-mean
   discard=hi<.7999999;hold=(n>=65536)&(mid>.805)
   for b,idx in enumerate(q):
    x=dict(p=p,id0=int(idx),stations=' '.join(map(str,m.nodes[S[idx]]+1)),loads='9 12 15',round=j+1,pop=pop,n=n,delta=delta,
      mean=mean[b],lower=low[b],upper=hi[b],excluded=int(discard[b]),held=int(hold[b]))
    hist.append(x)
    if idx not in best or x['upper']<best[idx]['upper']:best[idx]=x
   stats=dict(p=p,round=j+1,n=n,tested=len(q),excluded=int(discard.sum()),held=int(hold.sum()),
     left=sum(1-x['excluded']for x in best.values()),upper=max(t0['upper']for t0 in best.values()),largest_point=mid.max())
   print(stats,round(time.perf_counter()-st,2),flush=True);summary.append(stats)
   q=q[~(discard|hold)]
   tab(K/'受压桁架_支座功效逐轮.csv',hist)
  totals.extend(best[k]for k in range(len(S)))
 assert len(totals)==1365
 tab(T/'受压桁架_支座功效.csv',summary);tab(K/'受压桁架_支座功效上界.csv',totals)
def additional():
 out=[]
 for x in rows(ROOT/'结果/B35_rates.csv'):
  l,h=cp(int(x['fa']),int(x['nh']),.045/420);a,b=cp(int(x['hits']),int(x['nd']),.045/420)
  assert int(x['joint'])>=int(h<=.05 and a>=.8)
  out.append(dict(key=x['key'],p=x['p'],scenario=x['scenario'],nH=x['nh'],false=x['fa'],loH=l,hiH=h,nD=x['nd'],hits=x['hits'],loD=a,hiD=b,
     tested=210,batch_alpha=.045,passed=int(h<=.05 and a>=.8)))
 tab(T/'受压桁架_同步区间.csv',out)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:run();additional()
