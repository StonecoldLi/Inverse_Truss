"""Bound expected alarm probability under each mixture without observing its true support.
The development samples determining the mixture and lambda are kept distinct from the five numerical tests.
"""
from strata_shift import *
from common_upper import torch,converted,host,use_cuda,dev,kl_lower
if use_cuda:from channel_cuda import dispatch
def evaluate_pack(T,P,w,y,e,f,bins,verify=False):
 n=len(y);rows=len(T);H=np.column_stack([y,f])
 if use_cuda:
  a=converted(T.reshape(rows*150,76))@converted(e.T)
  out=torch.empty((rows,3,n),dtype=torch.float64,device=dev)
  dispatch('strata_density',[a,converted(P),converted(H.T),converted(w),out],[rows,n,bins],rows*n)
  v=host(out)
  if verify:
   for j in [0,rows-1]:
    h=min(256,n)
    ref=sample_cpu(T[j],P[j],y[:h],e[:h],f[:h],bins)@w.T
    assert np.max(abs(np.minimum(v[j,:,:h].T,4.)-np.minimum(ref,4.)))<1.e-7
 else:
  v=np.zeros((rows,3,n))
  for j in range(rows):
   for k in range(0,n,2048):
    i=slice(k,k+2048);v[j,:,i]=(sample_cpu(T[j],P[j],y[i],e[i],f[i],bins)@w.T).T
 assert np.isfinite(v).all()and v.min()>=0
 return v
def clips():
 return np.array([[.04,.12,.84],[.09,.18,.73],[.15,.25,.60],[.03,.32,.65],[.18,.08,.74],[.01,.04,.95],
       [.1,.40,.50],[.45,.1,.45],[.03,.55,.42],[.01,.01,.98],[.30,.30,.40]])
def optimize():
 r=reference();S,L,table=anchors3(r);n=len(S)
 start=time.time()
 weights=clips();assert np.max(abs(weights.sum(1)-1))<1.e-14
 levels=np.array([.32,.46,.57,.68,.77,.86,.97,1.1])
 y,e,f=null(4096,2497)
 out=[];batch=64 if use_cuda else 4
 for i in range(0,n,batch):
  T,P=pack(r,S[i:i+batch],L[i:i+batch])
  v=evaluate_pack(T,P,r.W,y,e,f,2,not i)
  # Choose an admissible class mixture and charge independently of later draws.
  a=weights@v
  best=np.ones(len(T))*2.;u=np.zeros(len(T),int);q=u.copy()
  for h,b in enumerate(levels):
   upper=1.+.05*b-np.minimum(a,b).mean(2);k=upper.argmin(1);val=upper[np.arange(len(k)),k]
   m=val<best;u[m]=k[m];q[m]=h;best[m]=val[m]
  for k in range(len(v)):
   a0=table[i+k]
   out.append(dict(id_design=a0['i'],stations=a0['stations'],loads=a0['loads'],pilot=best[k],
       mixU=weights[u[k],0],mixL=weights[u[k],1],mixW=weights[u[k],2],charge=levels[q[k]]))
  if i%(batch*20)==0:print(i,n,best.max(),round(time.time()-start,1),flush=True)
 tab(K/'B22_支座混合选择.csv',out)
 print('pilot greatest',max(out,key=lambda u:u['pilot']),round(time.time()-start,1),flush=True)
def protocol():
 p=J(L/'B22_support.json')
 assert digest(L/'B22_support.md')==p['note']
 for a,b in p['files'].items():assert digest(ROOT/a)==b,a
 return p
def lock():
 assert not (L/'B22_support.json').exists()
 files=['核查/B22_支座混合选择.csv','核查/B22_三站分组必要界.csv','src/strata_bounds.py','src/strata_necessary.py','src/strata_shift.py','src/strata_shift_mc.py','src/channel.cu']
 d=dict(note=digest(L/'B22_support.md'),files={a:digest(ROOT/a) for a in files},n=[16384,65536,262144,1048576,4194304],
        seed=2510,items=8219,delta=.005,limit=.7999999,guard=1.e-7,intervals=3,block=8192)
 dum(L/'B22_support.json',d)
def test():
 cfg=protocol()
 r=reference();S,L,table=anchors3(r)
 records=rows(ROOT/'核查/B22_支座混合选择.csv')
 assert len(records)==len(S)==cfg['items']
 for a,b in zip(table,records):assert a['i']==b['id_design']and a['stations']==b['stations']and a['loads']==b['loads']
 w=np.array([[float(t[k])for k in ('mixU','mixL','mixW')]for t in records])
 assert np.max(abs(w.sum(1)-1))<1.e-14 and np.min(w)>=0.
 lam=np.array([float(t['charge'])for t in records])
 delta=cfg['delta']/(len(records)*len(cfg['n']))
 active=np.arange(len(records));best={};summary=[];history=[];start=time.time()
 print('test',dev,delta,digest(ROOT/'plans/B22_support.json'),flush=True)
 for rnd,n in enumerate(cfg['n']):
  if not len(active):break
  batch=48 if use_cuda else 4
  block=cfg['block'];assert n%block==0
  # Keep the same draws across layouts. No distributional independence across layouts is needed.
  total=np.zeros(len(active));pop=cfg['seed']+rnd
  for part in range(n//block):
   y,e,f=null(block,pop,part)
   for i in range(0,len(active),batch):
    j=active[i:i+batch]
    template,P=pack(r,S[j],L[j])
    a=evaluate_pack(template,P,r.W,y,e,f,cfg['intervals'],not i and not part)
    phi=np.minimum(np.einsum('ij,ijk->ik',w[j],a),lam[j,None])
    total[i:i+batch]+=phi.sum(1)
    if i and i%(batch*40)==0 and part==0:print('layout',i,len(active),round(time.time()-start,1),flush=True)
  d=lam[active];m=total/n
  l=kl_lower(m,d,n,delta)
  upper=1.+.05*d-l+cfg['guard']
  for k,j in enumerate(active):
   t=records[j];u=upper[k]
   rec=dict(**t,round=rnd+1,pop=pop,n=n,delta=delta,mean=m[k],lower=l[k],upper=u,excluded=int(u<cfg['limit']))
   history.append(rec)
   if j not in best or best[j]['upper']>u:best[j]=rec
  kept=active[upper>=cfg['limit']]
  summary.append(dict(round=rnd+1,n=n,pop=pop,layouts=len(active),unresolved=len(kept),largest_point=(1.+.05*d-m).max(),largest_upper=upper.max(),prior_bound=max(row['upper']for row in best.values())))
  print(summary[-1],round(time.time()-start,1),flush=True)
  tab(K/'B22_三站支座逐轮.csv',history)
  tab(T/'B22_support.csv',summary);active=kept
 tab(K/'B22_三站支座上界.csv',[best[j]for j in range(len(records))])
if __name__=='__main__':
 if '--pilot'in sys.argv:optimize()
 elif '--lock'in sys.argv:lock()
 else:test()
