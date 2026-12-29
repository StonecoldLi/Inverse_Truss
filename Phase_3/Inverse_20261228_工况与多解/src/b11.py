"""Continue B10's deterministic upper limits by the common alarm bound previously used in A10."""
from practical_joint import *
def main():
 cfg=dict(designs=1561,sizes=[8192,32768,131072],settings=[list(u)for u in groups],lam=.205,pop=2161,
    delta=.005/(1561*3*7),protocol=digest(L/'B11.md'),criterion=.7999999)
 path=L/'B11.json'
 if not path.exists():dum(path,cfg)
 else:assert J(path)==cfg
 ct.delta=cfg['delta']
 t=time.perf_counter();out=[];keep=[];hist=[];m=stage(100)
 for j,(k,r,eta)in enumerate(groups):
  z=eligible(m,k,r,eta);ids=np.arange(len(z.S));winners={}
  for a,n in enumerate(cfg['sizes']):
   if not len(ids):break
   pop=cfg['pop']+3*j+a
   y=draws(n,pop,dimension=k*3);ok=[];h,bins,b=(192,96,.5)if a<2 else(384,192,1.5)
   bs=40 if use_cuda else 6
   for i in range(0,len(ids),bs):
    ix=ids[i:i+bs];l=np.full(len(ix),cfg['lam']);lim=np.full_like(l,b)
    base,mn,u=calc(m,z,ix,h,bins,l,lim,y,not i,truss_init)
    lb,test=lower(mn,u,lim,n)
    ub=1.+.15*l-base-lb
    for f,p in enumerate(ix):
     item=dict(g=100,k=k,r=r,eta=eta,i=p,station1=m.nodes[z.S[p]]+1,loads1=' '.join(map(str,m.nodes[z.L[p]]+1)),
       first=z.UB[p],round=a+1,n=n,pop=pop,h=h,bins=bins,lam=l[f],cap=b,base=base[f],mc=mn[f],m2=u[f],test=test[f],lb=lb[f],
       upper=ub[f],excluded=int(ub[f]<cfg['criterion']))
     hist.append(item)
     if p not in winners or winners[p]['upper']>item['upper']:winners[p]=item
     if not item['excluded']and(a or ub[f]<.81):ok.append(p)
    if i%(bs*25)==0:print(k,r,eta,a,i,'/',len(ids),round(time.perf_counter()-t,2),flush=True)
   ids=np.asarray(ok)
  assert len(winners)==len(z.S)
  keep.extend(winners.values());last=max(u['upper']for u in winners.values())
  q=dict(g=100,k=k,r=r,eta=eta,count=17*math.comb(16,k),by_NP=z.screened,joint=len(z.S),by_common=last,
   remaining=sum(1-x['excluded']for x in winners.values()),upper=max(z.screened,last))
  out.append(q);print(q,flush=True)
  tab(K/'B11_各次上界.csv',hist);tab(K/'B11_布置.csv',keep);tab(T/'B11.csv',out)
 assert len(keep)==cfg['designs']
if __name__=='__main__':main()
