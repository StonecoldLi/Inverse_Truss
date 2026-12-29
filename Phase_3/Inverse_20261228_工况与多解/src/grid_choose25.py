"""Non-adaptive selection for the constant-displacement-count test, based on the nominal projected signal."""
from grid_more import *
MENU=[(35,32,0.,[18,19,20]),(35,32,.10,[20,21]),
      (45,32,0.,[20,21,22]),(45,32,.10,[22,23]),(45,64,0.,[21,22]),
      (25,32,0.,[40,42]),(25,32,.10,[44,46]),(25,64,0.,[36,38,40])]
def select():
 pool=rows(K/'B25_重复与载位预选.csv');out=[];history=[];t=time.time()
 for g,k,e,P in MENU:
  x=Active(g,k,64//k,e);prev=None
  for p in P:
   options=[r for r in pool if int(r['g'])==g and int(r['p'])==p and int(r['k'])==k and float(r['eta'])==e]
   if not options:options=candidate(x,p,4,6,28,prev)
   best=sorted(options,key=lambda i:-float(i['proj']))[:2]
   if prev is not None:
    s,l=x.fromrow(prev);e0=np.setdiff1d(x.ix,np.r_[s,l])[:p-len(s)]
    best.append(x.rec('carry',np.r_[s,e0],l,0.,0.,-1,0.))
   new=[fine(x,r,it=11)for r in best];a=max(new,key=lambda q:q['proj'])
   history+=new;prev=a;out.append(a)
   print(g,k,e,p,round(a['proj'],6),round(a['allfit'],6),round(time.time()-t,2),flush=True)
   tab(K/'B25_方案复选.csv',history);tab(K/'B25_方案固定.csv',out)
if __name__=='__main__':select()
