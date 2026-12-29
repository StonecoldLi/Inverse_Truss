"""Shorter loading menus. Select by nominal projected signal only.
No evaluation input or actions are read. Unsuccessful combinations are retained.
"""
from grid_more import Active,candidate,fine
from core import *
def menus():
 for g in [45,35,25]:
  for k in (16,8,4,2):
   for eta in ([.1]if k==8 else [0.,.1]):
    if (g,k,eta) in [(25,2,.1),(25,4,.1),(35,2,.1)]:continue
    yield g,k,eta
def search():
 tick=time.time();history=[];offers=[];brackets=[]
 for g,k,eta in menus():
  x=Active(g,k,64//k,eta)
  maxp=x.n-k;start=0;end=maxp;seen={}
  def explore(p):
   if p in seen:return seen[p]
   prev=seen[min(seen,key=lambda j:abs(j-p))]if seen else None
   seq=candidate(x,p,15,5,36,prev)
   if prev:
    s,l=x.fromrow(prev);s=np.r_[s[:p],np.setdiff1d(x.ix,np.r_[s,l])[:max(0,p-len(s))]]
    assert len(s)==p
    same=x.rec('carry',s,l,x.criterion(x.exact0(s,l)),0.,-1,0.)
    same.update(allfit=x.rank(s,l));seq.append(same)
   v=max(seq,key=lambda a:a['proj'])
   history.extend(seq);seen[p]=v;return v
  goal=.787
  while end-start>1:
   mid=(start+end)//2;v=explore(mid)
   if v['proj']<goal:start=mid
   else:end=mid
  cur=explore(end)
  brackets.append(cur)
  print(g,k,eta,end,maxp,round(cur['proj'],6),round(cur['allfit'],6),round(time.time()-tick,2),flush=True)
  targets=(max(1,end-1),end) if cur['proj']>=.779 else (end,)
  for p in targets:
   v=explore(p)
   seq=sorted([r for r in history if r['g']==g and r['k']==k and r['eta']==eta and r['p']==p],key=lambda q:-q['proj'])
   if p<maxp:
    f=[fine(x,r,8)for r in seq[:2]]
    history.extend(f);v=max([v,*f],key=lambda q:q['proj'])
   assert len(set(v['stations'].split())|set(v['loads'].split()))==p+k
   offers.append(v)
  tab(K/'B26_测点载位搜索.csv',history)
  tab(K/'B26_预选界线.csv',brackets)
  tab(K/'B26_短载序预选.csv',offers)
 assert len(brackets)==18
if __name__=='__main__':search()
