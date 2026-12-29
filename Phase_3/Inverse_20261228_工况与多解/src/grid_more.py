"""B25 search across constant scalar counts per 3-D measurement station for grids."""
from grid_spread import *
def base(x,p,seed,i):
 g=rng(2814,seed,x.g,x.k,p,i)
 v=g.permutation(x.n)
 tag='B5' if x.k<=8 else 'B9'
 if i>0:return v[x.k:x.k+p],v[:x.k]
 d=next(d for d in J(L/(tag+'.json'))['designs']if d['g']==x.g)
 s,l=indices(x.m,d);s=s[:p];l=l[:x.k]
 more=v[~np.isin(v,np.r_[s,l])];s=np.r_[s,more[:p-len(s)]]
 l=np.r_[l,more[p-min(p,len(d['stations1'])):][:x.k-len(l)]]
 assert len(np.unique(np.r_[s,l]))==len(s)+len(l)==p+x.k
 return s,l
def candidate(x,p,seed,n,steps,carry=None):
 trial=[]
 for j in range(n):
  s,l=base(x,p,seed,j)
  if j==n-1 and carry:
   u,v=x.fromrow(carry)
   s=np.r_[u[:p],np.setdiff1d(x.ix,np.r_[u,v])[:max(p-len(u),0)]]
   l=v
  ss,ll,_=x.select(None,p,(s,l),[1.,1.,.94,1.06][j%4],steps)
  r=x.rec('fast',ss,ll,x.criterion(x.exact0(ss,ll)),1.,j,0.)
  r['allfit']=x.rank(ss,ll);trial.append(r)
 return trial
def fine(x,row,it=10):
 s,l=x.fromrow(row)
 s,l,n=x.optimize0(s,l,it)
 sc,err=x.check0(s,l)
 r=x.rec('force',s,l,sc,1.,row['init'],err);r.update(allfit=x.rank(s,l))
 return r
def run():
 t=time.time();out=[];results=[]
 for g,k,eta,ps in [
  (25,64,0.,[36,38,40,42]),(25,32,0.,[38,40,42]),(35,32,0.,[17,18,19,20]),
  (45,32,0.,[19,20,21]),(45,64,0.,[20,21,22]),
  (45,4,0.,[19,20,21]),(45,2,0.,[19,22]),
  (35,16,0.,[19,20,21]),(25,16,0.,[43,45]),
  (25,32,.10,[42,44,46]),(35,32,.10,[19,20,21]),(45,32,.10,[20,21,22]),
  (25,4,0.,[58,64]),(35,4,0.,[24,26])]:
  x=Active(g,k,64//k,eta)
  prev=None
  for p in ps:
   trial=candidate(x,p,1,6,28,prev)
   best=max(trial,key=lambda q:q['proj'])
   out+=trial
   print(g,k,eta,p,round(best['proj'],6),round(best['allfit'],6),round(time.time()-t,1),flush=True)
   results.append(best);prev=best
   tab(K/'B25_重复与载位预选.csv',out);tab(K/'B25_站数预选.csv',results)
if __name__=='__main__':run()
