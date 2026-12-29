"""Combine no-nuisance exclusion results without attributing extra evidence to validation samples."""
from station_certify import *
from scipy.special import ndtr,ndtri
def fine_check(a):
 ids=np.load(R/'G35_k4_e10_possible.npy',allow_pickle=False)
 details=rows(T/'B29_close.csv')
 assert len(ids)==len(details) and a.g==35
 answers=[]
 for j,i in enumerate(ids):
  s=' '.join(str(int(n))for n in a.names[i]);rec=pick(details,loads=s)
  lam=float(rec['lam']);assert lam>0
  # Choose a slightly different multiplier. Maximise by bracketing, with 3072 upper endpoints.
  lam=round(lam,4);n=3072
  good=np.ones(a.n,bool);good[i]=False
  D=np.sqrt(np.sum(a.A[good],0)*a.z.C[i].sum(0)*6.4)*(1+1.e-9)
  w=a.z.w;ratio=a.z.rho+1.e-9
  d=.1+.15*np.arange(1,n+1)/n
  u=D[:,None]/.175/(1./d[None,:]-ratio[:,None])
  lo=np.full(len(D),-36.);hi=np.full(len(D),ndtri(.05))
  for _ in range(29):
   x=.5*(lo+hi);term=np.clip(-.5*u*(u+2*x[:,None]),-720.,60.)
   big=w*np.exp(term).mean(1)>lam
   hi=np.where(big,hi,x);lo=np.where(big,x,lo)
  upper=.15*lam+float(w@ndtr(u+hi[:,None]).mean(1))-lam*np.where(lo>-36.,ndtr(lo),0.).sum()+2.e-7
  assert upper<=float(rec['upper'])+.00002,(s,upper,rec['upper'])
  answers.append(dict(loads=s,n=n,lam=lam,main_upper=float(rec['upper']),dense_upper=upper,both_exclude=int(max(float(rec['upper']),upper)<.8)))
 tab(K/'B29_临界六组独立复算.csv',answers)
 return answers
def main():
 basis=rows(ROOT/'结果/B25_bound.csv');full=rows(T/'B29_full.csv');sn=rows(K/'B29_遍历独立核对.csv')
 proofs=rows(T/'B29_pair.csv')+rows(T/'B29_four.csv')
 out=[];extra=[];cache={}
 for u in full:
  g,k,e=int(u['g']),int(u['k']),float(u['eta'])
  if g not in cache:cache[g]=init(g,u)
  a=cache[g];key=dict(g=g,k=k,eta=e)
  ref=pick(basis,**key);w=pick(sn,**key)
  p=int(ref['excluded_through']);available=a.n-k
  bound=float(ref['upper']);method='assignment';maxleft=float(w['max_fully_excluded'])
  n=int(w['check_remaining'])
  assert maxleft<.8
  def preferred(x,m):return int(x)>p or (int(x)==p and float(m)<bound)
  if n==0:
   cand=max(float(u['upper']),float(w['check_upper']))
   if preferred(available,cand):p,bound,method=available,cand,'all_load_sets'
  elif (g,k,e)==(35,4,.1):
   cols=fine_check(a);assert len(cols)==n
   power=max(max(v['main_upper'],v['dense_upper'])for v in cols)
   if all(s['both_exclude']for s in cols)and preferred(available,max(maxleft,power)):
    p,bound,method=available,max(maxleft,power),'full_refined'
  elif any(int(v['g'])==g and int(v['k'])==k and float(v['eta'])==e for v in proofs):
   v=pick(proofs,**key)
   assert n==int(v['retained'])
   test=test_slope(a,v)
   extra.append(dict(**key,combinations=n,stations=v['excluded_through'],main=v['worst_retained'],dense=test,verified=1))
   trial=max(test,float(v['worst_retained']),maxleft)
   if preferred(v['excluded_through'],trial):
    p,bound,method=int(v['excluded_through']),trial,'loads_then_stations'
  assert p<=available and bound<.8
  out.append(dict(**key,r=64//k,n=a.n,available=available,layouts=u['sets'],full_upper=u['upper'],remaining_dense=n,
      best_fully_excluded=maxleft,previous_excluded=ref['excluded_through'],previous_upper=ref['upper'],excluded_through=p,
      necessary=p+1,upper=bound,method=method,excluded_all=int(p==available),additional=p-int(ref['excluded_through'])))
  print(g,k,e,method,ref['necessary'],p+1,bound,flush=True)
 assert len(out)==12 and len(extra)==4
 tab(K/'B29_分支测站独立复核.csv',extra);tab(T/'B29_limits.csv',out)
if __name__=='__main__':main()
