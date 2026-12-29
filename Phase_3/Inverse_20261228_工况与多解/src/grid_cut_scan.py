"""Search for improved grid station lower bounds. Deterministic, no observed samples."""
from grid_strong import *
def scan():
 out=[];t=time.time()
 for g,lam in [(25,.148),(35,.20),(45,.13)]:
  for k,r,eta in [(8,8,0.),(8,8,.1),(16,4,0.),(16,4,.1)]:
   a=init(g,lam,k,r,eta,grid=940,bins=128,levels=32,step=.23,low=-6.5,high=1.5)
   start=pick(rows(ROOT/'结果/B10a.csv'),g=g,k=k,r=r,eta=eta)
   left=int(start['new_lower'])-1
   right=min(a.n-k+1,3*(left+1)+5)
   while right>left+1:
    v=(left+right)//2
    c=stronger(a,v,steps=108,allow=1,stop_at=.79935)
    better=c.upper<.799999
    out.append(dict(g=g,p=v,k=k,r=r,eta=eta,lam=lam,upper=c.upper,iteration=c.b,exclude=int(better)))
    if better:left=v
    else:right=v
    tab(K/'B24_网架下界搜索.csv',out)
   print(g,k,eta,'exclude',left,'sec',round(time.time()-t,1),flush=True)
if __name__=='__main__':scan()
