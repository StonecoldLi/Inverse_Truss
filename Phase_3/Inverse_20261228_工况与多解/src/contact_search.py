"""One-sided vertical reactions under a specified additional constraint.
B34 and B35 share this design step. The primary results do not impose this constraint.
"""
from grid_force_search import Active,compare
from core import *
from ranges import outputs
from itertools import combinations

def limits(g,w):
 m=model(g);nf=len(m.free);nd=m.Nsite;ii=m.xyz
 Y,C,N=outputs(m,w);isup=nf+m.m+np.flatnonzero(m.fixed%3==2)
 lo=0.;hi=0.;Rmin=np.full(nd,np.inf);Rmax=np.full(nd,-np.inf)
 pk=np.zeros(nd);sn=pk.copy();st=m.z
 for j in range(-1,m.m):
  A=Y if j<0 else Y+np.outer(C[:,j],N[j])
  basis=abs(A[:,nd:]);x=A[:,:nd]
  v=basis[:,2:];e=1.60*basis[:,0]+.65*basis[:,1]+100*(v.sum(1)if w>1 else v.max(1))
  dw=.005*abs(x)+e[:,None];a,b=x-dw,x+dw;mx=abs(x)+dw
  Rmin=np.minimum(Rmin,a[isup].min(0));Rmax=np.maximum(Rmax,b[isup].max(0))
  pk=np.maximum(pk,mx[:nf].max(0));sn=np.maximum(sn,mx[nf:nf+m.m].max(0))
  lo=np.minimum(lo,a[ii]);hi=np.maximum(hi,b[ii])
 source=[r for r in rows(ROOT/'结果/B33_nodes.csv')if int(r['g'])==g and int(r['active'])==w]
 assert len(source)==nd and np.max(np.abs(Rmin-np.array([float(y['any_min_kN'])for y in source])))<1.e-8
 assert np.all(pk<8) and np.all(sn<80)
 eligible=Rmin>=-1.e-9
 L0=lo.copy();H0=hi.copy();ix=np.arange(nd)
 L0[ix,:,ix]=0.;H0[ix,:,ix]=0.
 span=np.max(H0[:,:,eligible].max(2)-L0[:,:,eligible].min(2),1)
 return NS(g=g,w=w,m=m,okL=eligible,okS=span<=8.,lo=lo,hi=hi,span=span,Rmin=Rmin,Rmax=Rmax,pk=pk,sn=sn)

class Constrained(Active):
 def __init__(self,v,k,r,eta,sd):
  super().__init__(v.g,k,r,eta,sd);self.valid=v
  self.okL=v.okL;self.okS=v.okS;assert np.array_equal(self.m.nodes,v.m.nodes)
 def okay(self,s,l):
  return bool(self.okL[l].all()and self.okS[s].all()and len(np.unique(np.r_[s,l]))==len(s)+self.k)

 def select(self,gen,p,start,scale,iters):
  # Rational approximation to the Gaussian detection curve, efficient for thousands of swaps.
  A=self.A/scale;B=self.B;w=self.w
  s,l=map(lambda t:np.array(t,dtype=int),start)
  assert len(s)==p and len(l)==self.k and len(set(s)|set(l))==p+self.k
  def f(e):return 1-((1./(1.+e**2))@w)
  X=A[s].sum(0);Y=B[l].sum(0);v=f(X*Y)
  for epoch in range(iters):
   free=np.ones(self.n,dtype=bool);free[s]=free[l]=False
   opt=v;sl=None
   # Load substitution, including a direct swap with a station.
   for b,t in enumerate(l):
    cand=self.ix[(free | (np.isin(self.ix,s)&self.okS[t]))&self.okL]
    q=X+np.where(free[cand,None],0.,A[t]-A[cand])
    score=f((Y-B[t]+B[cand])*q)
    j=score.argmax();nv=score[j]
    if nv>opt+1.e-10:
     opt=nv;sl=s.copy(),l.copy();j0=cand[j]
     if not free[j0]:sl[0][s==j0]=t
     sl[1][b]=j0
   if free.any():
    costs=f((X-A[s])*Y)
    idx=np.argsort(-costs)[:min(p,6)]
    other=self.ix[free&self.okS];dv=f((X+A[other])*Y)
    add=other[np.argsort(-dv)[:min(len(other),6)]]
    for side,indices,players in ((0,idx,other),(1,add,s)):
     for k in indices:
      val=f((X-A[s[k]]+A[players])*Y)if not side else f((X+A[k]-A[players])*Y)
      b0=val.argmax()
      if val[b0]>opt+1.e-10:
       opt=val[b0];sl=s.copy(),l.copy()
       if side:sl[0][b0]=k
       else:sl[0][k]=players[b0]
   if sl is None:break
   s,l=sl;X=A[s].sum(0);Y=B[l].sum(0);v=opt
   assert abs(v-f(X*Y))<1.e-10 and len(set(s)|set(l))==p+self.k
  assert self.okay(s,l)
  return s,l,v
 def optimize0(self,s,l,steps=22):
  # Load and station exchanges. Evaluate projected forces rather than nominal, unmonitored energy.
  s=s.copy();l=l.copy();n0=len(s);ix=self.ix
  for it in range(steps):
   A=self.a[s].sum(0);P=self.proj[s].sum(0);H=1+self.h[s].sum(0)
   vals=self.B*(A-P**2/H[:,None])
   E=vals[l].sum(0);score=compare(E,self)
   best=score;pair=None
   free=np.setdiff1d(ix,np.r_[s,l]);X=self.a
   # Move a single load to a free node.
   y=compare((E+vals[free][None]-vals[l][:,None]).reshape(-1,len(self.w)),self).reshape(len(l),-1)
   y[:,~self.okL[free]]=-1.
   j,u=np.unravel_index(y.argmax(),y.shape)
   if y[j,u]>best+1.e-7:
    best=y[j,u];pair=(s,l.copy());pair[1][j]=free[u]
   # Swap a station and load, retaining the rest of the footprint.
   def field(drops,adds,load):
    h=H[load]+self.h[adds[:,None],load]-self.h[drops[:,None],load]
    v=P[load]+self.proj[adds[:,None],load]-self.proj[drops[:,None],load]
    return (A+X[adds]-X[drops])[:,None,:]-v**2/h[:,:,None]
   for j,t in enumerate(l):
    load=np.broadcast_to(l,(len(s),len(l))).copy();load[:,j]=s
    e=(field(s,np.full(len(s),t),load)*self.B[load]).sum(1)
    y=compare(e,self);y[~self.okL[s]]=-1.;u=y.argmax()
    if not self.okS[t]:continue
    if y[u]>best+1.e-7:
     best=y[u];pair=(s.copy(),l.copy());pair[0][u]=t;pair[1][j]=s[u]
   # Single-station exchange. Marginal exact energy used to shortlist; then recompute shortlisted scores.
   def any_one(ids,sgn):
    v=P[l]+sgn*self.proj[ids[:,None],l]
    h=H[l]+sgn*self.h[ids[:,None],l]
    return (((A+sgn*X[ids])[:,None,:]-v*v/h[:,:,None])*self.B[l]).sum(1)
   free=free[self.okS[free]]
   remove=any_one(s,-1);add=any_one(free,1)
   i=np.argsort(-compare(remove,self))[:8];j=np.argsort(-compare(add,self))[:8]
   y=compare((remove[i,None,:]+add[None,j,:]-E).reshape(-1,len(E)),self)
   I,R=np.unravel_index(np.argsort(-y)[:24],(len(i),len(j)));i=i[I];j=j[R]
   ee=(field(s[i],free[j],l)*self.B[l]).sum(1)
   y=compare(ee,self);a=y.argmax()
   if y[a]>best+1.e-7:
    best=y[a];pair=(s.copy(),l);pair[0][i[a]]=free[j[a]]
   if pair is None:break
   s,l=pair;assert abs(compare(self.exact0(s,l),self)-best)<1.e-7 and len(np.unique(np.r_[s,l]))==len(l)+n0
  assert self.okay(s,l)
  return s,l,it

def record(x,s,l,score,mode,n):
 v=x.valid
 assert x.okay(s,l)
 val=(v.hi[s][:,:,l].max(2)-v.lo[s][:,:,l].min(2)).max()
 assert val<=8 and v.Rmin[l].min()>-1.e-9
 def label(a):return ' '.join(map(str,x.m.nodes[a]+1))
 return dict(g=v.g,active=v.w,k=x.k,r=x.r,p=len(s),eta=x.eta,sd=x.sd,stations=label(s),loads=label(l),
    projection=score,method=mode,tries=n,min_Rz_kN=v.Rmin[l].min(),max_Rz_kN=v.Rmax[l].max(),peak_mm=v.pk[l].max(),stress_MPa=v.sn[l].max(),
    span_mm=val,available_loads=int(v.okL.sum()),available_stations=int(v.okS.sum()))

def small(w):
 v=limits(100,w);k,r=(4,16)if w==1 else(3,21)
 x=Constrained(v,k,r,.1,1.375);out=[];ls=list(combinations(x.ix[x.okL],k))
 assert len(ls)==(5 if w==1 else 1)
 for p in range(1,int(v.okS.sum())-k+1):
  score=-1;count=0
  for l0 in ls:
   l=np.array(l0);avail=np.setdiff1d(x.ix[x.okS],l)
   S0=np.array(list(combinations(avail,p)));count+=len(S0)
   for start in range(0,len(S0),128):
    s=S0[start:start+128]
    if w==1:
     H=1+x.h[s][:,:,l].sum(1)
     A=x.a[s].sum(1)
     P=x.proj[:,l][s].sum(1)
     E=((A[:,None]-P**2/H[:,:,None])*x.B[l]).sum(1);a=compare(E,x)
    else:a=np.asarray([x.rank(si,l)for si in s])
    mi=a.argmax()
    if score<a[mi]:
     score=float(a[mi]);h=s[mi];load=l
  if w==1:assert abs(compare(x.exact0(h,load),x)-score)<1.e-8
  else:assert abs(x.check(h,load)[0]-score)<1.e-7
  out.append(record(x,h,load,score,'forces'if w==1 else 'all',count))
  print('truss',w,p,round(score,6),out[-1]['stations'],out[-1]['loads'],flush=True)
 tab(K/f'B3{4 if w==1 else 5}_桁架搜索.csv',out);return out

def flat():
 tick=time.time();v=limits(45,1);x=Constrained(v,8,8,0.,1.25);out=[];log=[]
 for p in [20,24,25,26,27,28,29,30,32]:
  gen=rng(3010,p,45);search=[]
  for t in range(12):
   l=gen.choice(x.ix[x.okL],8,replace=False);s=gen.choice(np.setdiff1d(x.ix[x.okS],l),p,replace=False)
   scale=[1.,.90,1.04,1.15][t%4]
   s,l,e=x.select(gen,p,(s,l),scale,58);a=compare(x.exact0(s,l),x)
   search.append((a,s,l));log.append(record(x,s,l,a,'initial',t))
  winners=[]
  for t,(_,s,l)in enumerate(sorted(search,key=lambda y:-y[0])[:3]):
   s,l,_=x.optimize0(s,l,30);score=compare(x.exact0(s,l),x);winners.append((score,s,l))
   log.append(record(x,s,l,score,'forces',t))
  score,s,l=max(winners,key=lambda t:t[0]);x.check0(s,l)
  out.append(record(x,s,l,score,'forces',len(search)))
  print('flat',p,round(score,6),out[-1]['loads'],round(time.time()-tick,2),flush=True)
  tab(K/'B34_平板搜索.csv',out);tab(K/'B34_平板初选.csv',log)
  if score>.86:break
 return out

if __name__=='__main__':
 if 'flat'in sys.argv:flat()
 else:
  small(1);small(4)

