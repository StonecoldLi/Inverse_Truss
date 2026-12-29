"""Independent dense calculations for the contact-restricted G100 menu.
Includes all station/load subsets at each size, a second quadrature grid calculation,
a direct latent-variable Jacobian reconstruction, and binomial and entropy checks.
"""
from core import *
from grid_verify_bound import base,tabulate
from itertools import combinations
from scipy.stats import binom
from scipy.special import rel_entr

def clean():
 m=base(100)
 nodes=m.m.free[m.m.free%3==2]//3+1
 # Each entry uses a separate table assembled with 33 bisections and no upper-envelope solver.
 weights=m.w;labels=np.rint(1/(weights*3)).astype(int)
 rho=np.ceil(m.rho*32).astype(int);grid=512
 prices=np.array([.05,.085,.115,.165,.22,.32,.45,.60])
 tables=[np.stack([tabulate(int(a),int(b),v,grid,96,32) for a,b in zip(rho,labels)])*weights[:,None] for v in prices]
 out=[]
 for y in rows(T/'受压桁架_必要站数.csv'):
  w=int(y['active']);p=int(y['p']);k=int(y['k']);r=int(y['r'])
  pool=[6,9,12,15,18]if w==1 else [9,12,15]
  sd=1.375e-6*math.sqrt(2*(.1+.90/r));highest=-1.;count=remain=0
  for z in combinations(np.searchsorted(nodes,pool),k):
   S=np.asarray(list(combinations(np.setdiff1d(np.arange(len(nodes)),z),p)))
   signal2=m.C[list(z)].sum(0)*m.R[S].sum(1)
   pos=np.minimum(grid,np.floor(np.sqrt(signal2*(1.+1.e-9))*(.175*grid/(13.*sd)))).astype(int)
   v=np.stack([t[np.arange(75),pos].sum(1)+.15*fee for fee,t in zip(prices,tables)]).min(0)+1.e-7
   count+=len(S);remain+=np.count_nonzero(v>=.8);highest=max(highest,min(1.,v.max()))
  assert count==int(y['n'])and int(y['excluded'])==int(remain==0) and remain==int(y['left'])
  # Main table uses a slightly wider root bracket.
  assert abs(highest-float(y['upper']))<2.e-5,(w,p,highest,y['upper'])
  out.append(dict(active=w,k=k,r=r,p=p,n=count,left=remain,upper=highest,abs_difference=abs(highest-float(y['upper']))))
 print('clean',len(out),max(v['abs_difference']for v in out),flush=True)
 tab(K/'受压桁架_无扰排除复算.csv',out)

def model2():
 m=base_model(100);nr=len(m.c);nd=m.x.size
 B=np.zeros((nr,nd));k=np.zeros(nr)
 for i,(u,v)in enumerate(m.c):
  x=m.x[v]-m.x[u];ell=np.linalg.norm(x)
  B[i,3*u:3*u+3]=-x/ell;B[i,3*v:3*v+3]=x/ell;k[i]=m.E[i]*m.A[i]/ell
 nz=[h for h in range(2,nd,3) if h not in m.free]
 A=B[:,m.free];D=B[:,nz]*1.e-6;F=np.zeros((len(m.free),3))
 for t,v in enumerate([9,12,15]):F[np.where(m.free==3*v-1)[0][0],t]=-9950.
 V=np.linalg.solve((A.T*k)@A,A.T);U=np.linalg.solve((A.T*k)@A,np.c_[F,-(A.T*k)@D])
 N=(A@U+np.pad(D,((0,0),(3,0))))*k[:,None]
 return NS(free=m.free,rho=(V.T*A).sum(1)*k,V=V,U=U,N=N,w=weight(m.role))

def check_draws():
 from contact_shift import sample,pack
 m=model2();m0=model(100);results=[];g=rng(3080);count=0
 for p in (3,4):
  candidates=list(combinations(np.setdiff1d(m0.nodes+1,[9,12,15]),p))
  for j0 in [0,len(candidates)//4,len(candidates)//2,len(candidates)-1]:
   stations=np.array(candidates[j0]);s=np.searchsorted(m0.nodes+1,stations);l=np.searchsorted(m0.nodes+1,[9,12,15]);b=pack(m0,s,l)
   gain=1.e6/1.375/math.sqrt(2*(.1+.90/21))
   h=np.searchsorted(m.free,(3*stations[:,None]+np.arange(-3,0)).ravel())
   A=np.vstack([np.tile(m.U[h,3:]*gain,(3,1)),np.eye(4)*.5])
   assert np.max(abs(A-b.A))<1.e-7
   P=np.linalg.pinv(A)
   n=48;y=g.uniform(20,100,(n,4))*g.choice([-1,1],(n,4));e=g.normal(size=(n,9*p+4));f=g.random(n)
   src=sample(b,y,e,f,4);val=np.zeros_like(src)
   mindet=1.;err=0.
   for i in range(75):
    q=m.V[h,i]*gain
    t=np.r_[np.kron(m.N[i,:3],q),np.zeros(4)]
    J=np.vstack([np.outer(np.tile(q,3),m.N[i,3:]),np.zeros((4,4))])
    for j in range(4):
     d=.10+.15*(j+f)/4;c=d/(1.-m.rho[i]*d)
     # Explicit 4x4 matrix inverse instead of a rank-one identity.
     mat=np.eye(4)[None]+c[:,None,None]*(P@J)
     det=np.linalg.det(mat);mindet=min(mindet,det.min())
     v=np.linalg.solve(mat,(y-np.outer(c,P@t))[:,:,None])[:,:,0]
     resid=(v-y)@A.T+(t+v@J.T)*c[:,None]
     use=(np.min(abs(v),axis=1)>20.+1.e-10)&(np.max(abs(v),axis=1)<100.-1.e-10)
     ll=np.sum(resid*(e-.5*resid),1)
     val[:,i]+=np.where(use,np.exp(np.minimum(20.,ll-1.e-9))/det,0.)*m.w[i]/4
   err=float(np.max(abs(src-val)/np.maximum(1.,abs(val))))
   def obj(z):
    v=np.sort(z,axis=1)
    return np.minimum(1.,np.minimum(v.sum(1),v[:,:-3].sum(1)+.5))
   err2=np.max(abs(obj(src)-obj(val)))
   assert mindet>.9 and err<1.e-7 and err2<1.e-7
   results.append(dict(p=p,index0=j0,n=n,member_integrands=n*75*4,min_jacobian=mindet,rel_error=err,absolute_clipped_error=err2))
 tab(K/'受压桁架_变换复算.csv',results)
 print('direct',len(results),max(t['absolute_clipped_error']for t in results),flush=True)

def recalc():
 h=rows(K/'受压桁架_支座功效逐轮.csv');u=rows(K/'受压桁架_支座功效上界.csv');v=rows(T/'受压桁架_支座功效.csv')
 assert len(u)==1365 and len({(r['p'],r['stations'])for r in u})==1365
 delta=.005/(1365*4);est=[];least={}
 for i in h:
  m=float(i['mean']);l=float(i['lower']);n=int(i['n']);r=int(i['round'])
  assert n==16384*4**(r-1) and int(i['pop'])==3059+r and abs(float(i['delta'])-delta)<1.e-16
  diff=abs(n*(rel_entr(m,l)+rel_entr(1-m,1-l))+math.log(delta))
  assert m>l>0 and diff<1.e-6
  q=1.0250001-l
  assert abs(q-float(i['upper']))<1.e-12 and int(i['excluded'])==int(q<.7999999)
  key=i['p'],i['id0']
  least[key]=min(least.get(key,2.),q);est.append(diff)
 for x in u:assert abs(float(x['upper'])-least[x['p'],x['id0']])<1.e-12
 for r in v:
  g=[x for x in h if x['round']==r['round']and x['p']==r['p']]
  assert len(g)==int(r['tested'])and sum(int(x['excluded'])for x in g)==int(r['excluded'])
 for p in ('3','4'):
  best=[a for a in u if a['p']==p];rr=[a for a in v if a['p']==p][-1]
  assert sum(1-int(a['excluded'])for a in best)==int(rr['left'])
  assert max(float(a['upper'])for a in best)==float(rr['upper'])
 assert len(rows(T/'受压桁架_同步区间.csv'))==105
 checks=[]
 for y in rows(T/'受压桁架_同步区间.csv'):
  q=[]
  for t,a in [('H','false'),('D','hits')]:
   count=int(y[a]);n=int(y['n'+t]);lo=float(y['lo'+t]);hi=float(y['hi'+t])
   tail=.045/420;err=max(abs(binom.sf(count-1,n,lo)-tail),abs(binom.cdf(count,n,hi)-tail))
   assert err<1.e-9
   q.append(dict(key=y['key'],scenario=y['scenario'],type=t,count=count,n=n,tail=tail,max_tail_error=err))
  checks+=q
  assert int(y['passed'])==int(float(y['hiH'])<=.05 and float(y['loD'])>=.8)
 tab(K/'受压桁架_区间同步复算.csv',checks)
 tab(K/'受压桁架_支座概率核对.csv',[dict(scans=len(h),unique=len(u),alpha=delta,kl_error=max(est),intervals=len(checks),tail_error=max(w['max_tail_error']for w in checks))])
 print(len(h),len(u),max(est),len(checks),flush=True)
if __name__=='__main__':
 clean();check_draws()
 if '--partial'not in sys.argv:recalc()
