"""B22 placement search. Project static nuisance terms, then account for the individual forces and time trend."""
from strata_pilot import *
from itertools import combinations,permutations
def prober():
 m=model(100);n=17;assert len(m.nodes)==17
 norm=np.array([1/6,1/12,1/57])
 W=np.array([m.role==k for k in ROLE]).T*norm
 assert np.allclose(W.sum(0),1)
 # The 8 healthy-for-current conditions are tied to a single station menu.
 # Same state physics as setting(), ordered exactly as in its matrix.
 tmp=layout([6,9,11],[4,5,8,10,12,13,16,17]);z=station(tmp)
 sup=np.zeros((len(m.fixed),6));sup[z.iz,np.arange(4)+2]=1.e-6
 U,_=direct(m,np.zeros((len(m.free),6)),thermal=np.pad(z.temp,((0,0),(0,4))),support=sup)
 u,N=direct(m,forces(m,np.arange(n),9.95))
 static=U[m.xyz]*z.tau[None,None,8:14]/z.delta
 V=m.V[m.xyz]/z.delta
 ls=np.array(list(combinations(range(n),8)))
 masks=2**np.arange(n)
 lookup=np.full(2**n,-1,int);lookup[masks[ls].sum(1)]=np.arange(len(ls))
 return NS(**locals())
def fast(O,p):
 n=O.n;N=O.N.T;ls=O.ls
 ax=np.arange(17);ss=np.array(list(combinations(ax,p)))
 rest=np.array([np.delete(ax,s) for s in ss]);ix=np.array(list(combinations(range(n-p),8)))
 # Exact projection of static T, G and all four support terms. Force/trend corrections follow only on shortlist.
 v=O.V[ss].reshape(len(ss),3*p,-1);B=O.static[ss].reshape(len(ss),3*p,-1)
 X=np.swapaxes(B,1,2)@v
 h=np.sum(X*np.linalg.solve(np.eye(6)+8*(np.swapaxes(B,1,2)@B),X),1)
 a=np.sum(v**2,1);b=(N[ls]**2).sum(1);g=N[ls].sum(1)**2
 c=.125/(1.-.125*O.m.rho);stats=[];cnt=0
 shift=np.array([2.42,2.62,3.12])[np.argmax(O.W,1)]
 for j,s in enumerate(ss):
  ids=O.lookup[O.masks[rest[j,ix]].sum(1)]
  assert ids.min()>=0
  e=a[j]*b[ids]-h[j]*g[ids]
  assert e.min()>-1.e-6
  f=ndtr(c*np.sqrt(np.maximum(0,e))-shift)@O.W
  for u,col in enumerate((f.min(1),f[:,2]-.5*np.maximum(.835-f[:,:2],0).sum(1))):
   k=col.argmax();L=ls[ids[k]]
   stats.append(dict(p=p,fn=u,static=col[k],a=f[k,0],b=f[k,1],c=f[k,2],sites=' '.join(map(str,O.m.nodes[s]+1)),loads=' '.join(map(str,O.m.nodes[L]+1))))
  cnt+=len(ids)
 assert cnt==math.comb(n,p)*math.comb(n-p,8)
 return stats
def exact(O,d,pi,x0):
 z=station(d)
 A=np.vstack([z.A*z.tau,np.eye(15)]);C=np.pad(z.T0.T,((0,15),(0,0)))
 U=np.linalg.qr(A[:,:14])[0]
 B=np.zeros((len(A),8))
 for j in range(8):
  ids=slice(j*z.h,(j+1)*z.h);B[ids,j]=A[ids,8]
 W=B-U@(U.T@B);V=C-U@(U.T@C)
 assert abs(A[:-1,-1]-B[:-1]@x0[0]).max()<1.e-7
 base=(V**2).sum(0);G=W.T@V;H=W.T@W
 c=np.array([.10625,.11875,.13125,.14375])[:,None];c=c/(1.-c*O.m.rho)
 shift=np.array([2.42,2.62,3.12])[np.argmax(O.W,1)]
 sig=np.sqrt(np.maximum(1.e-22,base))
 powers=ndtr(sig*c-shift).mean(0)@O.W
 priority=np.exp(-25*(powers-powers.min()));priority/=priority.sum()
 deriv=(np.exp(-.5*(sig*c-shift)**2)*c/(2*sig*math.sqrt(2*math.pi))).mean(0)*(O.W@priority)
 R0=(G*deriv)@G.T
 penalty=(x0*(x0@R0)).sum(1)/(1.+(x0*(x0@H)).sum(1))
 choose=np.unique(np.r_[0,np.argpartition(penalty,160)[:160]])
 t=x0[choose];e=base-(t@G)**2/(1.+(t*(t@H)).sum(1))[:,None]
 Q=np.linalg.qr(A)[0];v=C-Q@(Q.T@C)
 err=np.max(abs(e[0]-(v*v).sum(0)));assert err<2.e-7
 f=ndtr(c[None,:,:]*np.sqrt(np.maximum(0,e))[:,None,:]-shift).mean(1)@O.W
 metric=f.min(1)+.20*f[:,2]+.05*f.mean(1)
 k=metric.argmax();loads=np.array(d['load_nodes1'])[pi[choose[k]]]
 return dict(p=d['p'],sites=' '.join(map(str,d['stations1'])),loads=' '.join(map(str,loads)),before=metric[0],after=metric[k],
             u=f[k,0],l=f[k,1],w=f[k,2],error=err)
def order():
 st=time.time();O=prober();r=[];out=[];a=[]
 pi=np.array(list(permutations(range(8))));pi=pi[pi[:,0]<pi[:,-1]]
 x0=np.linspace(-1.,1.,8)[np.argsort(pi,axis=1)]
 other=rows(K/'B22_名义预选.csv')
 for p in [4,3,5,6]:
  trial=fast(O,p);cand=[]
  for fn in [0,1]:
   cand+=sorted([u for u in trial if u['fn']==fn],key=lambda x:-x['static'])[:24]
   cand+=[x for x in other if int(x['objective'])==fn and int(x['p'])==p][:6]
  tested=set();rec=[]
  for x in cand:
   k=x['sites'],x['loads']
   if k in tested:continue
   tested.add(k);u=exact(O,aslay(x),pi,x0)
   rec.append(u)
   if 'fn' in x:r.append(x)
  sorted0=sorted(rec,key=lambda x:-x['after']);out.extend(sorted0)
  print('projection',len(rec),sorted0[0],round(time.time()-st,2),flush=True)
  tab(K/'B22_静态预选.csv',r)
  tab(K/'B22_载序预选.csv',out)
  for row in sorted0[:7]:
   for item in orderpilot(aslay(row)):
    a.append(item)
  tab(K/'B22_载序预试.csv',a)
  print('trial',p,sorted([v for v in a if v['p']==p],key=lambda x:-x['lo'])[0],round(time.time()-st,2),flush=True)
def orderpilot(d):
 z=station(d);base=Reduced(z);out=[];pop=2492;n=22000;m=60000
 a=simulate(z,dict(n2=m,pop=pop),'clean',2)
 a.d=.10+(a.d-.10)/3
 for prior in ((1/3,1/3,1/3),(.15,.24,.61)):
  base.lw=tt(np.log(weights(z,prior)))
  _,h=ranked(z,base,pop,n,'clean',0)
  val=np.quantile(h['score'],.956,method='higher')
  r=cat([base.solve(y,b) for y,b in obs(z,a,pop,2,4096)])
  hit=(r['score']>val)&(r['pre']==a.i[:,None]+1).any(1)
  rates=[np.mean(hit[z.M.role[a.i]==role])for role in ROLE]
  out.append(dict(p=d['p'],sites=' '.join(map(str,d['stations1'])),loads=' '.join(map(str,d['load_nodes1'])),prior=' '.join(map(str,prior)),
       pop=pop,ncal=n,nD=m,lo=min(rates),threshold=val,upper_chord=rates[0],lower_chord=rates[1],web=rates[2]))
 return out
if __name__=='__main__':order()
