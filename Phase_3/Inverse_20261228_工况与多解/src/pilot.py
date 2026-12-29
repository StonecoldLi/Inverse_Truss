from core import *
from design import *
from score import Solver,cut96,test,cat,dev
from sample import *
from scipy.spatial.distance import cdist
def simulate(des,s,l,n,pop=11):
 m=des.m;g=int(m.g)
 TT=fullT(m,s,l,des.P,des.axes,des.sd,des.r)
 assert np.max(abs((TT**2).sum(1)*(.175/(1-.175*m.rho))**2-des.energy(s,l)*numc(m)))<1e-5
 b=batchsize(TT);solver=Solver(TT,m.rho,m.w)
 j,d=truth(m,n,pop,g)
 health=cat([solver.solve(y) for y in observe(TT,m.rho,n,None,None,[pop,g,0],b)])
 dam=cat([solver.solve(y) for y in observe(TT,m.rho,n,j,d,[pop,g,1],b)])
 u=cut96(health['score']);a,h,r=test(dam,u,j)
 return dict(pilot=n,pop=pop,threshold=u,r3=h.mean(),first=r.mean(),alarm=a.mean(),objective=objective(des.energy(s,l),m.w))
def trial(g):
 m=stage(g)
 for P,sig,axes in [(50,1.25,'XYZ'),(10,1.25,'XYZ'),(10,5.,'XYZ')][:1 if g in [34,54]else 3]:
  t=time.perf_counter();z=Design(m,P,sig,axes);l=z.loads();s=z.stations(l)
  n=2048
  stats=[]
  for p in ([len(s)]if g in (34,54)else np.unique([1,2,4,8,len(s)//4,len(s)//2,len(s)])):
   u=simulate(z,s[:p],l,n);stats.append((int(p),round(float(u['r3']),3)))
  print(g,P,sig,stats,round(time.perf_counter()-t,2))
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='trial':
 print(dev)
 for g in anchors+[34,54]:trial(g)


def proxy(z,s,l):
 # Proxy for setting initial station count, not an acceptance criterion.
 x=z.A[s]*z.B[l].sum(0)
 e=np.sqrt(np.maximum(0,np.cumsum(x,0)*numc(z.m)))
 h=np.sqrt(max(1,2*np.log(z.h/.12)))-.42
 return ndtr(e-h)@z.w
def stem(P,sig,axes,g,k=4,r=4):
 return f"G{g}_P{P:g}_s{sig:g}_{axes}_k{k}_r{r}"
def matches(old,cand):
 return (sorted(old['stations1'])==sorted(cand['stations1']) and sorted(old['load_nodes1'])==sorted(cand['load_nodes1']))
def design_case(m,P,sig,axes,k=4,r=4):
 g=int(m.g);t0=time.perf_counter();z=Design(m,P,sig,axes,r,k)
 tag=stem(P,sig,axes,g,k,r);n=z.n;big=n>300;small=n<60
 file=R/'pilot'/(tag+'.json')
 if file.exists():
  print(tag,'saved');return
 pool=[];cache={};fine=8192 if big else 12288
 def add(s,l,ns=3072,pop=11,origin='greedy'):
  name=tuple(sorted(l)),tuple(sorted(s)),ns,pop
  if name in cache:return cache[name]
  s=np.sort(s);l=np.sort(l)
  row=dict(**z.asdict(s,l),origin=origin,**simulate(z,s,l,ns,pop))
  pool.append(row);cache[name]=row
  return row
 def best(x):return max(x,key=lambda row:(row['r3'],row['first'],row['objective']))
 def ref(row):return indices(m,row)
 def refine(row):
  s,l=ref(row);return add(s,l,fine,12,'refine')
 loads=z.starts()
 if g in anchors or small:
  geo=spread(m,k);loads+=[geo,z.loads(start=geo)]
  for j in range(5 if small else 2):
   o=rng(600,g,j).choice(n,size=k,replace=False)
   loads.append(z.loads(start=o))
 order={}
 for l in loads:
  key=tuple(sorted(l))
  if key in order:continue
  s=z.stations(np.array(key));order[key]=s
  curve=proxy(z,s,np.array(key))
  p0=min(n,1+int(np.searchsorted(curve,.842)))
  add(s[:p0],np.array(key))
  if p0<n and p0>1:add(s[:max(1,round(p0*.77))],np.array(key))
 qualifying=[v for v in pool if v['r3']>=.822]
 if qualifying:
  p0=min(v['p']for v in qualifying)
  win=best([v for v in qualifying if v['p']==p0])
 else:win=best(pool);p0=win['p']
 # Small cases allow comparing additional starts. Recompute all at the same budget.
 def probe(p):
  cands=[add(s[:p],np.array(l))for l,s in order.items()]
  return best(cands)
 if not qualifying and p0==n and win['r3']<.81:
  # Full-layout health/damage test to be kept for a failed search.
  full=best([refine(x) for x in sorted([i for i in pool if i['p']==n],key=lambda u:-u['r3'])[:2]])
 else:
  # Try alternating the two sets at the provisional budget.
  extra=[ref(v)[1] for v in sorted(pool,key=lambda a:abs(a['r3']-.83))[:1 if big else 3]]
  for l in extra:
   if p0!=n:
    s,ll=z.improve(l,p0,it=1 if big else 2,stat=2 if big else 5)
    add(s,ll,origin='alternate')
    a=tuple(sorted(ll))
    if a not in order:order[a]=z.stations(np.array(a))
  full=None
 def choose(p):
  p=int(p)
  if big:
   s0,l0=ref(win)
   q=add(order[tuple(sorted(l0))][:p],l0)
   if q['r3']<.855 and q['r3']>=.78:
    other=sorted([(a,b)for a,b in order.items() if a!=tuple(sorted(l0))],key=lambda a:-objective(z.energy(a[1][:p],np.array(a[0])),z.w))
    if other:q=best([q,add(other[0][1][:p],np.array(other[0][0]))])
  else:q=probe(p)
  return best([v for v in pool if v['p']==p and v['pop']==11])
 if full is None or full['r3']>=.819:
  low=0;high=n+1;p=p0
  while high-low>max(1,n//65):
   q=choose(p)
   if q['r3']>=.824:high=p
   else:low=p
   p=(high+low)//2
   if p==0:break
  # New population, sequentially check near frontier.
  p=min(n,high);step=max(1,n//65);low2=0;high2=n+1
  for a in range(7):
   q=choose(p)
   if not big:
    s,l=ref(q)
    for scale in ([1.,.25,3.] if g in anchors else [1.]):
     if p<n:
      ss,ll=z.improve(l,p,scale,2,4)
      q=best([q,add(ss,ll,origin='frontier')])
   val=refine(q)
   if val['r3']>=.818:
    high2=p;p=max(low2+1,high2-step)
   else:
    low2=p;p=min(high2-1,low2+step)
   if high2-low2<=1:break
   if high2<=n and low2>0:p=(high2+low2)//2
   elif a>1:step*=2
   if not 1<=p<=n:break
  good=[v for v in pool if v['pop']==12 and v['r3']>=.818]
  if good:main=best([v for v in good if v['p']==min(q['p'] for q in good)])
  else:
   top=best([v for v in pool if v['pop']==12])
   main=top if top['r3']>=.81 else refine(probe(n))
 else:main=full
 adj=None
 if main['p']>1 and (main['r3']>=.79 or g in anchors):
  p=main['p']-1
  # Use alternate load if its pilot is better at p-1.
  v=choose(p)
  s,l=ref(main)
  if not big:
   s=z.stations(l,p,nswap=3);v=best([v,add(s,l,origin='adjacent')])
  adj=refine(v)
 record=dict(tag=tag,main=main,adj=adj,trials=pool)
 dum(file,record)
 print(tag,'n',n,'probes',len(pool),'best',main['p'],round(main['r3'],3),'adj',round(adj['r3'],3) if adj else None,'sec',round(time.perf_counter()-t0,2),flush=True)

def menu():
 return [z for z in rows(T/'envelope.csv') if z['excluded']=='0' and (z['axes']=='XYZ' or int(z['g'])in anchors)
 and (float(z['P']),float(z['sigma'])) in [(10,1.25),(10,5.),(50,1.25),(50,5.),(80,1.25)]]
if __name__=='__main__' and sys.argv[1]!='trial':
 (R/'pilot').mkdir(exist_ok=True)
 gs=anchors+[g for g in allg if g not in anchors]
 for g in gs:
  if sys.argv[1]=='small' and g not in anchors:continue
  if sys.argv[1]=='large' and g in anchors:continue
  m=stage(g)
  for z in menu():
   if int(z['g'])==g:design_case(m,float(z['P']),float(z['sigma']),z['axes'])
  del m

