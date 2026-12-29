"""Six-scenario comparison with 16 positions. Pilot and holdout streams do not overlap."""
from limit_test import run
from nested import *
from more_loads import kit
def make(g,base,n,r,eta):
 m,s,l,*_=parse(base);z=kit(g,r,eta)
 assert len(l)==16 and n<=len(s)
 v=z.asdict(s[:n],l)
 return dict(noise_width=3*len(s),eta=eta,frame_sd=1.25,**v)
def pilot(d,n=2500,pop=2112):
 z=setting(d);z.noise_width=d['noise_width']
 f=Reduced(z);p=dict(n0=n,n2=n,pop=pop);q=['clean','drift']
 t=max(cut96(evaluate(z,f,p,sc,0)['score'])for sc in q)
 a=[]
 for sc in q:
  y=evaluate(z,f,p,sc,2);i=cases(z,n,pop,sc,2).i
  a.append(float(np.mean((y['score']>t)&(y['pre']==i[:,None]+1).any(1))))
 return min(a)
def probe(g):
 base=J(R/f'sixteen/g{g}.json')['d'];s0={25:65,35:29,45:22}[g]
 out=[];N=base['p'];start=time.perf_counter()
 for eta in [0.,.1]:
  a={}
  def test(p):
   if p not in a:
    a[p]=pilot(make(g,base,p,4,eta))
    print('G',g,eta,p,round(a[p],5),round(time.perf_counter()-start,1),flush=True)
   return a[p]
  test(s0)
  h=N;lo=0
  if test(h)>=.82:
   while h-lo>1:
    mi=(h+lo)//2
    if test(mi)>=.82:h=mi
    else:lo=mi
  sel=set([s0,h,max(1,int(round(h*.94)))])
  if eta>0. or h>N*.92:sel.add(N)
  for j in sorted(sel):out.append(make(g,base,j,4,eta))
  if h==N and test(h)<.82:
   out.append(make(g,base,s0,8,eta));out.append(make(g,base,N,8,eta))
  dum(R/f'sixteen/probe_{g}_{eta}.json',a)
 return out
def one():
 all0=J(R/'sixteen/g100.json')
 a=sorted(all0,key=lambda x:-x['obj'])[:14]
 for ob in a:
  ob['score']=pilot(make(100,ob['d'],1,8,0.),4800,2110)
 for ob in sorted(a,key=lambda x:-x['score'])[:4]:
  ob['later']=pilot(make(100,ob['d'],1,8,0.),16000,2111)
 b=max(a,key=lambda x:x.get('later',0))
 print('chosen',b['station1'],b['order'],b['later'],flush=True)
 v=[];base=b['d']
 for eta in [0.,.1]:
  count=[4,6,8,10,12,16]if not eta else [4,8,12,16,24,32,64]
  scores=[]
  for r in count:
   d=make(100,base,1,r,eta);v.append(d)
   scores.append(pilot(d,6500,2115))
  print('probe',eta,scores,flush=True)
  k=next((j for j,q in enumerate(scores)if q>=.81),None)
  if k and count[k]-count[k-1]>=2:
   v.append(make(100,base,1,(count[k]+count[k-1])//2,eta))
 dum(R/'sixteen/probe_100.json',a)
 return v
def lock():
 out=[]
 for g in anchors:
  file=R/f'sixteen/selected_{g}.json'
  if not file.exists():dum(file,one()if g==100 else probe(g))
  for q in J(file):out.append(dict(key=f'B9_{len(out)+1:03}',**q))
 assert all(d['k']==16 and not set(d['load_nodes1'])&set(d['stations1'])for d in out)
 cfg=dict(pop=2120,n0=50000,n1=40000,n2=60000,M=len(out)*12,qt=.96,main='track',ties=1.e-8,designs=out,protocol=digest(L/'B9.md'))
 f=L/'B9.json'
 if not f.exists():dum(f,cfg)
 else:assert J(f)==cfg
 print('Locked layouts',len(out),digest(f),flush=True)
if __name__=='__main__':
 if not (L/'B9.json').exists()or '--probe'in sys.argv:lock()
 if '--only'not in sys.argv:
  assert digest(L/'B9.md')==J(L/'B9.json')['protocol']
  run('B9','truss'if '--truss'in sys.argv else'grids'if '--grids'in sys.argv else None)

