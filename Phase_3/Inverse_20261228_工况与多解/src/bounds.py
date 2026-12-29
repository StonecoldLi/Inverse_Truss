"""Numerical necessary conditions by model. All computations are independent of pilot labels."""
from tight import *
def hs(m):
 return [Tight(m,l,300,80,12)for l in (.047,.105,.17,.27,.42)]
def improve(a,b):
 return a if a['upper']<=b['upper']else b
def basic(m,A,B,p,H,k=4,it=70):
 return min([compute(m,A,B,p,k,method,H,it)for method in ('load','sensor')],key=lambda u:u['upper'])
def full():
 folder=R/'bounds';folder.mkdir(exist_ok=True)
 old=rows(T/'envelope.csv')
 for g in anchors+[i for i in allg if i not in anchors]:
  ts=time.perf_counter();m=stage(g);n=len(m.nodes);p=folder/f'G{g}.csv'
  if p.exists():continue
  H=hs(m)
  out=[];known={}
  for x in [r for r in old if int(r['g'])==g]:
   a=x['axes'];P=float(x['P']);sig=float(x['sigma']);k=int(x['k'])
   ix=dict(g=g,family=fam(g),P=P,sigma=sig,axes=a,n=n,k=k,r=4)
   fast=float(x['upper'])
   best=dict(upper=fast,lam=float(x['lam']),mode='A0',iteration=int(x['iteration']))
   if fast>=.76 or g in anchors:
    ID=(a,P/sig,0 if P<=m.limit.min() else P)
    if ID not in known:
     A,B=inputs(m,P,sig,4,a)
     U=B*A.sum(0)
     # The same U for loads all below their screen and identical P/sigma.
     known[ID]=min([dict(**loadonly(U,k,h,110),lam=h.lam,mode='A2')for h in H],key=lambda z:z['upper'])
    best=improve(best,known[ID])
   out.append(dict(**ix,A0=fast,**best,excluded=int(best['upper']<.8)))
  tab(p,out)
  print(g,'excluded',sum(x['excluded']for x in out),'of',len(out),'sec',round(time.perf_counter()-ts,1),flush=True)
 tab(T/'envelope_refined.csv',[r for g in allg for r in rows(folder/f'G{g}.csv')])
def bycount():
 # All structures: inexpensive screen even with a large number of stations.
 folder=R/'count';folder.mkdir(exist_ok=True)
 allrows=rows(T/'envelope_refined.csv')
 for g in allg:
  t=time.perf_counter();m=stage(g);n=len(m.nodes);f=folder/f'G{g}.csv';out=[]
  if f.exists():continue
  H=[Power(m,l,240,64,16) for l in (.063,.142,.235,.38)]
  for r in allrows:
   if int(r['g'])!=g or r['excluded']=='1' or r['axes']!='XYZ':continue
   P=float(r['P']);sd=float(r['sigma'])
   if (P,sd)not in [(10.,1.25),(10.,5.),(50.,1.25),(50.,5.),(80.,1.25)]:continue
   A,B=inputs(m,P,sd,4)
   lo=0;hi=n;v=topv(4,B)
   while hi-lo>1:
    p=(hi+lo)//2
    h1=compute(m,A,B,p,4,'load',H,28)
    h2=min([dict(**loadonly(v*A,p,h,28),mode='sensor',lam=h.lam)for h in H],key=lambda x:x['upper'])
    h=improve(h1,h2)
    out.append(dict(g=g,P=P,sigma=sd,axes='XYZ',k=4,r=4,p=p,n=n,**h,excluded=int(h['upper']<.8)))
    if h['upper']<.8:lo=p
    else:hi=p
  if out:tab(f,out)
  print(g,len(out),'sec',round(time.perf_counter()-t,1))
 tab(T/'counts_all.csv',[r for f in folder.glob('G*.csv') for r in rows(f)])
if __name__=='__main__':
 for s in sys.argv[1:]:{'full':full,'count':bycount}[s]()

