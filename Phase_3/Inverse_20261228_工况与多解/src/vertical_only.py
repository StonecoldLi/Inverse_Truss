"""G100. Five and six vertical-only measurements under strict load/sensor separation."""
from channel_screen import menu,grids,table1,spec,run
from core import *
import itertools
def search(m,axes,A,B,L0,p):
 gg=grids(m);tables=[table1(t)for t in gg]
 ss=np.array(list(itertools.combinations(axes,p)))
 X=1<<np.arange(17)
 sites=X[ss//3].sum(1);loads=X[L0].sum(1)
 V=B[L0].sum(1);ii=np.arange(75);total=0;left=0;maximum=0.;opt=[]
 for j,v in enumerate(A[ss].sum(1)):
  ix=np.flatnonzero((loads&sites[j])==0)
  total+=len(ix)
  D=np.sqrt(v[None,:]*V[ix])
  k=np.minimum(520,np.floor(40*D+1.e-9)).astype('i')
  b=tables[0][ii,k].sum(1)+.15*gg[0].lam+1.e-7
  h=np.flatnonzero(b>=.8-1.e-8)
  for trial,t in zip(gg[1:],tables[1:]):
   if not len(h):break
   b[h]=np.minimum(b[h],t[ii,k[h]].sum(1)+.15*trial.lam+1.e-7)
   h=h[b[h]>=.8-1.e-8]
  left+=len(h);maximum=max(maximum,b.max())
  if not len(h):continue
  w=ndtr(D[h]/(1-.175*m.rho)-2.95)@m.w
  for l in np.unique([w.argmax(),b[h].argmax()]):opt.append([j,ix[h[l]],w[l],b[h[l]]])
 assert total==math.comb(17,p)*math.comb(17-p,4)
 summary=dict(p=p,total=total,remaining=left,upper=maximum)
 print(summary,flush=True)
 if not left:return summary,None
 seq=np.asarray(opt)
 ids=np.unique(np.r_[np.argsort(-seq[:,2])[:60],np.argsort(-seq[:,3])[:60]])
 records=[]
 for n,s,count in [(3000,21,12),(24000,22,3),(120000,23,1)]:
  data=[]
  for i in ids:
   a=ss[int(seq[i,0])];b=L0[int(seq[i,1])]
   t=run(m,a,b,n,s)
   data.append(dict(index=int(i),score=t[1],rate96=t[0],any=t[2],s=(a//3).tolist(),l=b.tolist(),n=n,pop=s))
  records+=data
  best=sorted(data,key=lambda x:-x['score'])[:count];ids=[x['index']for x in best]
  print(p,n,best[0],flush=True)
 (R/'channels').mkdir(exist_ok=True,parents=True)
 dum(R/f'channels/Zsep{p}.json',records)
 return summary,best[0]
def lock():
 m,axes,A,B,L0=menu('Z');items=[];q=[]
 for p in (5,6):
  a,x=search(m,axes,A,B,L0,p);items.append(a)
  if x is None:continue
  d=fixed_input(m,np.array(x['s']),np.array(x['l']),10.,'分向')
  assert len(set(d['load_nodes1'])&set(d['stations1']))==0
  v=dict(**d,channel_nodes1=d['stations1'],channel_axes=['Z']*p,sigma=1.25,r=4,k=4,p=p,n=17,scalar_reads=p*32)
  q.append(dict(**v,key=f'A12_Z{p}',origin='Z_disjoint'))
 tab(T/'A12_upper.csv',items)
 plan=dict(pop=168,ncal=500000,nH=500000,nD=500000,quantile=.953,M=4,designs=q,plan=digest(L/'A12.md'))
 f=L/'A12.json'
 if not f.exists():dum(f,plan)
 else:assert J(f)==plan
 print('locked',len(q),digest(f))
if __name__=='__main__':
 if not (L/'A12.json').exists() or '--search'in sys.argv:lock()
 if '--only'not in sys.argv:
  from channel_trial import main
  main('A12')

