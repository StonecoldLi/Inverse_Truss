"""Necessary bounds for any chosen collection of scalar coordinates in G100."""
from tight import *
def menu(kind):
 m=stage(100);ids=m.xyz.ravel()
 channels=np.arange(len(ids))if kind=='mixed'else np.arange(2,len(ids),3)
 loads=np.asarray(list(itertools.combinations(range(17),4)))
 A=(m.V[ids]*(.175e6/1.25)*math.sqrt(2.))**2
 B=(m.N1*cap(m,10.)[:,None])**2
 assert np.allclose(A[2::3],inputs(m,10.,1.25,4,'Z')[0])
 return m,channels,A,B,loads
def grids(m):
 return [Tight(m,c,520,112,24)for c in [.15,.094,.23,.053,.35,.5,.026,.68]]
def table1(g):
 y=np.full((75,521),np.nan)
 for ix,b in g.tab:y[ix]=b
 assert np.isfinite(y).all()
 return y
def run(kind,p):
 m,axes,A,B,L0=menu(kind);t0=time.perf_counter()
 ss=np.asarray(list(itertools.combinations(axes,p)),int);b2=B[L0].sum(1);u=A[ss].sum(1)
 print(kind,p,len(ss),len(L0),'start',flush=True)
 gg=grids(m);tables=[table1(t)for t in gg]
 r=R/'channels';r.mkdir(exist_ok=True)
 items=[];maximum=0.;good=0;best=None;probes=[];counts=0;first_max=0
 ii=np.arange(75)
 for k,w in enumerate(u):
  raw=b2*w[None,:];d=np.sqrt(raw)
  j=np.minimum(520,np.floor(d*(520/13))).astype('i')
  upper=tables[0][ii,j].sum(1)+.15*gg[0].lam+1.e-7
  first_max=max(first_max,upper.max())
  if k%150==0:assert np.max(abs(np.minimum(upper,1.)-gg[0].bound(raw)))<1.e-12
  # Layouts already below target need no additional multipliers. Retain an overall valid maximum.
  a=np.flatnonzero(upper>=.798);counts+=len(a)
  for g,h in zip(gg[1:],tables[1:]):
   if not len(a):break
   upper[a]=np.minimum(upper[a],h[ii,j[a]].sum(1)+.15*g.lam+1.e-7)
   a=a[upper[a]>=.798]
  z=upper.argmax()
  if upper[z]>maximum:maximum=upper[z];best=(k,z)
  sel=np.flatnonzero(upper>=.80)
  good+=len(sel)
  if len(sel):
   x=(ndtr(d[sel]/(1-.175*m.rho)-2.95))@m.w
   for idx in np.unique([np.argmax(x),np.argmax(upper[sel])]):items.append([k,int(sel[idx]),x[idx],upper[sel[idx]]])
   if kind=='Z' or p<=2:probes.append(np.c_[np.full(len(sel),k),sel,x,upper[sel]])
  if k%1000==100 or k+1==len(u):print(kind,p,k,'time',round(time.perf_counter()-t0,1),'max',round(maximum,5),'survive',good,flush=True)
 code=ss[best[0]]
 v=dict(mode=kind,q=p,options=len(axes),sitesets=len(ss),cases=len(ss)*len(L0),upper=maximum,first_upper=first_max,early_candidates=counts,not_excluded=good,
   witness_nodes1=m.nodes[code//3]+1,witness_axes=''.join('XYZ'[i%3]for i in code),witness_loads1=m.nodes[L0[best[1]]]+1,
   grid=gg[0].params,lams=[g.lam for g in gg])
 dum(T/f'A9_{kind}{p}.json',v)
 if items:
  pool=np.vstack(probes)if probes else np.asarray(items)
  a=np.unique(np.r_[np.argsort(-pool[:,2])[:100],np.argsort(-pool[:,3])[:100]])
  f=r/f'{kind}{p}.npz'
  if not f.exists():store(f,ss=ss,L=L0,table=pool[a])
 print('bound',v,flush=True)
if __name__=='__main__':
 for what in sys.argv[1:]or ['mixed2','Z3','Z4']:run(what[:-1],int(what[-1]))
