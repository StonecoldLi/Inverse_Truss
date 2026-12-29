"""Minimum station lower bounds conditional on fixed, tested load sequences. Uses only geometry and design."""
from grid_twoload import *
from collections import defaultdict
def fixed_menu():
 plans=[d for tag in ('B24','B25','B26')for d in J(ROOT/('plans/'+tag+'.json'))['designs']]
 assert len(plans)==63
 dest=K/'B29_schedule';dest.mkdir(exist_ok=True)
 proofs=[]
 for g in (25,35,45):
  a=setup(g);h=majorants(a);a.order=np.argsort(-a.A,axis=0)
  keys=[];codes=[];data=[];bundle=defaultdict(list)
  for d in plans:
   if d['g']==g:bundle[(d['k'],float(d['eta']))].append(d)
  for (k,e),group in bundle.items():
   idx=np.asarray([x['load_nodes1']for x in group])
   L=np.searchsorted(a.m.nodes+1,idx);assert np.all(a.m.nodes[L]+1==idx)
   assert all(d['k']*d['r']==64 and np.allclose(d['down_kN'],9.95,rtol=0.,atol=1.e-11)for d in group)
   M=a.n-k
   E=a.B[L].sum(1)*coeff(k,e)
   V=(a.A.sum(0)*(1.+2.e-12)-a.A[L].sum(1))*E
   I=np.minimum(GRID,np.sqrt(V)*(GRID/13.)*(1.+1.e-10)).astype(int)
   upper=a.weights[I+a.base].sum(1)+.15*a.lam+1.e-7
   ref=pick(rows(ROOT/('结果/B24_bound.csv'if k in (8,16)else'结果/B25_bound.csv')),g=g,k=k,eta=e)
   p0=min(M,int(ref['necessary']))
   b,c=fixed(a,h,L,e,p0,112)
   more,trial=fixed(a,h,L,e,min(M,int(np.median(b))+1),136)
   c[more>b]=trial[more>b];b=np.maximum(b,more)
   # Rebuild all caps from the stored slopes.
   cc,w=plane(a,h,L,E,c)
   hi=(np.sort(w,axis=1)[:,::-1].cumsum(1)[np.arange(len(b)),b-1]+cc)
   for j,d in enumerate(group):
    p=int(b[j]);v=hi[j]
    if upper[j]<.8:p=M;v=upper[j]
    assert 0<p<=M and v<.8
    keys.append(d['key']);codes.append(c[j].copy())
    data.append(dict(key=d['key'],g=g,k=k,r=d['r'],eta=e,n=a.n,p_test=d['p'],available=M,lam=a.lam,grid=GRID,levels=LEVELS,bins=BINS,idx=len(keys)-1,
      loads=' '.join(map(str,idx[j])),all_station_upper=upper[j],excluded_through=p,necessary=p+1,upper=v,all_excluded=int(p==M)))
  path=dest/f'G{g}.npz';store(path,keys=np.array(keys),codes=np.vstack(codes),slopes=h.q)
  checksum=digest(path)
  for v in data:proofs.append(dict(**v,file='B29_schedule/'+path.name,sha256=checksum))
  print(g,len(keys),[(v['key'],v['necessary'],v['p_test'])for v in data[:4]],flush=True)
 assert len(proofs)==63
 tab(T/'B29_schedule.csv',proofs)
if __name__=='__main__':fixed_menu()
