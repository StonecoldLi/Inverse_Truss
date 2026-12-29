"""Construct illustrative inputs and check the standalone two-step procedure.
Uses held-out numerical data only for checking predictions already made.
"""
from mechanism import *
from bowcases import case_data
def main():
 export()
 lib=Library();z=lib.z
 p=J(L/'C2c.json');a=npz(R/'beam/cases.npz');o=npz(R/'observed/C2c/p12_part1.npz')
 assert digest(R/'observed/C2c/p12_part1.npz')==J(K/'C2c_动作摘要.json')['actions']['p12_part1.npz']
 t=case_data(z,a,p,1)
 B=256;no=rng(p['pop'],35,1,19);ng=rng(p['pop'],35,1,20)
 idx=t.i[:B];coords=a.r[t.c[:B]]*z.L[idx]*1000
 W=z.W[:,z.s[:12]].reshape(336,-1)
 X=a.X[t.c[:B],idx,:z.q]
 y=(X[:,:,None]*W[idx,None,:])+no.standard_normal((B,z.q,54))[:,:,:36]
 fine=ng.standard_normal((B,336,2))*.50
 fine[np.arange(B),idx]+=t.dir[:B]*coords[:,None]
 folder=D/'示例/几何复测';folder.mkdir(parents=True,exist_ok=True)
 selected=set();checks=[];h=p['hs'].index(lib.p['h'])
 for j in range(B):
  c=template()
  c['delta_um']=(y[j].reshape(4,12,3)*z.sd*1.e6).tolist()
  first=lib.run(c);req=first['requested_members1']
  assert set(req)==set(np.flatnonzero(o.rank[j]<lib.p['h'])+1)
  d=dict(c,geometry_mm={str(i):fine[j,i-1].tolist()for i in req})
  out,(sc,ll,order)=lib.run(d,True)
  v=o.val[j,h];delta=np.max(abs(np.sort(sc,axis=0)[-2:][::-1].T-v))
  b=np.maximum(0.,v.max())
  k=int(t.kind[j]);ic=int(t.c[j])
  ex=int(((b-v)<=np.array(lib.p['cut'])[1:,None]+1.e-8).sum())
  ref=(b>lib.p['cut'][0]+1.e-8 and ex==1)
  assert bool(out['proposal'])==ref and delta<1.e-5
  truth=dict(simulated=True,verification_row0=j,kind=titles[k],member1=int(idx[j])+1 if k else None,loss=float(a.d[ic]),bow_ratio=float(a.r[ic]))
  ok=ref and out['proposal']['member1']==truth['member1'] and out['proposal']['kind']==titles[k]
  label=None
  if (not k and not out['alarm']):label='无损'
  if ok:label=titles[k]
  if k and out['alarm'] and not ref:label='保留多解'
  if ref and not ok:label='错误修正'
  keep=label and label not in selected
  checks.append(dict(row0=j,kind=titles[k],max_abs_logscore_diff=delta,requested_matched=144,write_matches=1,
   suggested=int(ref),suggestion_correct=int(ok),example=label if keep else''))
  if keep:
   selected.add(label);path=folder/f'{j:03d}_{label}';path.mkdir(exist_ok=True)
   for f,v1 in zip(['01_位移输入','02_申请','03_补测输入','04_推断','05_事后核对'],[c,first,d,out,truth]):dum(path/(f+'.json'),v1)
   print(j,label,truth,out['proposal'])
 assert set(titles+['保留多解'])<=selected
 tab(K/'几何接口复算.csv',checks)
 print('checked',len(checks),max(x['max_abs_logscore_diff']for x in checks))
if __name__=='__main__':main()
