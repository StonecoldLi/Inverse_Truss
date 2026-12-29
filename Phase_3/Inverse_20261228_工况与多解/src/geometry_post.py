"""Export C2c/C2d calibration and verify the two-stage CPU code against sealed decisions."""
from mechanism import *
from bowcases import case_data
def batches():
 for tag in ['C2c','C2d']:
  p=J(L/(tag+'.json'))
  a=J(K/(tag+'_动作摘要.json'))
  assert a['plan']==digest(L/(tag+'.json'))
  root=R/'observed'/tag
  if tag=='C2d':arms=p['arms']
  else:arms=[['',i,1.25,.5]for i in p['ps']]
  for arm,s,sd,geo in arms:
   stem=f'{tag}_{arm or s}'
   f=root/arm/('cuts.json' if arm else f'p{s}_cuts.json')
   test=root/arm/f'p{s}_part1.npz'
   for b in [f,test]:assert digest(b)==a['actions'][b.relative_to(root).as_posix()]
   v=J(f);tmp=dict(p,sgeo=geo)
   yield tag,arm,s,sd,geo,stem,v,test,tmp
def build():
 x={};catalog=[];file=design_path();source=J(ROOT/'input/mechanism.json')
 for tag,arm,s,sd,geo,stem,v,test,p in batches():
  for index,h in enumerate(p['hs']):
   key=stem+'_'+str(h)
   seq=[t for t in rows(T/(tag+'.csv'))if t.get('arm','')==arm and int(t['p'])==s and int(t['h'])==h]
   assert [a['form']for a in seq]==['H','K','bow','both']
   assert all(abs(float(a['threshold'])-v['limit'][index])<1.e-13 and abs(float(a['q'])-v['cut'][index][j])<1.e-13 for j,a in enumerate(seq))
   x[key]=dict(s=s,h=h,sd_mm=geo,sd_um=sd,cut=v['cut'][index],threshold=v['limit'][index],library=digest(file),
     layout=digest(L/'B_layouts.json'),source=p['tables']['design.npz'],recognition_pass=all(int(a['meet'])for a in seq),
     risk_pass=all(int(a['write_ok'])for a in seq))
   if key==DEFAULT and D==ROOT:assert all(x[key][k]==val for k,val in source.items())
   catalog.append(dict(key=key,g=35,p=s,h=h,n_u=96*s,n_geometry=2*h,total=96*s+2*h,sd_um=sd,geo_mm=geo,
        alarm_upper=seq[0]['hi'],K_lower=seq[1]['lo'],bow_lower=seq[2]['lo'],both_lower=seq[3]['lo'],
        risk_upper=max(float(a['risk_hi'])for a in seq),recognition_pass=int(x[key]['recognition_pass']),risk_pass=int(x[key]['risk_pass'])))
 path=rule_file('geometry_rules.json',True)
 if path.exists():assert J(path)==x
 else:dum(path,x)
 tab(T/'几何复测方案.csv',catalog)
 print(len(x),sum(t['recognition_pass']for t in catalog),sum(t['risk_pass']for t in catalog),flush=True)
def check():
 a=npz(R/'beam/cases.npz');recs=[];lib=None
 for tag,arm,s,sd,geo,stem,v,test,p in batches():
  z=basis(frozen(35,'plus'));z.sd*=sd/1.25;z.W=z.W*(1.25/sd)
  t=case_data(z,a,p,1);B=16;idx=t.i[:B]
  coords=a.r[t.c[:B]]*z.L[idx]*1000.
  W=z.W[:,z.s[:s]].reshape(336,-1)
  X=a.X[t.c[:B],idx,:z.q]
  y=(X[:,:,None]*W[idx,None,:])+rng(p['pop'],35,1,19).standard_normal((B,z.q,54))[:,:,:3*s]
  fine=rng(p['pop'],35,1,20).standard_normal((B,336,2))*geo
  fine[np.arange(B),idx]+=t.dir[:B]*coords[:,None]
  with np.load(test)as ref:
   val=ref['val'][:B];rank=ref['rank'][:B]
  for k,h in enumerate(p['hs']):
   key=stem+'_'+str(h);lib=Library(key)
   for j in range(B):
    c=template(key);c['delta_um']=(y[j].reshape(4,s,3)*z.sd*1.e6).tolist()
    first=lib.run(c);req=first['requested_members1']
    assert set(req)==set(np.flatnonzero(rank[j]<h)+1)
    full=dict(c,geometry_mm={str(i):fine[j,i-1].tolist()for i in req})
    out,(sc,ll,order)=lib.run(full,True)
    z0=val[j,k];delta=np.max(abs(np.sort(sc,axis=0)[-2:][::-1].T-z0))
    gap=np.maximum(0.,z0.max());q=np.asarray(v['cut'][k])
    yes=gap>q[0]+1.e-8 and ((gap-z0)<=q[1:,None]+1.e-8).sum()==1
    assert delta<1.e-5 and bool(out['proposal'])==yes and out['alarm']==(z0.max()>v['limit'][k])
    recs.append(dict(key=key,row0=j,requested=h,max_abs_logscore_diff=delta,alarm=int(out['alarm']),proposal=int(yes)))
    if key=='C2d_c11_144' and j in (0,1,2,3,4):
     folder=D/f'示例/几何复测/复验11站_{j:03d}';folder.mkdir(exist_ok=True,parents=True)
     ic=int(t.c[j]);typ=int(t.kind[j])
     truth=dict(simulated=True,verification_row0=j,kind=titles[typ],member1=int(idx[j])+1 if typ else None,loss=float(a.d[ic]),bow_ratio=float(a.r[ic]))
     for name,r in zip(['01_位移输入','02_申请','03_补测输入','04_推断','05_事后核对'],[c,first,full,out,truth]):dum(folder/(name+'.json'),r)
  print(stem,len(recs),flush=True)
 tab(K/'几何接口分档核查.csv',recs)
 print(len(recs),max(i['max_abs_logscore_diff']for i in recs))
if __name__=='__main__':build();check()
