"""An actual upper limit on vertical force, disjoint station and loading footprints.
Use B5 or B6 locked JSON in any subsequent run. The B4 path need only be formed once.
"""
from nested import *
bins={'B5':[[60,62,63,64,65,66,68,70],[27,28,29,30,31,34],[20,21,22,23,24],[1,2,3]],
      'B6':[[65,80,95,107],[30,40,50,64],[22,30,40,50,80,112],[2,3,4,5,6,9]]}
def lock(tag):
 eta=0. if tag=='B5'else .1;out=[]
 for g,xx in zip(anchors,bins[tag]):
  sel=J(R/'disjoint'/f'order_{g}.json')['chosen']
  m,s,l,*_=parse(sel)
  v=Design(m,9.95,1.25*np.sqrt(1+7*eta),'XYZ',8,8)
  assert len(s)==len(m.nodes)-8 and not set(s)&set(l)
  for p in xx:
   assert p<=len(s)
   d=v.asdict(s[:p],l);assert min(d['down_kN'])==9.95 and max(d['down_kN'])*1.005<10.
   out.append(dict(key=f'{tag}_G{g}_p{p}',noise_width=3*max(xx),eta=eta,frame_sd=1.25,**d))
 c=[105,80000,60000,90000,264]if tag=='B5'else [106,40000,30000,40000,240]
 plan=dict(zip(['pop','n0','n1','n2','M'],c));plan.update(qt=.96,main='track',ties=1.e-8,designs=out)
 assert len(out)*12==plan['M'];file=L/(tag+'.json')
 if file.exists():assert J(file)==plan
 else:dum(file,plan)
 print(tag,digest(file))
def run(tag,part=None):
 assert tag in bins or tag in ('B7','B8','B9','B12','B18')
 cfg=L/(tag+'.json');folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 p=J(cfg);print(tag,dev,digest(cfg),flush=True)
 for x in p['designs']:
  if part=='truss' and x['g']!=100:continue
  if part=='grids' and x['g']==100:continue
  dest=folder/(x['key']+'.npz')
  if dest.exists():continue
  assert not set(x['stations1'])&set(x['load_nodes1'])
  if tag=='B18':assert x['k']in (8,16)
  else:assert x['k']==(16 if tag=='B9'else 8) and (x['r']==8 or tag in ('B7','B8','B9','B12'))
  assert max(x['down_kN'])*1.005<10.
  t0=time.perf_counter();z=setting(x);z.noise_width=x['noise_width'];f=Reduced(z);err=check(z,f)
  data={'err':err};cuts=[]
  for sc in ('clean','all','drift'):
   a=evaluate(z,f,p,sc,0)['score'];data[sc+'_cal']=a;cuts.append(cut96(a))
  u=data['threshold']=max(cuts)
  for sc in scenarios:
   H=evaluate(z,f,p,sc,1);A=evaluate(z,f,p,sc,2);data[sc+'_H']=H['score']
   for k,v in A.items():data[sc+'_'+k]=v
  store(dest,**data);del data,z,f;torch.cuda.empty_cache()
  print(x['key'],round(u,4),'error',round(err,12),'sec',round(time.perf_counter()-t0,1),flush=True)
 if part is not None:return
 rec=K/(tag+'_动作摘要.json');data=dict(plan=digest(cfg),actions=integrity(folder))
 if rec.exists():assert J(rec)==data
 else:dum(rec,data)
 grade(tag)
if __name__=='__main__':
 for tag in sys.argv[1:]or['B5','B6']:
  if tag=='lock':
   for name in bins:lock(name)
  else:run(tag)
