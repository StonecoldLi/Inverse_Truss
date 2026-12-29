"""New, explicitly synthetic frame-level examples. Dense branch serves as independent check of observation encoding."""
from invert import *
from core import direct
def save_case(key,seed,ids,loss,example,folder=None,moves=None):
 is3=key.startswith('C3_p')
 if is3:
  from three import scheme as s3,template as t3,infer3
  tag,d,mode='C3',s3(int(key[4:])),'nuisance'
 else:tag,d,mode=pick_trial(key)
 g=d['g']
 x=setting(d)if mode=='nuisance'or tag=='E'else None
 M=model(g);m=stage(g);s,l=indices(m,d);q=len(l)
 c=t3(d['p']) if is3 else schema(key)
 ff=forces(M,l,d['down_kN'])
 T0,N0=direct(M,ff)
 gen=rng(103,seed,g);extra_gen=rng(103,seed,g,9)
 if x is None:
  T1,N1=direct(M,ff,np.array(ids)-1,loss);truepar={}
 else:
  w=setup(d['p'])if tag=='E'else None
  k=x.k+int(w is not None)
  pars=np.zeros(k);pars[:q]=np.array([.23,-.35,.19,-.28]*16)[:q]
  pars[q:q+2]=[.85,-.42]
  pars[q+3]=-65.
  if moves is not None:pars[q+2:q+2+x.nz]=moves
  pars[x.k-1]=.20
  if tag in ('B27','B28','B32'):
   pars[:]=0.
   pars[3]=.10
   pars[q+1]=-.10
   pars[q+3]=5.
  uniform=pars[q]+x.a*pars[x.k-1]
  if w is not None:
   pars[-1]=.068;uniform+=w.fold*pars[-1]
  temp=x.temp[:,0,None]*uniform+x.temp[:,1,None]*pars[q+1]
  u=np.zeros((len(M.fixed),q));u[x.iz]=pars[q+2:q+2+x.nz,None]*1.e-6
  T1,N1=direct(M,ff*(1+.01*pars[:q]),np.array(ids)-1,loss,temp,u)
  tau=w.tau if w is not None else x.tau
  if tag in ('B20','B21','B22','B23'):tau=np.r_[np.full(8,d['force_sd']),np.full(2,d['temp_sd']),np.full(4,d['support_sd']),d['temp_sd']]
  names=w.auxnames if w is not None else x.names;truepar=dict(zip(names,pars))
  if tag in ('B27','B28','B32'):
   from aux_records import expected,aggregate
   records=expected(key);streams={name:rng(104,seed,g,it) for it,name in enumerate(names)};sd=dict(zip(names,tau))
   for row in records:
    name=row['record']
    row['difference']=truepar[name]+sd[name]*streams[name].standard_normal()
   c['records']=aggregate(key,records)
  else:c['records']=dict(zip(names,pars+tau*gen.standard_normal(k)))
 data=[];p=folder or (D/'示例/逐帧'/example);p.mkdir(exist_ok=True,parents=True)
 for state,mat in [('healthy',T0),('current',T1)]:
  for j,pt in enumerate(d['load_nodes1']):
   for st,node in enumerate(d['stations1']):
    for ix,axis in enumerate(d['axes']if tag not in ('A9','A11','A12')else [a for n0,a in zip(d['channel_nodes1'],d['channel_axes'])if n0==node]):
     idof=m.xyz[s[st],'XYZ'.index(axis)]
     # One independent latent draw per channel, state, station and loading position.
     noise=extra_gen if is3 and st>=3 else gen
     eta=d.get('eta',0.)
     common=math.sqrt(eta)*noise.standard_normal() if eta else 0.
     for r in range(d['r']):
      data.append(dict(load_node1=pt,down_kN=d['down_kN'][j],station1=node,axis=axis,state=state,repeat1=r+1,value_um=mat[idof,j]*1.e6+d.get('frame_sd',d['sigma'])*(common+math.sqrt(1.-eta)*noise.standard_normal())))
 file=p/'frames.csv';tab(file,data)
 if tag in ('B27','B28','B32'):tab(p/'records.csv',records)
 dum(p/'config.json',c)
 cfg=read_csv(J(p/'config.json'),file)
 dum(p/'averages.json',cfg)
 o=infer3(cfg) if is3 else invert(cfg);dum(p/'estimate.json',o)
 if tag=='E':
  c0=J(p/'config.json');del c0['records']['fold_K']
  c0['scheme']=key+'linear'
  dum(p/'linear.json',c0)
  dum(p/'linear_estimate.json',invert(read_csv(c0,file)))
 dum(p/'truth_after.json',dict(label='新生成数值样例，仅在动作完成后供核对。',members1=ids,loss=loss,condition=truepar,seed=seed))
 print(key,len(data),'status',o.get('alarm',o.get('screened')),o.get('model_mismatch'),[u['member1']for u in o.get('shortlist',o.get('proposal',[]))],o.get('n_kept'),o.get('refit_d'),flush=True)
 return o
def examples():
 save_case('Amin_003',1,[6],[.20],'G100_两站')
 save_case('A7_k10',2,[46],[.10],'G100_逐杆十载')
 save_case('A7_k15',3,[37],[.10],'G100_逐杆十五载')
 save_case('A8_k13',7,[28],[.10],'G100_逐杆十三载')
 save_case('A9_001',12,[6],[.2],'G100_混合测向')
 save_case('A9_006',121,[6],[.2],'G100_三站四通道')
 save_case('A9_009',122,[66],[.18],'G100_五站竖向')
 save_case('A11_002',123,[6],[.2],'G100_两站五通道')
 save_case('A12_Z5',124,[6],[.2],'G100_错开五竖向')
 save_case('B5_G25_p66',8,[159],[.18],'G25_实际力上限')
 save_case('B5_G100_p2',9,[37],[.175],'G100_实际力上限')
 save_case('B6_G100_p3',10,[37],[.175],'G100_相关重复')
 save_case('B7_018',11,[37],[.175],'G100_单站复测')
 save_case('B8_001',125,[159],[.18],'G25_复核六十五站')
 if (ROOT/'结果/B9.csv').is_file():save_case('B9_027',126,[37],[.175],'G100_十六载单站')
 if (ROOT/'结果/B9.csv').is_file():save_case('B9_023',130,[37],[.175],'G100_单站十六载八对')
 if (ROOT/'结果/B16.csv').is_file():save_case('B16_003',131,[219],[.18],'G45_逐载限值')
 if (ROOT/'结果/B17.csv').is_file():save_case('B17_13',132,[219],[.18],'G45_位移留量')
 save_case('B12_001',127,[37],[.175],'G100_相关两站')
 if (ROOT/'结果/B14.csv').is_file():save_case('B14_001',128,[37],[.175],'G100_区间两站')
 if (ROOT/'结果/B14.csv').is_file():save_case('B14_003',129,[37],[.175],'G100_区间三站')
 if (ROOT/'结果/B19.csv').is_file():
  for key,suffix in [('B14_001','原规则'),('B19_002','多处筛查'),('B19_003','全支座')]:
   save_case(key,135,[],[],'G100_两处支座_'+suffix,moves=[-70.,0.,0.,55.])
  save_case('B19_005',136,[37],[.175],'G100_四处支座',moves=[-70.,58.,37.,-65.])
 if (ROOT/'结果/B27.csv').is_file():
  weak_examples()
 if (ROOT/'结果/B28.csv').is_file():
  weak_examples('B28')
 if (ROOT/'结果/B32.csv').is_file():
  weak_examples('B32')
 for tag in ('B34','B35','B39'):
  if (ROOT/('结果/'+tag+'.csv')).is_file():contact_examples(tag)
 if (ROOT/'结果/B26.csv').is_file():
  for d in J(L/'B26.json')['designs']:
   save_case(d['key'],286,[6],[.22],'网架短载序_'+d['key'])
 if (ROOT/'结果/B25.csv').is_file():
  for d in J(L/'B25.json')['designs']:
   save_case(d['key'],282,[6],[.22],'网架长载序_'+d['key'])
 if (ROOT/'结果/B24.csv').is_file():
  for d in J(L/'B24.json')['designs']:
   save_case(d['key'],281,[6],[.22],'网架联合_'+d['key'])
 if (ROOT/'结果/B23.csv').is_file():
  for key in ['B21_001','B22_004','B23_004','B22_005']:
   save_case(key,271,[70],[.125],'G100_轻损伤_'+key,moves=[55.,-80.,35.,-52.])
  save_case('B23_004',272,[6],[.227],'G100_全幅估计',moves=[55.,-80.,35.,-52.])
 if (ROOT/'结果/B21.csv').is_file():save_case('B21_001',138,[6],[.22],'G100_多支座区间',moves=[55.,-80.,35.,0.])
 if (ROOT/'结果/B20.csv').is_file():
  for key in ['B20_001','B20_004','B20_005','B20_007']:save_case(key,138,[6],[.22],'G100_三处支座_'+key,moves=[55.,-80.,35.,0.])
 if (ROOT/'结果/B18.csv').is_file():
  r=next((q for q in rows(ROOT/'结果/B18_first.csv')if q['key']and q['g']=='100'and q['eta']=='0.1'),None)
  if r:save_case(r['key'],137,[37],[.175],'G100_复测加密')
 for p in [3,9]:
  save_case('C3_p'+str(p),13,[6,37,66],[.23,.145,.20],'G100_三杆_'+str(p)+'站')
 save_case('B2_G35_p11',4,[145],[.175],'G35_工况')
 save_case('E_p6',5,[6,66],[.23,.20],'G100_复合工况双杆')
 save_case('E_p4',6,[],[],'G100_复合工况无损')
def contact_examples(tag):
 for d in J(L/(tag+'.json'))['designs']:
  many=d['contact']['active']==4
  save_case(d['key'],306 if many else 305,[6],[.22],'反力约束_'+d['key'],moves=[40.,-65.,50.,-35.]if many else None)
def weak_examples(tag='B27'):
 for d in J(L/(tag+'.json'))['designs']:
  save_case(d['key'],287,[6],[.22],'微扰单杆_'+d['key'])
  save_case(d['key'],288,[],[],'微扰健康_'+d['key'])
if __name__=='__main__':examples()

