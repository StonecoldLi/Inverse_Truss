"""Compare portable, single-observation estimates with the batch decisions already on disk.
The public demo replay uses validation.py and never requires these large batches.
"""
from invert import *
from sample import observe,truth
from conditions import cases,obs
from functools import lru_cache
def data_for(d,y,x=None):
 c=schema(d['key'])
 c['delta_um']=(np.reshape(y,np.shape(c['delta_um']))*(d['sigma']*np.sqrt(2/d['r']))).tolist()
 if x is not None:c['records']=dict(zip(c['records'],x))
 return c
def one(key,n=6):
 tag,d,mode=pick_trial(key);p=J(L/(tag+'.json'))
 f=R/'observed'/tag/(key+'.npz')
 assert J(K/(tag+'_动作摘要.json'))['actions'][f.name]==digest(f)
 ref=npz(f);g=d['g'];rows0=[]
 def check(a,Y,aux=None,sc='none'):
  for j in range(n):
   c=data_for(d,Y[j],None if aux is None else aux[j])
   r=invert(c)
   score=getattr(ref,'Dscore'if sc=='none' else sc+'_score')[j]
   gap=abs(float(score)-r['score'])
   val=getattr(ref,'Dpre'if sc=='none'else sc+'_pre')[j]
   keep=[int(v)for v in val if v] if score>ref.threshold else []
   actual=[i['member1']for i in r['shortlist']]
   assert gap<1.e-5 and sorted(actual)==sorted(keep) and r['alarm']==(score>ref.threshold), (key,j,gap,actual,keep)
   ranks={u['member1']:u['rank'] for u in r['shortlist']}
   order=[ranks[u] for u in keep]
   assert sorted(order)==order,(key,j,order)
   oldlead=int(getattr(ref,'Dlead'if sc=='none'else sc+'_lead')[j]) if score>ref.threshold else 0
   newlead=actual[0]if r['unique_lead']else 0
   assert oldlead==newlead,(key,j,oldlead,newlead)
   # Only recompute within already declared groups. Relative weights may round to zero.
   maxgap=0.
   for group in r['tied_groups']:
    x=sorted(u['log_weight']for u in r['shortlist']if u['member1']in group)
    maxgap=max(maxgap,max(np.diff(x)))
   assert maxgap<=1.e-8
   rows0.append(dict(key=key,scenario=sc,row0=j,abs_score_error=gap,alarm=int(r['alarm']),matched=True,
      batch=' '.join(map(str,keep)),portable=' '.join(map(str,actual)),unique_lead=newlead,tied=int(bool(r['tied_groups'])),within_tie_order_changed=int(actual!=keep),max_tie_gap=maxgap))
 if mode=='single':
  g=d['g'];pop=p['pop']
  if tag in ('A9','A11','A12'):
   from channels import templates
   m=stage(g);TT=templates(m,d)
  else:
   m,s,l,P,axes,sig,r=parse(d)
   TT=fullT(m,s,l,P,axes,sig,r)
  j,dd=truth(m,p['nD'],pop,g)
  Y=next(observe(TT,m.rho,n,j,dd,[pop,g,2],n))
  check(None,Y)
 else:
  z=setting(d);z.noise_width=d['noise_width']
  for sc in ['clean','all','drift']:
   t=cases(z,p['n2'],p['pop'],sc,2)
   Y,A=next(obs(z,t,p['pop'],2,n))
   check(z,Y,A,sc)
 return rows0
def joint(n=12):
 from combined_trial import observation,hs
 p=J(L/'E.json');all0=[];folder=R/'observed/E';record=J(K/'E_动作摘要.json')
 for h in (4,6):
  z=setup(h)
  for sc,name in enumerate(p['scenarios']):
   y,x=observation(z,p,'test',sc)
   for m,j in [('fold',12),('trend',11)]:
    key='E_p'+str(h)+('linear'if j==11 else'')
    f=folder/f'{h}_{m}'/(name+'_test.npz')
    assert digest(f)==record['actions'][f.relative_to(folder).as_posix()]
    o=npz(f)
    assert o.digest==hs(y,x)
    for i in range(n):
     c=data_for(dict(key=key,r=4,sigma=1.25),y[i],x[i,:j]);r=invert(c)
     truth=z.catalog[o.win[i]]
     value=abs(float(o.value[i])-r['best']['score']);err=abs(float(o.r2[i])-r['r2'])
     ok=bool(o.accepted[i]);want=(truth[o.common[i]]+1).tolist() if ok else []
     a=[x0['member1'] for x0 in r['proposal']]
     assert a==want and value<1.e-5 and err<1.e-4 and r['n_kept']==o.size[i] and r['alarm']==o.alarm[i] and ok!=r['model_mismatch'],(key,name,i,value,err,want,a)
     all0.append(dict(key=key,scenario=name,row0=i,abs_score_error=value,alarm=int(r['alarm']),matched=True,abs_r2_error=err))
 return all0
def main():
 checks=[]
 keys=['Amin_001','Amin_003','Amin_005','Compare_004','Axis_011','Budget_007',
   'B2_G25_p25','B2_G35_p11','B2_G45_p11','B2_G100_p4','B3_G35_p39']
 keys+=['Extend_001','A9_001','A9_006','A9_009','A11_001','A11_002','A12_Z5','A12_Z6','B5_G25_p66','B5_G100_p2','B6_G100_p3','B6_G45_p40','B7_018','B7_017']
 if (T/'B8.csv').exists():keys+=['B8_001','B8_002','B8_006','B8_010','B8_015']
 if (T/'B9.csv').exists():keys+=['B9_003','B9_011','B9_014','B9_027','B9_035']
 if (T/'B12.csv').exists():keys+=['B12_001','B12_006']
 if (T/'B16.csv').exists():keys+=['B16_001','B16_009','B16_014','B16_019','B16_022']
 if (T/'B17.csv').exists():keys+=['B17_13']
 if (T/'B18.csv').exists():keys+=['B18_001','B18_014','B18_024','B18_033','B18_059']
 for tag in ['B4','Across','Other']:
  if (T/(tag+'.csv')).exists():
   keys+=list(dict.fromkeys(p['key']for p in rows(T/(tag+'.csv'))if int(p['g']) in anchors and (p.get('all6') or p.get('joint'))=='1'))[:4]
 for key in keys:
  checks+=one(key);print(key,len(checks),flush=True)
 checks+=joint()
 tab(K/'逐帧接口复算.csv',checks)
 print('Total',len(checks),'max',max(i['abs_score_error']for i in checks),'r2',max(i.get('abs_r2_error',0)for i in checks))
if __name__=='__main__':main()
