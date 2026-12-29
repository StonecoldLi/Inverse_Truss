"""CPU regression checks on the distributed archive. No simulator, old tree or GPU is required.
Run: python src/validation.py --out NEW.json
Expected text and reference values belong to simulated examples. No inference call sees evaluation truth.
"""
import sys,os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ.setdefault(k,'2')
from core import *
from copy import deepcopy
from tempfile import TemporaryDirectory
import argparse
from invert import invert,read_csv,schema
from three import infer3
from joint3 import infer4
from identify import execute
from forecast import run,loadmatrix
from mechanism import Library,template
from local_joint import localinfer
from calibration import report,read_blocks
S=ROOT/'示例'
def verify(u,v,label):
 if isinstance(v,dict):
  assert set(u)==set(v),(label,set(u)^set(v))
  for k in v:verify(u[k],v[k],f'{label}.{k}')
 elif isinstance(v,list):
  assert len(u)==len(v),(label,len(u),len(v))
  for j,(a,b)in enumerate(zip(u,v)):verify(a,b,f'{label}[{j}]')
 elif isinstance(v,(float,int))and not isinstance(v,bool):
  assert math.isclose(float(u),v,rel_tol=3.e-7,abs_tol=3.e-7),(label,u,v)
 else:assert u==v,(label,u,v)
def check_examples():
 counts=Counter()
 index=J(ROOT/'input/hashes.json')
 for g in allg:
  m=base_model(g);assert len(m.x)>0 and np.all(m.E*m.A>0.)
  counts['nominal']+=1
 for folder in sorted((S/'逐帧').iterdir()):
  if not folder.is_dir():continue
  v=read_csv(J(folder/'config.json'),folder/'frames.csv')
  if v['scheme'].startswith(('B27_','B28_','B32_')):
   from aux_records import aggregate
   rr=rows(folder/'records.csv');indep=aggregate(v['scheme'],list(reversed(rr)))
   verify(indep,v['records'],folder.name+'.records')
   counts['independent_differences']+=len(rr)
   counts['aux_sets']+=1
  verify(v,J(folder/'averages.json'),folder.name)
  r=infer3(v) if v['scheme'].startswith('C3')else invert(v)
  verify(r,J(folder/'estimate.json'),folder.name)
  counts['frame_sets']+=1
  counts['frame_scalars']+=len(rows(folder/'frames.csv'))
  if (folder/'linear.json').is_file():
   verify(invert(read_csv(J(folder/'linear.json'),folder/'frames.csv')),J(folder/'linear_estimate.json'),folder.name+'.linear')
   counts['linear_pairs']+=1
  print(folder.name,'OK',flush=True)
 for folder in sorted((S/'几何复测').iterdir()):
  if not folder.is_dir():continue
  c=J(folder/'01_位移输入.json');lib=Library(c['scheme'])
  v=lib.run(c);verify(v,J(folder/'02_申请.json'),folder.name)
  z=J(folder/'03_补测输入.json')
  assert set(map(int,z['geometry_mm']))==set(v['requested_members1'])
  verify(lib.run(z),J(folder/'04_推断.json'),folder.name)
  counts['geometry_two_pass']+=1
 from siteplan import execute as site_eval
 b=S/'设备参数重标';x0=J(b/'config.json');y0=read_csv(x0,b/'frames.csv')
 verify(site_eval(b,x0['scheme'],y0),J(b/'estimate.json'),'device_site')
 counts['custom_readings']=len(rows(b/'frames.csv'))
 data=S/'健康复测'
 verify(report(read_blocks(data/'模拟复测.csv'),1.25,0.),J(data/'模拟复测结果.json'),'repeatability')
 counts['health_channels']+=3
 for g,path,result in [(35,S/'网架输入',S/'网架输入'),(100,S/'输入',S/'反演')]:
  r=execute(path/'首次.csv',g=g)
  if g==100:verify(r,J(result/'首次.json'),'G100_before')
  r=execute(path/'首次.csv',path/'补测.csv',g=g)
  verify(r,J(result/'补测后.json'),f'G{g}_after')
  counts['two_rounds']+=1
 for path in sorted((S/'接头复测').glob('G*')):
  first=J(path/'01_位移.json');second=J(path/'03_补测.json')
  verify(localinfer(first),J(path/'02_申请.json'),path.name)
  verify(localinfer(second),J(path/'04_推断.json'),path.name)
  counts['joint_two_pass']+=1
 from joint_aux import inferED
 for path in sorted((S/'工况与接头').glob('ED_*')):
  a,b=J(path/'01_位移.json'),J(path/'03_补测.json')
  verify(inferED(a),J(path/'02_申请.json'),path.name)
  verify(inferED(b),J(path/'04_推断.json'),path.name)
  if path.name.endswith('body'):assert a==J(path.with_name(path.name[:-4]+'connection')/'01_位移.json')
  counts['joint_with_conditions']+=1
 for g,modes in [(100,['A','B','C','E','R1']),(35,['B','C','R5'])]:
  for mode in modes:
   a,b=[J(S/'接头复测'/f'G{g}_{k}_{mode}'/'01_位移.json') for k in ('body','connection')]
   assert a==b
   assert localinfer(a)['requested_members1']==localinfer(b)['requested_members1']
   counts['paired_identical_global']+=1
 return counts
def validate_forecast(temp):
 counts=Counter()
 base=S/'换载与模型'
 zmax=0.;nmax=0.;emax=0.
 jobs=[('G35','网架输入'),('G100','输入'),('G100_E','逐帧/G100_复合工况双杆'),('G100_C4','逐帧/G100_三杆_9站')]
 jobs+=[(f'EB_{p.name}','接头复测/'+p.name)for p in sorted((S/'接头复测').glob('G*')) if (p/'换载').is_dir()]
 jobs+=[(p.name,'工况与接头/'+p.name)for p in sorted((S/'工况与接头').glob('ED_*')) if (p/'换载').is_dir()]
 for key,sub in jobs:
  folder=temp/key;path=S/sub;expected=base/key
  proposal=dict(case=path/'config.json',raw=path/'frames.csv',joint3=key=='G100_C4')if '_'in key else dict(first=path/'首次.csv',additional=path/'补测.csv',g=int(key[1:]))
  if key.startswith(('EB_','ED_')):expected=path/'换载';proposal=dict(case=path/'03_补测.json')
  result,idx=run(folder,**proposal,loads=expected/'loads.csv')
  verify(J(folder/'inference.json'),J(expected/'inference.json'),key)
  # The set of key rods depends only on nominal forces.
  assert rows(folder/'key_members.csv')==rows(expected/'key_members.csv')
  for modelname,(u,n)in result.items():
   target=expected/modelname
   r=J(folder/modelname/'model.json');given=J(target/'model.json')
   verify(r,given,key+'_'+modelname)
   emax=max(emax,r['equilibrium_abs_N'])
   for name,fields in [('displacement',['X_um','Y_um','Z_um']),('force',['axial_N'])]:
    fresh=rows(folder/modelname/(name+'.csv'));public=rows(target/(name+'.csv'))
    assert len(fresh)==len(public)
    diff=0.
    for a,b in zip(fresh,public):
     assert {k:v for k,v in a.items()if k not in fields}=={k:v for k,v in b.items()if k not in fields}
     diff=max(diff,max(abs(float(a[k])-float(b[k]))for k in fields))
    if name=='force':nmax=max(nmax,diff)
    else:zmax=max(zmax,diff)
    counts[name+'_rows']+=len(public)
   counts['candidate_models']+=1
  counts['forecasts']+=1
  print(key,len(result),'models OK',flush=True)
 assert zmax<1.e-4 and nmax<1.e-4 and emax<1.e-5
 return dict(**counts,max_change_um=zmax,max_force_N=nmax,max_equilibrium_N=emax)

def broken(temp):
 ok=[]
 def reject(label,fn):
  try:fn()
  except (ValueError,AssertionError,KeyError,FileExistsError):ok.append(label);return
  raise AssertionError('Not rejected: '+label)
 p=S/'逐帧/G100_实际力上限';f=rows(p/'frames.csv');c=J(p/'averages.json')
 reject('empty',lambda:invert(schema('Amin_003')))
 reject('bad_model',lambda:invert(dict(c,sha256='unknown')))
 reject('no_support',lambda:invert(dict(c,records={})))
 bad=deepcopy(c);bad['delta_um'][0][0][0]=float('nan')
 reject('nonfinite',lambda:invert(bad))
 bad=deepcopy(c);bad['geometry']['stations1'].reverse()
 reject('order',lambda:invert(bad))
 for j,d in {'missing':f[:-1],'duplicate':f+[f[0]],'wrong_kN':[dict(f[0],down_kN=9.95+.01)]+f[1:],
             'repeat_out_of_range':[dict(f[0],repeat1=0)]+f[1:],'wrong_axis':[dict(f[0],axis='Q')]+f[1:]}.items():
  path=temp/(j+'.csv');tab(path,d)
  reject(j,lambda:read_csv(deepcopy(c),path))
 m=Library();data=J(S/'几何复测/004_并存/03_补测输入.json')
 data['geometry_mm'].pop(next(iter(data['geometry_mm'])))
 reject('partial_geometry',lambda:m.run(data))
 reject('wrong_number_of_stations',lambda:infer4(J(S/'逐帧/G100_三杆_3站/averages.json')))
 reject('refuse_overwrite',lambda:run(temp))
 p=rows(S/'健康复测/模拟复测.csv')
 path=temp/'incomplete.csv';tab(path,p[:-1])
 reject('incomplete_calibration',lambda:read_blocks(path))
 path=temp/'bad_force.csv';w=model(100);j=int(w.fixed[0])
 tab(path,[dict(name='x',node1=j//3+1,axis='XYZ'[j%3],force_N=-1000)])
 reject('fixed_loading',lambda:loadmatrix(w,path,None))
 reject('unknown_key',lambda:schema('Unknown'))
 for sub,field,new in [('G100_全幅估计','ranking_d_range',[.1,.25]),('G100_全幅估计','rank_role_weights',[.5,.25,.25]),
                        ('网架联合_B24_G35_p24_gate','max_moving',2),('网架长载序_B25_001','screening','full')]:
  bad=J(S/'逐帧'/sub/'averages.json');bad['geometry'][field]=new
  reject('changed_'+field,lambda:invert(bad))
 bad=J(S/'逐帧/网架长载序_B25_001/averages.json');bad['records'].pop(next(iter(bad['records'])))
 reject('long_missing_aux',lambda:invert(bad))
 bad=J(S/'逐帧/G100_轻损伤_B22_004/averages.json');bad['scheme']='B23_004'
 reject('wrong_ranking',lambda:invert(bad))
 loc=J(S/'接头复测/G100_connection_B/03_补测.json');loc['local']['ends1'][0].reverse()
 reject('reversed_ends',lambda:localinfer(loc))
 loc=J(S/'接头复测/G100_connection_B/03_补测.json');loc['local']['slip_um'][0].pop()
 reject('one_end_absent',lambda:localinfer(loc))
 loc=J(S/'接头复测/G100_connection_B/03_补测.json');loc['local']['members1'].reverse()
 reject('local_order',lambda:localinfer(loc))
 from joint_aux import inferED
 path=S/'工况与接头/ED_P4_1_connection/03_补测.json'
 if path.is_file():
  raw=J(path);raw['aux'].pop('slope_K')
  reject('ED_incomplete_aux',lambda:inferED(raw))
  raw=J(path);raw['local_pairs']=8
  reject('ED_wrong_pairs',lambda:inferED(raw))
  raw=J(path);raw['local']['slip_um'][1][1][4]=None
  reject('ED_missing_slip',lambda:inferED(raw))
 raw=J(S/'接头复测/G35_body_R5/03_补测.json');raw['scheme']='EB_35_R5'
 reject('EC_mixed_threshold',lambda:localinfer(raw))
 from siteplan import execute as site_eval
 b=S/'设备参数重标';x0=J(b/'config.json');y0=read_csv(x0,b/'frames.csv')
 reject('different_site_plan',lambda:site_eval(b,x0['scheme'],dict(y0,plan='unknown')))
 reject('different_site_aux',lambda:site_eval(b,x0['scheme'],dict(y0,records={})))
 from aux_records import aggregate
 key='B27_G100_repeat';folder=S/'逐帧'/('微扰单杆_'+key)
 records=rows(folder/'records.csv')
 reject('aux_incomplete',lambda:aggregate(key,records[:-1]))
 reject('aux_duplicate',lambda:aggregate(key,records+[records[-1]]))
 reject('aux_wrong_unit',lambda:aggregate(key,[dict(records[0],unit='K')]+records[1:]))
 reject('aux_nonfinite',lambda:aggregate(key,[dict(records[0],difference='nan')]+records[1:]))
 bad=J(folder/'averages.json');bad['geometry']['repeats_F_T_Z']=[1,1,1]
 reject('repetition_downgrade',lambda:invert(bad))
 for label,key in [('reaction_profile','B34_003'),('multi_reaction_profile','B35_003')]:
  a=J(S/'逐帧'/('反力约束_'+key)/'averages.json')
  a['geometry']['contact']['active']=0
  reject(label,lambda:invert(a))
 for key,org in [('B39_001','B34_003'),('B39_002','B35_003')]:
  x=J(S/'逐帧'/('反力约束_'+key)/'averages.json');ref=J(S/'逐帧'/('反力约束_'+org)/'averages.json')
  assert x['delta_um']==ref['delta_um'] and x['records']==ref['records']
  reject('calibration_'+key,lambda:invert(dict(x,geometry=ref['geometry'])))
 a=J(S/'逐帧/反力约束_B35_003/averages.json')
 del a['records'][next(x for x in a['records'] if x.startswith('z'))]
 reject('missing_moving_support',lambda:invert(a))
 return ok
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('--out',type=Path);a.add_argument('--inputs-only',action='store_true')
 v=a.parse_args()
 if v.out and v.out.exists():raise FileExistsError('Use a new filename.')
 start=time.perf_counter()
 with TemporaryDirectory()as t:
  path=Path(t);x=dict(check_examples())
  x['rejected_inputs']=broken(path)
  if not v.inputs_only:x.update(validate_forecast(path))
  x['complete']=not v.inputs_only
  x['python']=sys.version.split(' ')[0];x['numpy']=np.__version__;x['seconds']=round(time.perf_counter()-start,3)
  print(x)
  if v.out:dum(v.out,x)
if __name__=='__main__':main()
