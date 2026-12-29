"""Rerun fixed protocols in a NEW folder, from nominal models. Large programs have to be requested explicitly.
Use --list to see partitions. Accuracy is assessed with count comparisons, not matching runtime or binary GPU rounding.
"""
import argparse,os,sys,shlex,subprocess,hashlib,json,csv,shutil,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def basic(tag):return f'formal infer:{tag} grade:{tag}'
groups={
 'examples':['validation --out @/examples.json'],
 'examples-generate':['calibration_example','interface_cases'],
 'nominal':['nominal build','conditions'],
 'forecasts':['forecast_cases','forecast_cases --joint3'],
 'rate-check':['rate_check --out @/intervals.csv'],
 'experiment-check':['bcheck','conditions','cverify','repeats_check'],
 'A-min':[basic('Amin')],
 'A-scan':[basic(k)for k in ('Across','Other','Extend')],
 'A-comparison':[basic(k)for k in ('Axis','Compare','Budget')],
 'A-bound':['envelope','clipped','loadscan','bounds full count','tight enum','precision','npcheck'],
 'A-every':['every_trial','a8_trial','dual_validate'],
 'A-counts':['root_matrix --from-fixed'],
 'A-frontier':['every','guarantee_check','frontier','frontier_more','dual_validate','frontier_check'],
 'A-channel-bound':['channel_bounds mixed3 Z4','channel_scan 4','common_test','upper_recheck'],
 'A-channels':['channel_trial','two_five','vertical_only','channel_family'],
 'B-base':['brun'],
 'B-stations':['nested B2 B3','disjoint run'],
 'B-force':['limit_test B5 B6','replicate','reconfirm','repeats_check'],
 'B-loads':['b9trial'],
 'B-bound':['practical_bound','root_check','b11','b11_check'],
 'B-two':['b12'],
 'B-mismatch':['limit_test B5','b12','b13'],
 'B-limits':['b15','b16','b16 --supplement'],
 'B-infill':['b18'],
 'site':['siteplan --config plans/site.json --new @/site','sitecase @/site @/case'],
 'B-range':['b14','b14post'],
 'B-supports':['b19','b19post'],
 'B-records':['b20','b20post'],
 'B-all-range':['b21','b21post','b21_strata'],
 'B-strata-bound':['strata_bounds','strata_necessary','strata_shift_mc','strata_crosscheck','strata_individual','strata_caps'],
 'B-strata':['strata_test B22','strata_post B22'],
 'B-light':['strata_test B23','strata_post B23'],
 'B-grid-bound':['grid_certificate','grid_verify_bound'],
 'B-more-bound':['grid_bound_more'],
 'B-grid':['grid_confirm','grid_post B24','paired_grid'],
 'B-long':['grid_long_check','grid_long','grid_post B25'],
 'B-short':['grid_short','grid_post B26'],
 'B-weak':['weak','weak_run','weak_check'],
 'B-assisted':['force_upper','response_run','response_check','response_pair'],
 'B-enumeration':['grid_discrete','discrete_check','grid_twoload','grid_fourload','discrete_refine','grid_schedule','station_certify','discrete_final'],
 'B-force-budget':['force_budget','force_budget_check'],
 'B-force-correlation':['force_correlation','force_correlation_check'],
 'B-weak-stations':['minweak_test','minweak_check'],
 'B-ranges':['ranges','ranges_check','contact_ranges'],
 'B-contact-selection':['contact_search','contact_search flat'],
 'B-contact':['contact_trial','grid_post B34'],
 'B-contact-multi':['contact_multi','contact_multi_check'],
 'B-contact-bounds':['contact_bound','contact_limit','contact_bound_check'],
 'B-contact-trend':['trend_limit','trend_check'],
 'B-contact-heat':['heat_limit','heat_check --all'],
 'B-contact-close':['trend_recheck','trend_recheck_verify'],
 'B-contact-joint':['contact_joint','contact_joint_check'],
 'grid-summary':['group_summary'],
 'C-pairs':['cfull','load_more','severity','shared_rates','outsider'],
 'C-conditions':['combined_trial'],
 'C-triple':['c3trial','c3post'],
 'C-joint':['c4pipeline --skip-smoke','c4post'],
 'C-mechanism':['bowrun','survey','joint_bow','bow_repeat','geometry_post'],
 'beam-check':['blib'],
 'equivalence':['equivalence'],
 'local-pairs':['local_pairs','pair_checks --ec','joint_demo --ec'],
 'joint-search':['joint_aux_trial --pilot','joint_aux_search'],
 'joint-conditions':['joint_aux_trial','pair_checks --ed','joint_demo'],
 'local-retest':['local_trial','local_check','local_demo'],
 'check-C3':['c3trial test'],
 'check-C4':['c4trial --quick','c4grade --quick'],
 'check-E':['combined_trial test'],
 'check-B':['btrial test','bgrade test']
}
def sha(f):
 h=hashlib.sha256()
 with f.open('rb')as p:
  for chunk in iter(lambda:p.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
def run():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--list',action='store_true')
 a.add_argument('--group',choices=list(groups));a.add_argument('--new',type=Path)
 a.add_argument('--device',choices=['cpu','cuda']);a.add_argument('--threads',type=int,default=3)
 p=a.parse_args()
 if p.list or not p.group:
  for key,parts in groups.items():print(key,' | '.join(parts))
  return
 if not p.new or p.threads<1:a.error('Use an unused --new path and a positive thread count.')
 dest=p.new.resolve()
 if dest==root or dest.exists():raise FileExistsError('Use a different, new directory for every run.')
 dest.mkdir(parents=True,exist_ok=False)
 env=os.environ.copy()
 env.update(P3_OUT=str(dest),PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
 if p.device:env['P3_DEVICE']=p.device
 for name in ['P3_CPU','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:env[name]=str(p.threads)
 seed_dir=dest/'核查';seed_dir.mkdir()
 if p.group=='C-mechanism':
  src=root/'input/beam'
  checks=js(root/'plans/C2d.json')['tables']
  assert all(sha(src/f)==value for f,value in checks.items())
  shutil.copytree(src,dest/'run/beam');save(seed_dir/'C2_梁核结果摘要.json',checks)
 state=dict(group=p.group,python=sys.version.split()[0],threads=p.threads,device=p.device or 'auto',steps=[],
            plans={f.name:sha(f)for f in sorted((root/'plans').glob('*'))if f.is_file()})
 fixed={'B-short':['B26_短载序预选.csv'],'B-grid-bound':['B24_网架下界搜索.csv'],'B-strata-bound':['B22_支座混合选择.csv','B22_三站分组必要界.csv'],'B-long':['B25_站数预选.csv','B25_方案固定.csv']}
 if p.group in fixed:state['fixed_prerequisites']={'核查/'+s:sha(root/'核查'/s)for s in fixed[p.group]}
 if p.group=='B-enumeration':
  state['fixed_prerequisites']={'结果/'+s:sha(root/'结果'/s)for s in ('B24_bound.csv','B25_bound.csv')}
 pre={'B-ranges':['结果/B15_energy.csv','核查/B19_四处支座.csv','结果/B33_nodes.csv'],
   'B-contact-selection':['结果/B33_nodes.csv'],
   'B-contact':['核查/B34_平板搜索.csv','核查/B34_桁架搜索.csv','结果/B33_nodes.csv'],
   'B-contact-multi':['核查/B35_桁架搜索.csv','结果/B33_nodes.csv'],
   'B-contact-bounds':['结果/B33_nodes.csv','结果/B35_rates.csv'],
   'B-contact-trend':['结果/B33_nodes.csv','结果/B35_rates.csv'],
   'B-contact-heat':['结果/B33_nodes.csv'],
   'B-contact-close':['结果/B33_nodes.csv','核查/受压桁架_趋势上界.csv'],
   'B-contact-joint':['结果/B39.csv','plans/B34.json','plans/B35.json']}
 if p.group in pre:state['fixed_prerequisites']={s:sha(root/s)for s in pre[p.group]}
 if p.group=='A-counts':
  state['fixed_prerequisites']={f.name:sha(f)for f in sorted((root/'结果').glob('*'))if f.stem in ('envelope','envelope_refined','loadscan','counts_all','counts_anchor','Across','Other','Extend') or f.name.startswith('enum_G100_')}
 st=dest/'trace.json';save(st,state)
 for i,step in enumerate(groups[p.group]):
  name,*args=shlex.split(step)
  args=[x.replace('@/',str(dest)+os.sep)for x in args]
  file=root/f'src/{name}.py'
  log=dest/f'{i:02}_{name}.txt'
  info=dict(script=file.name,sha256=sha(file),args=args,stdout=log.name)
  state['steps'].append(info);save(st,state);t=time.perf_counter()
  print(name,'started; progress in',log,flush=True)
  with log.open('xb') as fp:
   r=subprocess.run([sys.executable,'-B','-u',str(file),*args],cwd=root,env=env,stdout=fp,stderr=subprocess.STDOUT)
  info.update(code=r.returncode,seconds=round(time.perf_counter()-t,3));save(st,state)
  if r.returncode:
   print(log.read_text(encoding='utf8',errors='replace')[-1600:])
   raise SystemExit(r.returncode)
  print(file.name,'complete',info['seconds'],flush=True)
 state['comparisons']=compare(dest);state['complete']=True
 state['differences']=[k for k,v in state['comparisons'].items() if v.get('outside_tolerance',0) or v['rows']!=v['reference'] or v.get('columns_differ')]
 save(st,state)
 for k,v in state['comparisons'].items():print(k,v)
 if state['differences']:print('Review tables differing from reference before interpreting',state['differences'])

def certificate_compare(dest,reg,ref):
 """Check the independent digests first. A different byte stream is never treated as identical."""
 import numpy as np
 assert reg['file']==ref['file']
 left=dest/'核查'/reg['file'];right=root/'核查'/ref['file']
 assert sha(left)==reg['sha256']and sha(right)==ref['sha256']
 diff={};ok=True
 with np.load(left,allow_pickle=False)as a,np.load(right,allow_pickle=False)as b:
  assert set(a.files)==set(b.files)
  for k in a.files:
   if np.array_equal(a[k],b[k]):continue
   if a[k].shape!=b[k].shape or a[k].dtype.kind!='f' or b[k].dtype.kind!='f':
    diff[k]='different';ok=False;continue
   d0=float(np.max(abs(a[k]-b[k])))
   diff[k]=d0;ok=ok and d0<=1.e-11
 return dict(file=reg['file'],run_sha256=reg['sha256'],reference_sha256=ref['sha256'],changes=diff,numerically_equal=ok)
def re_integer(a,b):return a.lstrip('+-').isdigit() and b.lstrip('+-').isdigit()
def compare(dest):
 out={}
 def load(f):
  with f.open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
 files=[(i,root/'结果'/i.name) for i in sorted((dest/'结果').glob('*.csv'))]
 files+=[(dest/'site'/n,root/'示例/设备参数重标'/n) for n in ('limits.csv','rates.csv','summary.csv') if (dest/'site'/n).exists()]
 if (dest/'trace.json').exists()and js(dest/'trace.json')['group']=='experiment-check':
  files.extend((f,root/'核查'/f.name.replace('_cpu.csv','_cuda.csv'))for f in sorted((dest/'核查').glob('*.csv')))
 for new,old in files:
  if not old.exists():old=root/'input/smoke'/new.name
  if not old.exists():continue
  v=load(new);ref=load(old);r=out[new.name]=dict(rows=len(v),reference=len(ref),sha_equal=sha(new)==sha(old))
  if len(v)!=len(ref) or not v:continue
  r['columns_differ']=set(v[0])!=set(ref[0])
  ok=0;maxdif=0.;num=0;small=0.;fields=set()
  for x,y in zip(v,ref):
   for k,val in y.items():
    if val==x.get(k):continue
    if k=='sha256' and new.name in ('B24_bound.csv','B25_bound.csv','B29_schedule.csv','B29_pair.csv','B29_four.csv'):
     check=certificate_compare(dest,x,y)
     r.setdefault('changed_certificates',[]).append(check)
     if check['numerically_equal']:continue
    try:
     a,b=float(val),float(x[k])
     if re_integer(val,x[k]) and val!=x[k]:
      ok+=1;fields.add(k);continue
     if abs(a-b)<=max(1.e-8,1.e-7*abs(a)):num+=1;small=max(small,abs(a-b));continue
     maxdif=max(maxdif,abs(a-b))
    except (ValueError,KeyError,TypeError):pass
    ok+=1;fields.add(k)
  r.update(outside_tolerance=ok,within_tolerance=num,max_abs_difference=max(small,maxdif),differing_fields=sorted(fields))
 return out
if __name__=='__main__':run()

