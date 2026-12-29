"""Traceable station bounds, deployment geometry and performance index. All comparisons use unrounded inputs."""
from core import *
from collections import defaultdict
def condition(x):return (int(x['g']),float(x['P']),float(x['sigma']),x['axes'],int(x['k']),int(x['r']))
labels={'cyl':'柱面','sphere':'球面','flat':'平板','truss':'桁架'}
def members(x):return ' '.join(str(q)for q in x)
def a_matrix(partial=False,root=True,source=None):
 base=Path(source) if source else T
 bounds=defaultdict(list);tests=defaultdict(list)
 for k in ('envelope','envelope_refined','loadscan','counts_all','counts_anchor')+(('root_counts',) if root and (base/'root_counts.csv').exists()else()):
  for x in rows(base/(k+'.csv')):
   n=int(x['n']);p=int(x.get('p',n));bd=float(x['upper'])
   assert int(x['excluded'])==int(bd<.8)
   bounds[condition(x)].append((p,bd,k))
 for p,s in [(1,'1.25'),(2,'1.25'),(17,'5')]:
  name=f'enum_G100_P10_s{s}_XYZ_p{p}'
  r=J(base/(name+'.json'))
  bounds[100,10.,float(s),'XYZ',4,4].append((p,r['max_upper'],name))
 for tag in (['Across']if partial else ['Across','Other']+(['Extend']if (base/'Extend.csv').exists()else [])):
  for x in rows(base/(tag+'.csv')):tests[condition(x)].append(x)
 data=[];chart=[]
 for P,sigma in [(2.5,1.25),(10.,1.25),(10.,5.),(10.,10.),(50.,1.25),(50.,5.),(80.,1.25),(80.,5.)]:
  subset=[]
  for g in allg:
   key=g,P,sigma,'XYZ',4,4
   b=bounds[key];assert len(b)>=2
   n=max(p for p,_,_ in b);less=[i for i in b if i[1]<.8-1.e-9]
   if less:r=max(less,key=lambda x:(x[0],-x[1]))
   else:r=(0,'','至少一站')
   lo=r[0]+1
   b0=min([v for v in b if v[0]==n],key=lambda u:u[1])
   trial=tests[key];accepted=[v for v in trial if int(v['joint'])]
   chosen=min(accepted,key=lambda t:int(t['p']))if accepted else None
   if chosen:
    assert lo<=int(chosen['p'])
    assert float(chosen['lo'])>=.8 and float(chosen['ahi'])<=.05
   if lo>n:state='全站排除'
   elif chosen:state='最少已定'if int(chosen['p'])==lo else'已检出可行布置'
   elif trial:state='受检布置未通过'
   else:state='仅有必要界'
   best=max(trial,key=lambda x:float(x['lo']))if trial else None
   item=dict(g=g,family=labels[fam(g)],P_kN=P,sigma_um=sigma,k=4,r=4,axes='XYZ',n=n,status=state,
     all_upper=b0[1],all_basis=b0[2],excluded_through=lo-1,proof=r[2],proof_upper=r[1],p_lower=lo if lo<=n else'',
     trials=len(trial),passed=len(accepted),p_valid=chosen['p']if chosen else'',p_pct=100*int(chosen['p'])/n if chosen else'',
     key=chosen['key']if chosen else'',raw=chosen['raw']if chosen else'',overlap=chosen['overlap']if chosen else'',
     R3=chosen['R3']if chosen else'',lo=chosen['lo']if chosen else'',ahi=chosen['ahi']if chosen else'',
     strongest_checked=best['key']if best else'',strongest_lo=best['lo'] if best else'')
   subset.append(item);data.append(item)
  cnt=Counter(r['status']for r in subset)
  good=[a for a in subset if a['key']]
  chart.append(dict(P_kN=P,sigma_um=sigma,excluded=cnt['全站排除'],untested=cnt['仅有必要界'],tried_failed=cnt['受检布置未通过'],confirmed=len(good),
     exact=cnt['最少已定'],**{fam(g):sum(fam(q['g'])==fam(g) for q in good)for g in anchors}))
 if not partial and source is None:
  tab(T/'四十座_站数上下界.csv',data)
  tab(T/'四十座_状态汇总.csv',chart)
 return data,chart
def index(partial=False):
 catalog=[]
 for tag in ['Amin','Axis','Budget','Compare','Across','Other','Extend','B2','B3','B4','B5','B6','B7','B8','B9','B12','B14','B16','B17','B18','B19','B20','B21','B22','B23','B24','B25','B26','B27','B28','B32','B34','B35','B39','A7','A8','A9','A11','A12']:
  if partial and not (T/(tag+'.csv')).exists():continue
  p=J(L/(tag+'.json'));r=rows(T/(tag+'.csv'))
  for d in p['designs']:
   key=d['key'];cond=tag.startswith('B')and tag!='Budget';per=tag in ('A7','A8')
   if not per:
    item=pick(r,key=key);nominal=d.get('frame_sd',d['sigma'])
    lo=float(item['low'if cond else'lo']);hi=float(item['high'if cond else'ahi'])
    meets=int(item['local'if tag=='B39'else'all15'if tag in ('B20','B21','B22','B23','B35')else'all12'if tag in ('B19','B27','B28','B32')else'all6'if cond else'joint']);threshold=item['threshold']
   else:
    q=[a for a in r if a['key']==key];assert len(q)==76
    lo=min(float(a['lo'])for a in q if a['member1']!='0');hi=float(pick(q,member1=0)['hi']);nominal=d['sigma']
    meets=int(all(int(a['met'])for a in q));threshold=f'plans/{tag}.json'
   assert meets==int(lo>=.8 and hi<=.05)
   assert d['k']==len(d['load_nodes1']) and d['p']==len(d['stations1'])
   catalog.append(dict(key=key,g=d['g'],family=labels[fam(d['g'])],target='逐杆'if per else'六工况区间'if tag=='B14'else'受压重标'if tag=='B39'else'受压联合'if tag=='B34'else'受压多支座'if tag=='B35'else'网架联合'if tag in ('B24','B25','B26')else'小幅工况'if tag in ('B27','B28','B32')else'十五工况分组'if tag in ('B22','B23')else'十五工况区间'if tag=='B21'else'十五工况'if tag=='B20'else'十二工况'if tag=='B19'else'六工况'if cond else'总体单杆',
     nominal_cap_kN=max(d['down_kN']) if tag in ('B16','B17') else d['P_kN'],frame_sd_um=nominal,eta=d.get('eta',0.),k=d['k'],r=d['r'],p=d['p'],axes=d['axes'],
     cap_adjustment_mm=d.get('cap_mm',''),peak_actual_kN=max(d['down_kN'])*(1.005 if cond else 1),
     range_warning='超过8mm筛选值，限作统计对照' if tag=='B2' and d['g']==45 else'',
     force_record_sd_pct=d.get('force_sd',.05)if cond else'',temp_record_sd_K=d.get('temp_sd',.05)if cond else'',support_record_sd_um=d.get('support_sd',2.)if cond else'',independent_pairs_equiv=d.get('budget',item['aux'])if cond else 0,
     raw=d.get('raw',d.get('scalar_reads')),aux=item['aux']if cond else 0,common_nodes=len(set(d['load_nodes1'])&set(d['stations1'])),
     meets=meets,R3_lower=lo,false_upper=hi,threshold=threshold,load_nodes1=members(d['load_nodes1']),
     down_kN=members(d['down_kN']),stations1=members(d['stations1']),channels=len(d['channel_nodes1'])if tag in ('A9','A11','A12')else len(d['axes'])*d['p'],
     condition_tested='是'if tag in ('B24','B25','B26','B27','B28','B32','B34','B39')else'',joint_success=item['joint_all'if tag=='B39'else'joint12'if tag in ('B27','B28','B32')else'joint6']if tag in ('B24','B25','B26','B27','B28','B32','B34','B39')else'',
     joint_H_lower=item['healthy_joint']if tag in ('B24','B25','B26','B27','B28','B32','B34','B39')else'',joint_D_lower=item['damage_joint']if tag in ('B24','B25','B26','B27','B28','B32','B34','B39')else'',
     coordinate_list=' '.join(str(x)+v for x,v in zip(d['channel_nodes1'],d['channel_axes']))if tag in ('A9','A11','A12')else'',requires_compressive_check=int(tag in ('B34','B35','B39')),contact_floor_kN=d.get('contact',{}).get('min_Rz_kN',''),limit_span_mm=d.get('contact',{}).get('span_mm',''),source='结果/'+tag+'.csv'))
 tab(T/'可调用方案索引.csv',catalog)
 return len(catalog)
if __name__=='__main__':
 if 'test'in sys.argv:print(a_matrix(True)[1][4])
 else:print(index(),a_matrix()[1])
