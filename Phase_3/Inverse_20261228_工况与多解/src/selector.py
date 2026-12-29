"""Generate a fully offline inspection page. The same templates can be created with invert.py."""
from core import *
from invert import schema
import sys
def limits(fn,partial):
 def compress(t):
  return [t[w] for w in ('output','node1','axis','unit','nominal_min','nominal_max','min_value','max_value','span_with_zero','max_abs_change','low_slot1','low_member1','high_slot1','high_member1')]
 bounds={}
 for tag in ('B33','受压布置'):
  for t in rows(fn/(tag+'.csv')):
   key=t['key'];assert key not in bounds
   bounds[key]=dict(summary=t,loads=[],channels=[])
  for t in rows(fn/(tag+'_loads.csv')):
   bounds[t['key']]['loads'].append([t[w] for w in ('slot1','load1','down_min_mm','down_max_mm','nominal_min_Rz_kN','min_Rz_kN','max_Rz_kN','station_abs_mm','station_delta_mm','max_abs_stress_MPa')])
  for t in rows(fn/(tag+'_channels.csv')):
   bounds[t['key']]['channels'].append(compress(t))
 assert len(bounds)==105 and sum(len(t['channels'])for t in bounds.values())==11342
 assert sum(len(t['loads'])for t in bounds.values())==1429
 for key,b in bounds.items():
  assert len(b['loads'])==int(b['summary']['k']) and b['channels']
 joint={}
 for t in rows(fn/'受压桁架_最终联合区间.csv'):
  a=joint.setdefault(t['key'],[0,1]);a[0]=max(a[0],float(t['hiH']));a[1]=min(a[1],float(t['loD']))
 nodes={}
 for t in rows(fn/'B33_nodes.csv'):
  group=t['g']+'_'+t['active'];a=nodes.setdefault(group,[0,0,0])
  a[0]+=1;a[1]+=int(t['nominal_ok']);a[2]+=int(t['any_ok'])
 pairs={}
 if (fn/'B39.csv').exists():
  for d in J(ROOT/'plans/B39.json')['designs']:
   pairs[d['key']]=d['source'];pairs[d['source']]=d['key']
   origin=pick(J(ROOT/('plans/'+d['source'][:3]+'.json'))['designs'],key=d['source'])
   assert all(d[w]==origin[w]for w in ('load_nodes1','stations1','contact','r','sigma','frame_sd','eta','down_kN'))
 else:assert partial
 proof3=max(float(y["worst"])for y in rows(fn/"受压桁架_三站温变排除.csv")[-1:])
 proof5=max(float(y["upper"])for y in rows(fn/"受压桁架_五站复核汇总.csv"))
 return dict(proof3=proof3,proof5=proof5,boundsMap=bounds,contactJoint=joint,allowed=nodes,calibrationPairs=pairs)
def supplement(fn,partial):
 b=fn
 if partial and not (fn/'网架_联合指标复核.csv').exists():b=D/'_qa/gridtrial2'
 j={x['key']:x for x in rows(b/'网架_联合指标复核.csv')}
 grids=rows(b/'网架_等读数站数界限.csv')
 conditions=J(ROOT/'plans/B21.json')['conditions']
 arr=rows(fn/'B21_strata.csv')
 blocks={};m={};meta=[]
 roles=['upper_chord','lower_chord','web']
 def add(key,v):
  sc=v['scenario'];a=blocks.setdefault(key,{}).setdefault(sc,[None]*9)
  ix=roles.index(v['role'])*3+int(v['d_min_pct'])//5-2
  assert a[ix] is None
  a[ix]=[float(v['lo']),float(v['rate']),float(v['hi']),int(v.get('hits',v.get('count'))),int(v['n'])]
 for a in arr:
  if a['group']=='cell':add('B21_001',a)
  if a['group']=='member'and a['scenario']=='clean':
   mi=int(a['member1']);assert mi==len(meta)+1
   meta.append([roles.index(a['role']),int(a['start1']),int(a['end1']),int(a['hits']),int(a['n']),int(a['no_alarm']),int(a['alarm_miss']),float(a['hi'])])
 assert len(meta)==75
 for tag in ['B22','B23']:
  if partial and not (fn/(tag+'_strata.csv')).is_file():continue
  for a in rows(fn/(tag+'_strata.csv')):
   if a['measure']=='hit':add(a['key'],a)
  for a in rows(fn/(tag+'_members.csv')):
   assert a['scenario']=='clean'
   mi=int(a['member1']);idx=mi-1
   assert meta[idx][:3]==[roles.index(a['role']),int(a['start1']),int(a['end1'])]
   lo=int(a['d_min_pct']);dest=m.setdefault(a['key'],[[None]*3 for _ in range(75)])[idx]
   dest[lo//5-2]=[int(a['hits']),int(a['n'])]
 for key,vals in blocks.items():
  assert set(vals)==set(conditions)and all(all(v)for v in vals.values())
  if key!='B21_001':assert all(all(u)for u in m[key])
 if not partial:assert len(blocks)==6 and len(j)==63 and len(grids)==33
 weak=rows(fn/'B27_rates.csv')if (fn/'B27_rates.csv').is_file()else[]
 if (fn/'B28_rates.csv').is_file():weak+=rows(fn/'B28_rates.csv')
 if (fn/'B32_rates.csv').is_file():weak+=rows(fn/'B32_rates.csv')
 if not partial:assert len(weak)==768
 return dict(**limits(fn,partial),forceChoices=rows(fn/'B30.csv'),forceEach=rows(fn/'B30_each.csv'),forceCorr=rows(fn/'B31.csv'),forceBound=rows(fn/'B28_force_bound.csv'),weak=weak,forcePower=rows(fn/'B27_power.csv'),joint=j,grids=grids,scenario=conditions,blocks=blocks,rods=meta,rodCounts=m)
def write(partial=False):
 fn=ROOT/'结果'
 idx=rows(fn/'可调用方案索引.csv')
 extra=supplement(fn,partial)
 bds=rows(fn/'四十座_站数上下界.csv')
 assert len(bds)==320 and len(idx)==len(set(x['key']for x in idx))
 gg={};tt=[]
 for g in allg:
  v=base_model(g);N=len(v.x);fixed=[int(x)for x in np.setdiff1d(np.arange(3*N),v.free)]
  r=next(x for x in bds if x['g']==str(g))
  assert N-len(set(i//3 for i in fixed))==int(r['n'])
  gg[str(g)]=dict(f=r['family'],n=int(r['n']),x=v.x.tolist(),bars=v.c.tolist(),fixed=fixed)
 for r in idx:
  c=schema(r['key']);g=c['geometry']
  assert str(c['scheme'])==r['key'] and str(g['g'])==r['g']
  assert r['stations1']==' '.join(map(str,g['stations1']))
  assert r['load_nodes1']==' '.join(map(str,g['load_nodes1']))
  assert int(r['raw'])==2*g['r']*np.size(c['delta_um']) and int(r['aux'])==len(c['records'])
  assert (int(r['meets'])==1)==(float(r['R3_lower'])>=.80 and float(r['false_upper'])<=.05)
  if r['key']in extra['joint']:
   t=extra['joint'][r['key']]
   assert r['joint_success']==t['batch_joint'] and r['meets']==t['batch_pass']
  c.pop('delta_um')
  if r['key'] in extra['boundsMap'] or r['key'].startswith('B39_'):
   u=extra['boundsMap'][g.get('calibrated_from',r['key'])]
   assert g['load_nodes1']==[int(y[1]) for y in u['loads']]
   assert set(g['stations1'])=={int(j[1])for j in u['channels'] if j[0]=='station'}
  tt.append(dict(c=c,threshold=r['threshold'],target=r['target'],upper=float(r['false_upper']),lower=float(r['R3_lower']),ok=int(r['meets']),
    jointBatch=[int(r['joint_success']),float(r['joint_H_lower']),float(r['joint_D_lower'])] if r['joint_success']!=''else None,
    common=int(r['common_nodes']),raw=int(r['raw']),aux=int(r['aux']),P=float(r['nominal_cap_kN']),sd=float(r['frame_sd_um']),rho=float(r['eta']),source=r['source']))
 keep=('g','P_kN','sigma_um','status','excluded_through','p_lower','all_upper','p_valid','key','strongest_checked','trials','lo','ahi','proof','proof_upper','raw','all_basis')
 bds=[{k:r[k]for k in keep}for r in bds]
 if not partial:
  assert set(extra['blocks'])|set(extra['joint'])<={r['key']for r in idx}
  assert all([int(x)+1 for x in gg['100']['bars'][i]]==v[1:3]for i,v in enumerate(extra['rods']))
 payload=json.dumps(dict(models=gg,schemes=tt,bounds=bds,**extra),ensure_ascii=False,separators=(',',':'),allow_nan=False)
 assert '</' not in payload
 text=read(ROOT/'src/selector.html')
 assert text.count('__PAYLOAD__')==1
 out=(D/'_qa/selector_preview.html'if partial else D/'方案查询.html')
 out.write_text(text.replace('__PAYLOAD__',payload),encoding='utf8')
 print(out.name,len(tt),len(gg),len(bds),out.stat().st_size)
if __name__=='__main__':write('preview'in sys.argv)
