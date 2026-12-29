"""Offline verification for the query page and frame tables. Uses the same units as invert.py.
Compare against a fresh Node run with --hashes file.json, or use the included registry.
"""
from pathlib import Path
from itertools import product
import argparse,hashlib,json,csv
import numpy as np
from invert import schema
from aux_records import expected
BASE=Path(__file__).resolve().parents[1]
RESULT=BASE/'结果'
def rows(p):
 with Path(p).open('r',encoding='utf-8-sig',newline='') as fp:
  return list(csv.DictReader(fp))
def read(p):
 return Path(p).read_text(encoding='utf-8-sig')
def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frame_rows(d):
 # Reference generator: Python's shortest round-trip repr at 2.5 to 80 kN.
 yield 'load_node1,down_kN,station1,axis,state,repeat1,value_um'
 if 'channel_nodes1' in d:
  channels=list(zip(d['channel_nodes1'],d['channel_axes'],strict=True))
 else:
  channels=list(product(d['stations1'],d['axes']))
 assert len(set(channels))==len(channels) and all(axis in ('X','Y','Z')for _,axis in channels)
 assert len(set(d['load_nodes1']))==len(d['load_nodes1'])
 for j,q in zip(d['load_nodes1'],d['down_kN'],strict=True):
  f=str(int(q))if int(q)==q else repr(q)
  for (status,t,(node,axis)) in product(('healthy','current'),range(1,d['r']+1),channels):
   yield f'{j},{f},{node},{axis},{status},{t},'
def frame_digest(d):
 lines=list(frame_rows(d))
 return dict(records=len(lines)-1,table=hashlib.sha256(('\r\n'.join(lines)+'\r\n').encode('utf-8-sig')).hexdigest())
def check(hashes):
 page=BASE/'方案查询.html'
 h=read(page)
 payload=h.split('id="payload">')[1].split('</script>')[0]
 assert read(BASE/'src/selector.html').replace('__PAYLOAD__',payload)==h
 db=json.loads(payload)
 idx={x['key']:x for x in rows(RESULT/'可调用方案索引.csv')}
 joint={x['key']:x for x in rows(RESULT/'网架_联合指标复核.csv')}
 proof=json.loads(read(hashes))
 assert len(db['models'])==40 and len(idx)==len(db['schemes'])==proof['count']
 assert set(idx)=={v['c']['scheme']for v in db['schemes']}==set(proof['templates'])
 assert set(joint)==set(db['joint'])
 for mid,m in db['models'].items():
  with np.load(BASE/'input'/('G'+mid+'.npz'),allow_pickle=False) as a:
   assert np.array_equal(m['x'],a['x']) and np.array_equal(m['bars'],a['c'])
   assert set(m['fixed'])==set(range(3*len(m['x'])))-set(a['free'].tolist())
   assert m['n']==len(m['x'])-len({i//3 for i in m['fixed']})
 bounds=rows(RESULT/'四十座_站数上下界.csv')
 assert len(bounds)==len(db['bounds'])==320
 for a,b in zip(bounds,db['bounds']):
  assert all(a[k]==x for k,x in b.items())
  assert not b['key'] or b['key'] in idx
 tested=passed=total=aux=physical=0
 layouts=set()
 for v in db['schemes']:
  key=v['c']['scheme'];r=idx[key]
  c=schema(key);delta=c.pop('delta_um')
  assert v['c']==c,key
  g=c['geometry']
  ref=frame_digest(g)
  assert ref==proof['templates'][key],key
  assert ref['records']==v['raw']==int(r['raw'])==2*g['r']*np.size(delta)
  total+=ref['records']
  assert v['aux']==len(c['records'])==int(r['aux'])
  assert v['target']==r['target'] and v['lower']==float(r['R3_lower']) and v['upper']==float(r['false_upper'])
  assert int(v['ok'])==int(r['meets'])==int(v['lower']>=.80 and v['upper']<=.05)
  if 'repeats_F_T_Z' in g:
   assert len(expected(key))==g['independent_pairs_equiv']
   aux+=len(expected(key))
  if v['jointBatch'] is not None:
   batch=[int(r['joint_success']),float(r['joint_H_lower']),float(r['joint_D_lower'])]
   assert v['jointBatch']==batch and (batch[1]>=.95 and batch[2]>=.8)==bool(batch[0]),key
   tested+=1
   if key in joint:
    j=joint[key]
    assert all(db['joint'][key][k]==t for k,t in j.items())
    assert (float(j['joint_H_lower'])>=.95 and float(j['joint_D_lower'])>=.80)==bool(int(j['joint']))
    passed+=int(j['joint'])
   else:passed+=batch[0]
  else:assert not r['joint_success'] and key not in joint
  origin=g.get('calibrated_from',key)
  if origin in db['boundsMap']:
   a=db['boundsMap'][origin];physical+=1
   layouts.add((g['g'],tuple(g['load_nodes1']),frozenset(g['stations1']),g['r']))
   assert list(map(lambda t:int(t[1]),a['loads']))==g['load_nodes1']
   assert {int(t[1])for t in a['channels'] if t[0]=='station'}==set(g['stations1'])
 assert proof['total']==total
 summary=dict(html_sha256=sha(page),frame_register_sha256=sha(hashes),models=len(db['models']),bounds=len(bounds),schemes=len(idx),
  frames=total,independent_differences=aux,condition_evaluated=tested,joint_passed=passed,grid_cross_family=len(joint),
  with_range=physical,range_sources=len(db['boundsMap']),distinct_layouts_with_range=len(layouts))
 print(json.dumps(summary,ensure_ascii=False))
 return summary
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--hashes',type=Path,default=BASE/'核查/逐帧模板摘要.json')
 p.add_argument('--out',type=Path)
 a=p.parse_args()
 report=check(a.hashes)
 if a.out:
  with a.out.open('x',encoding='utf-8')as f:json.dump(report,f,ensure_ascii=False,indent=2)

