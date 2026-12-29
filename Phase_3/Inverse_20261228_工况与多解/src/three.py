"""G100 on CPU. One observation at 3 or 9 stations. No truth, training data, or GPU needed.
Given a new output, write the exact template with --template 3 or --template 9, or infer from
--input FILE [--raw FRAMES.csv]. Preserve all retained supports when --sets is supplied.
"""
from c3core import *
from invert import flags,read_csv
import argparse
def template(p):
 d=scheme(p);a=setting(d)
 geometry={k:d[k]for k in ('g','stations1','load_nodes1','down_kN','r','axes','sigma','eta','frame_sd')}
 return dict(scheme=d['key'],geometry=geometry,sha256=J(ROOT/'input/hashes.json')['100'],
   units='正 Z 向上。位移填当前均值减去同载健康均值，以 μm 计。力偏差单位为百分点，温度为 K，竖向支座为 μm。',
   order='载位、测站、方向。工况记录为两状态的参数差，每项均需实测。也可保留位移空值并随附逐帧 CSV。',
   delta_um=np.full((a.q,p,3),None,dtype=object).tolist(),records=dict.fromkeys(a.names))
def unpack3(c):
 if c.get('scheme')not in ('C3_p3','C3_p9'):raise ValueError('C3_p3 or C3_p9 only.')
 p=int(c['scheme'][-1]);t=template(p)
 if any(t[k]!=c.get(k)for k in ['geometry','sha256']):raise ValueError('Measurement layout or model mismatch.')
 if set(c['records'])!=set(t['records']):raise ValueError('Wrong set of auxiliary channels.')
 b=np.array([c['records'][k]for k in t['records']]);v=np.asarray(c['delta_um'])
 if v.shape!=(8,p,3)or b.shape!=(15,) or any(a.dtype.kind not in 'iuf' or not np.isfinite(a).all()for a in (v,b)):
  raise ValueError('Use finite inputs only. Check dimensions, units and missing values.')
 g=t['geometry']
 return p,v.astype(float).reshape(1,-1)/(g['sigma']*np.sqrt(2/g['r'])),b.astype(float)[None]
def infer3(c,sets=False,z=None):
 p,y,b=unpack3(c)
 if z is None:z=prepare3(p)
 assert len(z.s)==p
 rules=J(rule_file('C3_rules.json'))
 if rules['config_sha256']!=digest(L/'C3.json'):raise ValueError('Changed protocol. Recalibrate.')
 cut=np.array(rules['p'+str(p)]['cut'])
 v=project3(z,y,b);f,d=score3(z,v,J(L/'C3.json')['loops'])
 i=int(np.argmax(f[0]));loss=d[:,i]
 ok=f[0]+cut[z.card]>=f[0,i]-1.e-8
 keys=np.flatnonzero(ok);rank=keys[np.argsort(-f[0,keys],kind='stable')]
 def members(j):return (z.catalog[j,:z.card[j]]+1).tolist()
 def detail(j):return dict(members1=members(j),dhat=d[0,j,:z.card[j]].tolist(),score=float(f[0,j]))
 alarm=bool(not ok[0]);common=[m for m in members(i)if (z.catalog[keys]==m-1).any(1).all()]
 r,t=post(z,z.catalog[[i]],loss,y,b);guard=bool(r[0]>z.limit)
 a=detail(i)
 tentative=[dict(member1=m,d_hat=a['dhat'][a['members1'].index(m)])for m in common]if not guard else[]
 decision=('残差较大，核对观测与未建模因素，暂缓修正。'if guard else
   '无损仍可解释，保留原模型。'if not alarm else '多组候选间无共有杆，保留原模型。'if not common else
   '仅列出共有杆和首选组内的折减估计。仍须核对幅值、工况和换载结果。')
 answer=dict(scheme=c['scheme'],model=c['sha256'],raw_displacement_count=y.size*16,extra_condition_values=b.size,
   scope='固定模型 G100 的数值推断，候选仅含零至三根杆的轴向折减。首选组最多列三根。未建立选后幅值保证。',
   n_evaluated=len(z.catalog),n_kept=len(keys),alarm=alarm,common1=common,best=a,
   threshold_by_size=cut.tolist(),representatives=[detail(j)for j in rank[:5]],
   auxiliary_flags=flags(b[0],z.b.names,z.b.tau,z.q),refitted=dict(zip(z.b.names,t[0])),
   r2=r[0],limit=z.limit,model_mismatch=guard,proposal=tentative,decision=decision,
   note='候选集用于保留多解。按得分列前五组解释，交集计及全部入集解释。可用 --sets 另存全部入集组合。未自动修改任何模型。')
 if sets:answer['retained']=[detail(j)for j in rank]
 return answer
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);s=a.add_mutually_exclusive_group(required=True)
 s.add_argument('--input',type=Path);s.add_argument('--template',type=int,choices=[3,9])
 a.add_argument('--out',type=Path,required=True);a.add_argument('--raw',type=Path);a.add_argument('--sets',action='store_true')
 p=a.parse_args()
 if p.out.exists():raise FileExistsError('Use a new output path.')
 if p.template:
  assert not p.raw and not p.sets
  result=template(p.template)
 else:
  cfg=J(p.input);result=infer3(read_csv(cfg,p.raw)if p.raw else cfg,p.sets)
 dum(p.out,result);print(p.out.name,result.get('decision','template'))
