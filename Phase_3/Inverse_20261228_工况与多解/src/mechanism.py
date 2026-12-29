"""G35 two-pass displacement and geometry interface. Default: C2c 12 by 144.
The user need not have a GPU or the simulation/test library.
"""
from core import *
from conditions import frozen
from multi import basis
from scipy.special import i0e
import argparse
titles=['无损','仅折减','仅初弯','并存']
def design_path():return ROOT/'input/beam_design.npz'
def export():
 p=J(L/'C2c.json');s=12;h=144;v=p['hs'].index(h)
 f=R/'beam/design.npz';assert digest(f)==p['tables'][f.name]
 a=npz(f)
 file=design_path()
 if not file.exists():store(file,d=a.d,r=a.r,kind=a.kind,X=a.X[:,:,:4])
 b=npz(file);assert all(np.array_equal(getattr(a,k),getattr(b,k))for k in ('r','d','kind')) and np.array_equal(a.X[:,:,:4],b.X)
 ca=J(R/'observed/C2c/p12_cuts.json')
 assert digest(R/'observed/C2c/p12_cuts.json')==J(K/'C2c_动作摘要.json')['actions']['p12_cuts.json']
 spec=dict(s=s,h=h,sd_mm=p['sgeo'],cut=ca['cut'][v],threshold=ca['limit'][v],library=digest(file),source=digest(f),layout=digest(L/'B_layouts.json'))
 dum(ROOT/'input/mechanism.json',spec)
DEFAULT='C2c_12_144'
def rules(key):
 v=J(rule_file('geometry_rules.json'))
 if key not in v:raise ValueError('Choose an identifier in 结果/几何复测方案.csv')
 return v[key]
def template(key=DEFAULT):
 p=rules(key);s=p['s'];h=p['h']
 d=frozen(35,'plus');return dict(scheme=key,g=35,loads1=d['load_nodes1'],down_kN=d['down_kN'],stations1=d['stations1'][:s],
    axes='XYZ',delta_um=[[[None]*3 for _ in range(s)]for j in range(4)],geometry_mm={},
    units=f'每载每状态各四帧。位移填当前均值减健康均值，依次为载位、测站、方向，单位 μm。第二步填 {h} 根杆的杆号和中点相对名义弦线的两向法向坐标，单位 mm。')
class Library:
 def __init__(self,key=DEFAULT):
  self.key=key;p=rules(key)
  assert digest(design_path())==p['library'] and digest(L/'B_layouts.json')==p['layout']
  b=self.b=npz(design_path());z=self.z=basis(frozen(35,'plus'));self.p=p
  scale=p['sd_um']/1.25
  z.sd*=scale;z.W=z.W/scale
  self.W=z.W[:,z.s[:p['s']]].reshape(z.m,-1)
  self.X=b.X[1:].transpose(1,2,0)
  self.prior=np.log(z.w[:,None]/(3*np.bincount(b.kind)[b.kind[1:]][None,:]))-.5*(self.X**2).sum(1)*(self.W**2).sum(1)[:,None]
  self.rad=z.L[:,None]*1000*b.r[None,1:]
  self.grp=[np.flatnonzero(b.kind[1:]==k) for k in (1,2,3)]
 def collapse(self,v):
  return np.column_stack([logsumexp(v[:,i],1)for i in self.grp])
 def run(self,c,private=False):
  p=self.p;z=self.z;b=self.b;templ=template(self.key);s=p['s'];h=p['h']
  if any(c[k]!=v for k,v in templ.items()if k not in ('delta_um','geometry_mm','units')):raise ValueError('The supplied layout is inconsistent with the specified scheme.')
  y=np.asarray(c['delta_um'])
  if y.shape!=(4,s,3)or y.dtype.kind not in 'iuf' or not np.isfinite(y).all():raise ValueError(f'Expected 4 by {s} by 3 finite differences in micrometres.')
  hit=self.W@(y.reshape(4,-1)/(z.sd*1.e6)).T
  ll=self.prior+np.einsum('ijk,ij->ik',self.X,hit)
  score=self.collapse(ll)
  gain=logsumexp(score[:,1:],axis=1)
  order=np.argsort(-gain,kind='stable')[:p['h']]
  out=dict(scheme=self.key,scope=f"G35 单处变化，固定四载及已知工况，位移单帧标准差 {p['sd_um']:.2f} μm，几何每向 {p['sd_mm']:.2f} mm。无载几何偏离不能确定形成时间。",recognition_pass=p['recognition_pass'],risk_pass=p['risk_pass'],requested_members1=(order+1).tolist(),requested_components=2*len(order))
  g=c.get('geometry_mm')
  if not g:
   out['decision']=f'请仅按所列 {h} 根提供两向中点坐标后再判别。缺失不得填零。'
   return out
  if set(g)!=set(str(k+1) for k in order):raise ValueError(f'Provide exactly the {h} rods requested after the displacement stage.')
  G=np.array([g[str(k+1)]for k in order])
  if G.shape!=(len(order),2)or G.dtype.kind not in 'iuf'or not np.isfinite(G).all():raise ValueError('Each requested member requires two numeric coordinates in mm.')
  A=self.rad[order];v=np.linalg.norm(G,axis=1)[:,None]*A/p['sd_mm']**2
  ll[order]+=np.log(i0e(v))+v-.5*(A/p['sd_mm'])**2
  sc=self.collapse(ll);i,j=np.unravel_index(np.argmax(sc),sc.shape)
  val=float(sc[i,j]);alarm=bool(val>p['threshold'])
  residual=max(0.,val);cut=np.array(p['cut']);health=residual<=cut[0]+1.e-8
  accepted=residual-sc<=cut[1:]+1.e-8
  unique=(not health and accepted.sum()==1)
  def member(t,k):
   ix=self.grp[k];loc=ix[ll[t,ix].argmax()]+1
   return dict(member1=int(t+1),ends1=(z.c[t]+1).tolist(),kind=titles[k+1],loss=float(b.d[loc]),bow_ratio=float(b.r[loc]),score=float(sc[t,k]))
  ids=np.argsort(-sc.max(1),kind='stable')[:3]
  out.update(score=val,threshold=p['threshold'],alarm=alarm,nominal_kept=bool(health),n_models=int(accepted.sum()+health),
    check=[member(t,sc[t].argmax())for t in ids] if alarm else[],
    decision='可核查该单处修正建议，尚未确定初弯的形成历史和方向。' if unique and alarm else'保留名义模型，未得到唯一且已报警的解释。',
    proposal=member(i,j)if unique and alarm else None)
  out['retained']=[member(int(u),int(v))for u,v in zip(*np.where(accepted))]
  if not out['recognition_pass'] or not out['risk_pass']:
   out['decision']='至少一项检验未通过。返回对照试验的原提议供诊断，保留名义模型。'
  if private:return out,(sc,ll,order)
  return out
if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--template',nargs='?',const=DEFAULT);g.add_argument('--input',type=Path);p.add_argument('--out',required=True,type=Path)
 a=p.parse_args()
 if a.out.exists():raise FileExistsError('Use a new output path.')
 if a.template:res=template(a.template)
 else:
  c=J(a.input);res=Library(c['scheme']).run(c)
 dum(a.out,res)
 print(a.out.name)

