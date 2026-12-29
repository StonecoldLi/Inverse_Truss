"""Conditional design for a new equipment menu on the four reference structures.
Usage: python src/siteplan.py --config plans/site.json --new site01
       python src/siteplan.py --use site01 --key K8_R8_P3 --input data.json [--raw frames.csv] --out new.json
All displacements are in micrometres in observations, millimetres in the limit.
No external load device is operated. Only the specified distribution is evaluated.
"""
from core import *
import argparse
from field import indices1
from design import greedy,swaps,objective,numc
from envelope import inputs,compute,fast
from b15 import setup
from conditions import setting,obs,cases,verify,scenarios
from invert import read_csv,conditional,flags,parameters
from tie_rule import breaks

def limits(m,cfg,ld):
 # Conservative time envelope |T0 + a Ta| <= 1.60 K at every load location.
 z=setup(model(m.g));a=z.m;q=len(ld)
 u,n=direct(a,forces(a,ld,1.))
 B=np.c_[n,z.N]
 Y=np.vstack([np.c_[u,z.U]*1000,B/a.A[:,None]*1.e-6])
 C=np.vstack([a.V*1000,z.Q*z.w[:,None]/z.w[None,:]/a.A[:,None]*1.e-6])
 b=np.r_[np.full(len(a.free),cfg['displacement_mm']),np.full(a.m,cfg['nominal_stress_MPa'])]
 cap0=np.minimum(cfg['actual_max_kN']/1.005,m.limit[ld])
 mag=.25/(1.-.25*a.rho);v=cap0.copy()
 def profile(i):
  v=Y if i<0 else Y+np.outer(C[:,i]*mag[i],B[i])
  extra=1.60*abs(v[:,q])+.65*abs(v[:,q+1])+100.*abs(v[:,q+2:]).max(1)
  return abs(v[:,:q])*1.005,extra
 for j in range(-1,a.m):
  f,e=profile(j)
  if np.any(e>b):raise ValueError('Environmental envelope already exceeds at least one response limit at zero force.')
  v=np.minimum(v,((b-e)[:,None]/np.maximum(1.e-22,f)).min(0))
 nom=np.floor(100*v)/100;worst=np.zeros((2,q));worst[0]=.1
 for j in range(-1,a.m):
  f,e=profile(j);vals=f*nom+e[:,None]
  assert np.all(vals<=b[:,None]+1.e-9)
  worst=np.maximum(worst,np.stack([vals[:len(u)].max(0),vals[len(u):].max(0)]))
 assert (nom*1.005<=cfg['actual_max_kN']+1.e-12).all()
 val=np.zeros(len(m.nodes));val[ld]=nom
 audit=[dict(node1=int(m.nodes[l])+1,nominal_kN=nom[j],peak_kN=nom[j]*1.005,
   max_abs_mm=worst[0,j],max_abs_MPa=worst[1,j],kept=int(nom[j]>0))for j,l in enumerate(ld)]
 return val,audit
def choose(m,A,B,lp,sp,k,p,separate):
 # Always keep enough room for the other group. If pools overlap, reserve the best
 # station-only sites first in a second direction of search.
 W=m.w;C=A/(numc(m)*(1-.175*m.rho)**2);best=-1.;plan=None
 def take(t,pool,r):
  if len(pool)<r:raise ValueError('Insufficient room for this layout')
  return pool[swaps(t[pool],W,greedy(t[pool],W,r),4,min(r,8))]
 def remain(pool,used):return np.setdiff1d(pool,used)if separate else pool
 def first(t,pool,r,other,n):
  # Separate groups with a quota on jointly usable nodes.
  sel=take(t,pool,r)
  if len(remain(other,sel))>=n:return sel
  forced=np.setdiff1d(pool,other);j=r+n-len(other)
  seed=take(t,forced,j)
  return pool[greedy(t[pool],W,r,np.searchsorted(pool,seed))]
 for v in [.25,1.,4.]:
  for reverse in [False,True]:
   if reverse:
    s=first(C*B[lp].sum(0)/v,sp,p,lp,k)
    l=take(B*C[s].sum(0)/v,remain(lp,s),k)
   else:l=first(B*C[sp].sum(0)/v,lp,k,sp,p)
   for step in range(4):
    s=take(C*B[l].sum(0)/v,remain(sp,l),p)
    l=take(B*C[s].sum(0)/v,remain(lp,s),k)
    q=objective(C[s].sum(0)*B[l].sum(0),W)
    if q>best:best=q;plan=np.sort(s),np.sort(l)
 return plan
def positive(x):return isinstance(x,(int,float))and not isinstance(x,bool)and math.isfinite(x)and x>0
def positive_int(x):return type(x)is int and x>0
def config(c):
 expected=set('g actual_max_kN displacement_mm nominal_stress_MPa sigma_um eta force_sd_pct temp_sd_K support_sd_um disjoint axes menus stream ncal nh nd'.split())
 if set(c)-{'allowed_load_nodes1','allowed_station_nodes1'}!=expected:raise ValueError('Use plans/site.json as the input schema.')
 if c['g']not in anchors or type(c['g'])is not int or type(c['disjoint'])is not bool or c['axes']not in ['XYZ','Z']:
  raise ValueError('Expected one of G25/35/45/100, disjoint=true/false and axes=XYZ/Z.')
 for name in 'actual_max_kN displacement_mm nominal_stress_MPa sigma_um force_sd_pct temp_sd_K support_sd_um'.split():
  if not positive(c[name]):raise ValueError(name)
 if not .1<=c['displacement_mm'] or not 0<=c['eta']<=1:raise ValueError('Limits or correlation invalid')
 if not positive_int(c['stream']) or not all(type(c[p])is int and c[p]>=0 for p in ('ncal','nh','nd')):raise ValueError('Check seed and sample counts.')
 if 0<sum(c[p]for p in ('ncal','nh','nd'))and min(c[p]for p in ('ncal','nh','nd'))<100:
  raise ValueError('Select all 0 for planning only or at least 100 each for a numerical test.')
 if not isinstance(c['menus'],list)or not c['menus']:raise ValueError('Supply at least one menu.')
 keys=[]
 for x in c['menus']:
  if set(x)!={'k','r','stations'}or not positive_int(x['k'])or not positive_int(x['r'])or x['k']<2:raise ValueError('At least two load positions are needed for the trend.')
  if not x['stations']or not all(positive_int(i)for i in x['stations']):raise ValueError('Specify station numbers.')
  keys.extend((x['k'],x['r'],i)for i in x['stations'])
 if len(keys)!=len(set(keys)):raise ValueError('Duplicate layout controls')
 return keys
def design(c):
 menus=config(c);m=stage(c['g']);pool=len(m.nodes)
 lp=np.sort(indices1(m,c.get('allowed_load_nodes1')))
 sp=np.sort(indices1(m,c.get('allowed_station_nodes1')))
 H=fast(m)
 if len(lp)<2 or not len(sp):raise ValueError('Requested allowable node pools are empty or too small')
 P=c['actual_max_kN'];values,audit=limits(m,c,lp)
 feasible=lp[values[lp]>0]
 res=[];specs={}
 eta=c['eta'];sd=c['sigma_um'];ax=c['axes'];separate=c['disjoint']
 for k,r,p in menus:
  key=f'K{k}_R{r}_P{p}'
  row=dict(key=key,p=p,k=k,r=r,raw=2*k*r*p*len(ax),eligible=pool)
  res.append(row)
  if len(sp)<p or len(feasible)<k or separate and len(np.union1d(feasible,sp))<p+k:
   row['status']='可用载点或站位不足';continue
  A,Bmax=inputs(m,P/1.005,sd,r,ax,eta)
  bd=min(compute(m,A[sp],Bmax[lp],p,k,w,H,25)['upper']for w in ('load','both'))
  row['no_disturbance_upper']=bd
  if bd<.8:row['status']='无扰组已排除';continue
  B=(m.N1*values[:,None])**2
  s,l=choose(m,A,B,feasible,sp,k,p,separate)
  assert not separate or not np.intersect1d(s,l).size
  assert len(s)==p and len(l)==k and np.all(np.isin(s,sp)) and np.all(np.isin(l,feasible))
  x=fixed_input(m,s,l,P,ax);x.update(key=key,p=p,k=k,r=r,sigma=sd*math.sqrt(1+(r-1)*eta),
    eta=eta,frame_sd=sd,down_kN=values[l].tolist(),adjusted=True)
  specs[key]=x
  row.update(load_nodes1=' '.join(map(str,x['load_nodes1'])),stations1=' '.join(map(str,x['stations1'])),status='待独立检验')
 return dict(assumptions=c,sha256=digest(ROOT/f"input/G{c['g']}.npz"),items=12*len(menus),designs=specs,decisions=res,
  scope='定参数数值试验。健康和损伤用同一载序，三类杆等权，折减 10%～25%。仅统计六工况逐组误警和有效前三，未作实体结构承载核准。'),audit
def working(d,c):
 z=setting(d);z.noise_width=z.h
 z.tau=np.r_[np.full(z.q,c['force_sd_pct']),np.full(2,c['temp_sd_K']),np.full(z.nz,c['support_sd_um']),c['temp_sd_K']]
 return z
def blank(z,plan):
 g=z.d
 return dict(scheme=g['key'],plan=plan,geometry=g,units='位移填当前均值减同载健康均值（μm），各载力相对偏差用百分点，温度用 K，竖向支座移动用 μm，正 Z 向上。',
   records=dict.fromkeys(z.names),delta_um=np.full((z.q,g['p'],len(g['axes'])),None,dtype=object).tolist())
def single(z,delta,records,threshold):
 x,T,beta,se,refit=conditional(z,delta,records)
 score,desc=parameters(z.m,T,x);ix=np.argsort(-score,kind='stable')[:4]
 value=logsumexp(score[ix[:3]]);cut=breaks(score[ix])
 n=int(np.max(cut*np.arange(1,4)))if value>threshold else 0
 replies=[];rank=1
 for j,i in enumerate(ix[:n]):
  if j and cut[j-1]:rank=j+1
  replies.append(dict(**desc(i),rank=rank,relative_weight=float(np.exp(score[i]-logsumexp(score)))))
 replies.sort(key=lambda a:(a['rank'],a['member1']))
 lead=bool(n and cut[0]);fit=beta;d=None
 if lead and replies[0]['d_hat']is not None:fit,d=refit(ix[0],replies[0]['d_hat'])
 return dict(scheme=z.d['key'],score=value,threshold=threshold,alarm=bool(value>threshold),shortlist=replies,
  unique_lead=lead,healthy_fit=dict(zip(z.names,beta)),refit_d=d,refitted=dict(zip(z.names,fit)),
  auxiliary_flags=flags(records,z.names,z.tau,z.q),model_flags=flags(fit,z.names,se,z.q),
  note='条件区间仅适用于给定杆号与拟合工况。仅列复核对象，不自动修改模型。先核对载位、环境和健康参考。')
def execute(folder,key,data):
 p=folder/'design.json';v=J(p);seal=J(folder/'tests.json')
 if digest(p)!=seal['plan']or key not in seal['thresholds']:raise ValueError('Unknown or unevaluated layout, or design file changed.')
 z=working(v['designs'][key],v['assumptions']);tpl=blank(z,seal['plan'])
 if digest(ROOT/f"input/G{z.d['g']}.npz")!=v['sha256'] or any(data[k]!=tpl[k] for k in ('scheme','plan','geometry')):
  raise ValueError('Incorrect model, menu or geometry')
 if set(data['records'])!=set(z.names):raise ValueError('Missing or extra auxiliary keys')
 aux=np.asarray([data['records'][name] for name in z.names]);y=np.asarray(data['delta_um'])
 if y.shape!=np.shape(tpl['delta_um']) or aux.shape!=(z.k,) or any(x.dtype.kind not in 'iuf' or not np.isfinite(x).all()for x in (y,aux)):
  raise ValueError('Check dimensions and fill all data. Use finite numbers.')
 result=single(z,y.ravel()*1.e-6/z.delta,aux,seal['thresholds'][key])
 result.update(pass_in_simulation=key in seal['passed'],plan=seal['plan'])
 return result
def run(c,folder):
 spec,pool=design(c)
 folder.mkdir(exist_ok=False,parents=True)
 dump=folder/'design.json';dum(dump,spec);plan=digest(dump)
 for x in spec['decisions']:print(x['key'],x['status'],x.get('stations1',''),x.get('load_nodes1',''),flush=True)
 tab(folder/'limits.csv',pool)
 if not c['ncal'] or not spec['designs']:
  tab(folder/'summary.csv',spec['decisions']);return
 from nested import Reduced,cat,cut96,dev,torch
 print('device',dev,'plan',plan,flush=True)
 sub=folder/'frozen';sub.mkdir()
 cut={};pop=c['stream'];checks=[]
 for key,d in spec['designs'].items():
  z=working(d,c);F=Reduced(z);start=time.perf_counter()
  def predict(sc,part,n):
   cases0=cases(z,n,pop,sc,part)
   step=max(16,min(512,int(3800000/(z.q*z.M.m))))
   return cat([F.solve(y,a)for y,a in obs(z,cases0,pop,part,step)])
  values={};cuts=[]
  for sc in ('clean','all','drift'):
   a=predict(sc,0,c['ncal'])['score'];values[sc+'_cal']=a;cuts.append(cut96(a))
  cut[key]=max(cuts)
  for sc in scenarios:
   H=predict(sc,1,c['nh']);D1=predict(sc,2,c['nd'])
   values[sc+'_H']=H['score'];values[sc+'_score']=D1['score'];values[sc+'_pre']=D1['pre']
   for part,n,y in [(1,c['nh'],H),(2,c['nd'],D1)]:
    a,b=next(obs(z,cases(z,n,pop,sc,part),pop,part,3))
    for j in range(len(a)):
     ans=single(z,a[j],b[j],cut[key])
     err=abs(ans['score']-y['score'][j])
     wanted=sorted(int(i)for i in y['pre'][j]if i) if y['score'][j]>cut[key]else[]
     assert err<1.e-5 and ans['alarm']==(y['score'][j]>cut[key])and sorted(x['member1']for x in ans['shortlist'])==wanted
     checks.append(dict(key=key,sc=sc,part=part,case0=j,abs_score_diff=err,matched=True))
  store(sub/(key+'.npz'),**values)
  dum(folder/(key+'_template.json'),blank(z,plan))
  print(key,'ready',round(time.perf_counter()-start,2),flush=True)
  del F,z;torch.cuda.empty_cache()
 tab(folder/'checks.csv',checks)
 proof=dict(plan=plan,actions=integrity(sub),thresholds=cut)
 dum(folder/'freeze.json',proof)
 grade(folder)
def grade(folder):
 spec=J(folder/'design.json');proof=J(folder/'freeze.json');sub=folder/'frozen'
 assert proof['plan']==digest(folder/'design.json')
 checkdir(sub,proof['actions'])
 c=spec['assumptions'];good=[];stats=[]
 for key,d in spec['designs'].items():
  z=working(d,c);data=vars(npz(sub/(key+'.npz')));cut=proof['thresholds'][key]
  assert cut==max(float(np.quantile(data[sc+'_cal'],.96,method='higher')) for sc in ('clean','all','drift'))
  a=[]
  for sc in scenarios:
   truth=cases(z,c['nd'],c['stream'],sc,2).i
   hits=(data[sc+'_score']>cut)&(data[sc+'_pre']==truth[:,None]+1).any(1)
   fp=(data[sc+'_H']>cut)
   r=dict(key=key,scenario=sc,threshold=cut,**metric(int(fp.sum()),int(hits.sum()),len(fp),len(hits),spec['items']))
   a.append(r);stats.append(r)
  ok=all(q['joint']for q in a)
  if ok:good.append(key)
  row=pick(spec['decisions'],key=key)
  row.update(status='六组通过' if ok else '未通过',aux=z.k,high=max(q['ahi']for q in a),low=min(q['lo']for q in a),threshold=cut)
  print(key,row['status'],round(row['high'],5),round(row['low'],5),flush=True)
 tab(folder/'rates.csv',stats);tab(folder/'summary.csv',spec['decisions'])
 dum(folder/'tests.json',dict(proof,passed=good,minimum_among_tested=min([d['p'] for key,d in spec['designs'].items()if key in good],default=None)))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 a=p.add_mutually_exclusive_group(required=True);a.add_argument('--config',type=Path);a.add_argument('--use',type=Path)
 p.add_argument('--key');p.add_argument('--input',type=Path);p.add_argument('--new',type=Path)
 p.add_argument('--raw',type=Path);p.add_argument('--out',type=Path)
 x=p.parse_args()
 if x.config:
  if not x.new or x.new.exists()or any([x.raw,x.key,x.out,x.input]):p.error('With --config, give a new folder using --new.')
  run(J(x.config),x.new)
 else:
  if not (x.key and x.input and x.out) or x.out.exists()or x.new:p.error('Use --use folder --key key --input data.json [--raw values.csv] --out new.json')
  data=J(x.input)
  if x.raw:data=read_csv(data,x.raw)
  result=execute(x.use,x.key,data);dum(x.out,result);print(x.key,result['alarm'],len(result['shortlist']))
