"""Portable CPU interface, 1-based IDs, locked schemes only. No write access to original models.
Use --template KEY --out file.json. Fill all null fields. Then run with the JSON path and a new --out.
"""
from core import *
from design import parse
from conditions import setting
from combined import setup,projector,residual,transform
from identify import solve as pairs
from scipy.special import erf,erfcx,ndtri_exp,log_ndtr
import argparse
A_tags=('Amin','Axis','Budget','Compare','Across','Other','Extend','A9','A11','A12')
B_tags=('B2','B3','B4','B5','B6','B7','B8','B9','B12','B14','B16','B17','B18','B19','B20','B21','B22','B23','B24','B25','B26','B27','B28','B32','B34','B35','B39')
def pick_trial(key):
 tag=key.split('_')[0]
 if tag in A_tags+B_tags+('A7','A8'):
  d=pick(J(L/(tag+'.json'))['designs'],key=key)
  if tag in ('A7','A8'):return tag,d,'minimax'
  return tag,d,('nuisance'if tag in B_tags else'single')
 if key in ('E_p4','E_p6','E_p4linear','E_p6linear'):
  p=int(key[3]);d=pick(J(L/'B2.json')['designs'],g=100,p=p)
  return 'E',d,'trend' if key.endswith('linear')else'fold'
 raise ValueError('Unsupported key. Use a listed scheme in the attachment or E_p4, E_p6, E_p4linear, E_p6linear.')
def schema(key):
 tag,d,mode=pick_trial(key)
 aux={}
 if tag in B_tags:
  a=setting(d);aux=dict.fromkeys(a.names)
 if tag=='E':
  a=setup(d['p']);aux=dict.fromkeys(a.auxnames[:11 if mode=='trend'else 12])
 geom={k:d[k] for k in ['g','load_nodes1','down_kN','stations1','axes','sigma','r']}
 if tag in ('B5','B6','B7','B8','B9','B12','B14','B18','B19','B20','B21','B22','B23','B24','B25','B26','B27','B28','B32','B34','B35','B39'):
  geom.update(eta=d['eta'],frame_sd=d['frame_sd'],note='frame_sd 是实际设定的单帧标准差，sigma 是计入同状态重复相关后的等效独立单帧标准差，单位 μm。')
 if tag in ('B34','B35','B39'):geom.update(contact=d['contact'])
 if tag=='B39':
  geom.update(screening=d['rule'],max_moving=d['maxmoving'],force_sd_pct=.05,temp_sd_K=.05,support_sd_um=2.,force_flag_tail=d['force_alpha'],
       calibrated_from=d['source'],note='按健康联合判对率单独标定。三组偏差中须判对全部移动支座编号。限单帧 1.375 μm、帧间相关 0.10。')
 if tag in ('B16','B17'):
  geom.update(peak_mm=d['cap_mm'],actual_limit_kN=d['P_kN'],note='名义力按规定载序逐项给出，已计入 0.5% 的力差留量。位移限值未计读数噪声。')
 if tag in ('B20','B21','B22','B23','B35'):
  geom.update(force_sd_pct=d['force_sd'],temp_sd_K=d['temp_sd'],support_sd_um=d['support_sd'],independent_pairs_equiv=d['budget'],
              note='十五组工况均拟合四处支座。仅限 1.375 μm 与帧间相关 0.10。独立复测等效成本另列。')
 if tag in ('B24','B25','B26','B34'):
  geom.update(screening=d['rule'],max_moving=1,force_sd_pct=.05,temp_sd_K=.05,support_sd_um=2.,
      note='六组工况，至多一处竖向支座移动。识别三类工况异常及支座编号。判断工况的大类和拟合工况参数分别核算。')
 if tag in ('B27','B28','B32'):
  geom.update(screening=d['rule'],max_moving=1,force_sd_pct=d['force_sd'],temp_sd_K=d['temp_sd'],support_sd_um=d['support_sd'],
      test_load=d['test_load'],independent_pairs_equiv=d['budget'],repeats_F_T_Z=d['repeats'],
      note='原六种工况及六组小幅变化，各至多一处支座移动。records 是各独立差值的平均数，或具有同一差值标准差的独立记录。')
 if tag in ('B28','B32'):
  geom.update(force_cut=d['cut_F'],temperature_cut=d['cut_T'],support_cut=d['cut_Z'])
  if d['rule']=='assisted':geom.update(projected_guard=d['guard'],preliminary_cut=d['remove'])
 if tag in ('B22','B23'):
  geom.update(rank_role_weights=d['prior'],ranking_d_range=[.10,d['rank_upper']],amplitude_d_range=[.10,.25],
      note='十五种工况分别检验三类杆与三段折减的九组。仅在 1.375 μm、等相关 0.10 处验收，不能据此推断逐杆性能。')
 if tag=='B21':
  geom.update(validated_sd_range=[1.25,1.375],validated_eta_range=[0.,.10],note='十五组工况均拟合四处支座。误差取区间上端点标定。适用性见 pass_in_simulation。')
 if tag=='B19':
  geom.update(support_rule=d['rule'],note='误差取 1.375 μm 和 0.10。十二工况含 0、1、2、4 处支座移动，不外推到三处。')
 if tag=='B14':
  geom.update(validated_sd_range=[1.25,1.375],validated_eta_range=[0.,.10],note='frame_sd、eta 和 sigma 为误差上端点设定。推断使用固定标定。适用性另查 pass_in_simulation。')
 shape=(len(geom['load_nodes1']),len(geom['stations1']),len(geom['axes']))
 if tag in ('A9','A11','A12'):
  geom.update(channel_nodes1=d['channel_nodes1'],channel_axes=d['channel_axes'])
  shape=(len(geom['load_nodes1']),len(geom['channel_nodes1']))
 return dict(scheme=key,geometry=geom,sha256=J(ROOT/'input/hashes.json')[str(d['g'])],
    units='正 Z 向上。毫米与微米不可混用。位移填当前均值减去同载健康均值，单位 μm。力偏差单位为百分点，温度为 K，竖向支座为 μm。',
    order='每行对应一个载位，行内按 channel_nodes1 与 channel_axes 一一对应的方向清单填写。'if tag in ('A9','A11','A12')else'载位顺序、测站顺序、方向顺序。工况记录为两状态的参数差，按名称填写，未测量不能填零。',
    delta_um=np.full(shape,None,dtype=object).tolist(),records=aux)
def unpack(c):
 if not isinstance(c,dict):raise ValueError('One JSON object is required.')
 key=c['scheme'];tag,d,mode=pick_trial(key)
 temp=schema(key)
 if temp['geometry']!=c['geometry'] or temp['sha256']!=c['sha256']:raise ValueError('The supplied measurement layout or model differs from calibration.')
 aux=c.get('records',{})
 if set(aux)!=set(temp['records']):raise ValueError('Auxiliary channels are missing or unexpected.')
 vals=np.asarray(c['delta_um'])
 v=np.array([aux[k]for k in temp['records']])
 if vals.shape!=np.shape(temp['delta_um'])or v.shape!=(len(temp['records']),)or any(a.dtype.kind not in 'iuf' or not np.isfinite(a).all()for a in (v,vals)):
  raise ValueError('Invalid or missing values. Expected finite numbers with dimensions of this scheme.')
 return tag,d,mode,vals.astype(float).ravel()/(d['sigma']*np.sqrt(2/d['r'])),v.astype(float)
def parameters(M,T,y,upper=.25,prior=None):
 q=T@y;norm=np.linalg.norm(T,axis=1)
 lo=.10/(1-.10*M.rho);hi=upper/(1-upper*M.rho);a=norm**2
 loc=q/np.maximum(1e-300,a)
 c=np.clip(loc,lo,hi);peak=c*(q-.5*a*c)
 w=hi-lo;u=abs(q-a*c)*((c==lo)|(c==hi));v=u/np.maximum(np.sqrt(2.)*norm,1.e-150)
 expr=erfcx(v)-np.exp(-w*u-.5*a*w*w)*erfcx(v+w*norm/np.sqrt(2))
 mid=erf(norm*(c-lo)/np.sqrt(2))+erf(norm*(hi-c)/np.sqrt(2))
 mass=np.sqrt(np.pi/2)*np.where(u>0,expr,mid)/np.maximum(norm*w,1e-130)
 ix=norm*w<1.e-3
 if ix.any():
  x,g=np.polynomial.legendre.leggauss(12);x=lo[ix,None]+w[ix,None]*(1+x)/2-c[ix,None]
  mass[ix]=np.exp(x*(q[ix]-a[ix]*c[ix])[:,None]-.5*x*x*a[ix,None])@(g/2)
 score=peak+np.log(mass)+np.log(M.w if prior is None else prior)
 assert np.isfinite(score).all()
 def desc(i):
  item=dict(member1=int(i+1),ends1=(M.c[i]+1).tolist(),role=M.role[i])
  if norm[i]<1.e-10:return dict(**item,d_hat=None,d_interval=None,reason='零响应方向')
  def quant(p):
   a0=norm[i]*(lo[i]-loc[i]);a1=norm[i]*(hi[i]-loc[i]);s=1 if a0<=0 else -1
   z=s*ndtri_exp(np.logaddexp(log_ndtr(s*a0)+np.log1p(-p),log_ndtr(s*a1)+np.log(p)))
   x=np.clip(loc[i]+z/norm[i],lo[i],hi[i])
   return float(x/(1+M.rho[i]*x))
  return dict(**item,d_hat=float(c[i]/(1+M.rho[i]*c[i])),d_interval=[quant(.025),quant(.975)])
 return score,desc
def flags(v,names,tau,q):
 a=np.array(v)/np.array(tau)
 ids=np.flatnonzero(abs(a)>ndtri(1-.01/(2*len(a))))
 hit=[names[i]for i in ids]
 return dict(marked=hit,load=any(s.startswith('dF')for s in hit),temperature=any(s in ('T_K','G_K','slope_K','fold_K') for s in hit),
     support=any(s.startswith('z')for s in hit))
def conditional(a,y,b):
 # Same physical and auxiliary equations as B2, via explicit augmented least squares.
 A=np.vstack([a.A*a.tau,np.eye(a.k)]);x=np.r_[y,b/a.tau]
 Q,R0=np.linalg.qr(A,mode='reduced');W=np.linalg.inv(R0)
 z=W@(Q.T@x);beta=z*a.tau
 r=x-A@z;N=a.N0+np.einsum('ijk,k->ij',a.Jx,beta)
 T=(N[:,:,None]*a.V[:,None,:]).reshape(a.M.m,-1)
 T0=np.pad(T,((0,0),(0,a.k)))
 T=T0-(T0@Q)@Q.T
 def refit(k,d):
  # Repeated restricted least squares; two d updates, then refit conditions at final d.
  U=np.zeros((len(x),a.q))
  for j in range(a.q):U[j*a.h:(j+1)*a.h,j]=a.V[k]
  c=d/(1-a.M.rho[k]*d)
  for u in range(3):
   aug=A+c*(U@a.Jx[k])*a.tau
   xi=np.linalg.lstsq(aug,x-c*U@a.N0[k],rcond=1e-12)[0];beta1=xi*a.tau
   if u<2:
    ti=U@(a.N0[k]+a.Jx[k]@beta1)
    c=np.clip(ti@(x-A@xi)/max(1.e-22,ti@ti),.10/(1-.10*a.M.rho[k]),.25/(1-.25*a.M.rho[k]))
  return beta1,float(c/(1+a.M.rho[k]*c))
 return r,T,beta,np.linalg.norm(W,axis=1)*a.tau,refit

def invert(c):
 tag,d,mode,y,b=unpack(c)
 key=c['scheme'];out=dict(scheme=key,g=d['g'],model=c['sha256'],raw_displacement_count=len(y)*2*d['r'],extra_condition_values=len(b),
   scope='仅用于固定仿真模型的研究。阈值依赖健康参考、加载、误差和损伤分布。未获得现场修正或承载力结论。')
 if tag=='B2' and d['g']==45:
  out['range_warning']='原名义力统计对照。计入工况变化后，可能超过 8 mm 的计算筛选值。参阅 B16。'
 if tag in ('B16','B17'):out['range_warning']='仅针对给定单杆模型、竖向加载和扰动范围计算，不构成工程许可。'
 if tag=='E':
  z=setup(d['p']);w=projector(z,len(b));yy=transform(w,y[None],b[None])[0]
  rec=pick(rows(ROOT/'核查/E_阈值核验.csv'),p=d['p'],model=mode,scenario='clean')
  cut=[float(rec['q'+str(j)])for j in range(3)]
  v=pairs(z,z.s,yy,cut,extra=True,w=w)
  best=v['best'];I=np.full((1,2),z.m,dtype=int);D0=np.zeros((1,2));n=len(best['dhat'])
  I[0,:n]=np.array(best['members1'],int)-1;D0[0,:n]=best['dhat']
  err,bhat=residual(z,w,y[None],b[None],I,D0)
  names=z.auxnames[:len(b)]
  ok=bool(err[0]<=w.limit)
  out.update(alarm=v['alarm'],alarm_note="报警指无损解释被排除。残差超限时整组候选待复核。",n_kept=v['size'],best=best,retained=v['retained'],
    auxiliary_flags=flags(b,names,w.tau,z.q),refitted=dict(zip(names,bhat[0])),r2=err[0],limit=w.limit,
    model_mismatch=not ok,proposal=v['common_update'] if ok else[],
    decision=v['status']if ok else'残差超限，暂停修正，核对载位、温度模型、支座或新增损伤解释。',
    note='全组候选用于检查多解。校准覆盖率不能解释为单次修正正确率。受检干扰不含任意温度场。')
  return out
 if mode=='nuisance':
  a=setting(d);m=a.m
  if tag=='B14':
   from robust import choose_support,active_basis,adjusted
   selected=int(choose_support(b[None])[0]);a=active_basis(a,selected)
   out.update(active_support_record=a.names[9+selected]if selected else None,
    support_assumption='最多一个支座移动，仅保留绝对值最大且超过 10 μm 的支座记录。其余记录不参与位移与内力解释。',
    range_note='固定阈值覆盖检验仅针对共同标准差 1.25～1.375 μm、同分量同载同状态内等相关系数 0～0.10 的高斯误差。核对 pass_in_simulation。')
  if tag=='B19':
   from supports import mask,restrict,control
   from robust import adjusted
   selected_cols=control(int(mask(b[None],d['rule'])[0]));a=restrict(a,int(mask(b[None],d['rule'])[0]))
   out.update(active_support_records=[a.names[j]for j in selected_cols],support_rule=d['rule'],range_note='仅在单帧 1.375 μm、帧间相关 0.10 处检验十二组工况，未验证三处同时变化。')
  if tag in ('B20','B21','B22','B23','B35'):
   a.tau=np.r_[np.full(a.q,d['force_sd']),np.full(2,d['temp_sd']),np.full(4,d['support_sd']),d['temp_sd']]
   out.update(active_support_records=a.names[a.q+2:-1],support_rule='all',independent_pairs_equiv=d['budget'],
      range_note='在单帧 1.375 μm、帧间相关 0.10 处检验零到四处支座变化。须按列明的精度提供工况差值。')
  if tag=='B21':
   from robust import adjusted
   out['range_note']='十五组工况，至多四处竖向支座移动。单帧共同标准差 1.25～1.375 μm，帧间等相关 0～0.10。核对 pass_in_simulation。'
  if tag in ('B24','B25','B26','B34'):
   from grid_gate import diagnose,filtered
   flag0,flag1,source=diagnose(a,b[None,:])
   state=int(source[0]);name=a.names[a.q+1+state] if state else None
   if d['rule']=='gate':
    a=filtered(a,state+int(flag1[0])*(a.nz+1))
   else:a.inactive=[]
   out.update(condition_screen=dict(load=bool(flag0[0]),temperature=bool(flag1[0]),support=state>0,
       support_name=name,rule=d['rule'],excluded_from_fit=[a.names[j]for j in a.inactive]),
       support_assumption='六组工况至多一处支座移动。按独立记录的力与温度组范数、最大支座移动判断。',
       pass_joint_in_simulation=bool(int(pick(rows(ROOT/'结果'/(tag+'.csv')),key=key)['joint6'])))
  if tag=='B39':
   from scipy.stats import chi2
   from grid_gate import filtered
   force=float(np.sum((b[:a.q]/.05)**2))>float(chi2.isf(d['force_alpha'],a.q))
   temp=np.linalg.norm(b[[a.q,a.q+1,-1]])>4.2*.05
   sizes=np.abs(b[a.q+2:-1])
   if d['maxmoving']==1:
    idx=[int(sizes.argmax())]if sizes.max()>10. else []
    a=filtered(a,(1+idx[0] if idx else 0)+int(temp)*(a.nz+1))
    note='六组工况，记录绝对值最大且超过 10 μm 的一处支座作为候选。'
   else:
    idx=list(np.flatnonzero(sizes>10.));a.inactive=[]
    note='十五组工况，绝对值超过 10 μm 的所有支座均标为异常，全部支座参数进入拟合。'
   names=[a.names[a.q+2+i] for i in idx]
   out.update(condition_screen=dict(load=bool(force),temperature=bool(temp),support=bool(idx),support_names=names,
       rule=d['rule'],excluded_from_fit=[a.names[j]for j in a.inactive]),support_assumption=note,
       pass_joint_in_simulation=bool(int(pick(rows(ROOT/'结果/B39.csv'),key=key)['joint_all'])),original_scheme=d['source'])
  if tag=='B27':
   from weak import configure,get_block,marked
   a=configure(a);v0,code=get_block(a,b[None]);a=marked(a,int(code[0]))
   f,t,idx=map(int,v0[0])
   out.update(condition_screen=dict(load=bool(f),temperature=bool(t),support=idx>0,
       support_name=a.names[a.q+1+idx]if idx else None,rule=d['rule'],test_load=d['test_load'],
       excluded_from_fit=[a.names[j]for j in getattr(a,'inactive',[])]),
       independent_pairs_equiv=d['budget'],repeats_F_T_Z=d['repeats'],
       support_assumption='原六组加六组小幅变化，至多一处支座移动，最大标准化支座记录须超过 5。独立测量精度需另行核实。',
       pass_joint_in_simulation=bool(int(pick(rows(ROOT/'结果/B27.csv'),key=key)['joint12'])))
  if tag in ('B28','B32'):
   from response_gate import Gate,configure,filtered
   a=configure(a);data=b/a.tau
   if d['rule']=='assisted':
    u=Gate(a).single(y,b)
    f,t,idx=map(int,u.tags[0]);strength=u.statistics[0]
    out.update(screen_only_member1=u.preliminary,screen_only_gain=u.improvement,
         preliminary_note='预估仅用于选择工况列。正式名单使用原观测重新打分，可能与预估杆号不同。')
   else:
    h=a.q;S=abs(data[h+2:-1]);strength=np.r_[max(abs(data[:h])),np.linalg.norm(data[[h,h+1,-1]]),max(S)]
    f=int(strength[0]>d['cut_F']);t=int(strength[1]>d['cut_T']);idx=int(S.argmax()+1)if strength[2]>d['cut_Z']else 0
   a=filtered(a,idx+(a.nz+1)*t)
   out.update(condition_screen=dict(load=bool(f),temperature=bool(t),support=idx>0,
       support_name=a.names[a.q+1+idx]if idx else None,rule=d['rule'],test_load=d['test_load'],
       statistics_F_T_Z=strength.tolist(),thresholds_F_T_Z=[d['cut_F'],d['cut_T'],d['cut_Z']],
       excluded_from_fit=[a.names[j]for j in a.inactive]),
       independent_pairs_equiv=d['budget'],repeats_F_T_Z=d['repeats'],
       support_assumption='原六组加六组小幅变化，至多一处支座移动。力标记只用独立记录。温度及支座判据见 '+tag+'。不可用于多个支座同时移动。',
       pass_joint_in_simulation=bool(int(pick(rows(ROOT/('结果/'+tag+'.csv')),key=key)['joint12'])))
  x,T0,beta,se,refit=conditional(a,y,b)
 else:
  if tag in ('A9','A11','A12'):
   from channels import templates
   m=stage(100);T0=templates(m,d)
  elif tag in ('A7','A8'):
   m=stage(100);s,l=indices(m,d);T0=fullT(m,s,l,10,'XYZ',1.25,4)
  else:
   m,s,l,P,axes,sd,r=parse(d);T0=fullT(m,s,l,P,axes,sd,r)
  x=y
 score,desc=parameters(m,T0,x)
 if tag in ('B22','B23'):
  classes=('upper_chord','lower_chord','web')
  weights=np.zeros(len(m.w))
  for name,w in zip(classes,d['prior']):
   chosen=m.role==name;weights[chosen]=w/int(chosen.sum())
  assert abs(weights.sum()-1.)<1.e-12
  score,_=parameters(m,T0,x,upper=d['rank_upper'],prior=weights)
  out.update(target='十五工况各自检验三类杆与三段折减率的九种组合。未对单根杆作保证。',
   ranking_d_range=[.10,d['rank_upper']],amplitude_d_range=[.10,.25],rank_role_weights=dict(zip(classes,d['prior'])),
   weighting_note='排序权重是筛查规则。折减估计仍用 10%～25% 全区间。相对权重不可当作唯一损伤或成因正确的概率。')
 leader=None
 if tag=='A7':
  Tnorm=T0/np.linalg.norm(T0,axis=1)[:,None]
  z=Tnorm@y;mask=z>np.asarray(d['threshold'])
  v=np.where(mask,z+np.array(d['bias']),-np.inf)
  best=np.argsort(-v,kind='stable')[:3];best=best[mask[best]]
  out.update(criterion='逐杆投影过线后按补偿分从高到低，精确同分取较小杆号。',alarm=bool(len(best)>0),
     shortlist=[dict(**desc(i),matched=float(z[i]),cutoff=d['threshold'][i],rank_value=v[i])for i in best])
 elif tag=='A8':
  from a8_rule import rule
  norm=np.linalg.norm(T0,axis=1);U=T0/norm[:,None]
  z=U@y;d10=norm*.1/(1-.1*m.rho)
  t=np.array(d['threshold']);b0=np.array(d['bias'])
  members,stable=rule(z[None,:],d10,U@U.T,t,b0)
  out.update(criterion='共同报警统计量大于 1 后按补偿分取前三。稳健标记仅供沿同一杆的折减序列作数值核查。',alarm=bool(members[0,0]),log_stat=float(logsumexp((z-t)*d10)),
    shortlist=[dict(**desc(int(i)-1),matched=z[int(i)-1],sufficient=bool(ok))for i,ok in zip(members[0],stable[0]) if i])
 else:
  row=pick(rows(ROOT/'结果'/(tag+'.csv')),key=key)
  thr=float(row['threshold'])
  from tie_rule import breaks
  ix=np.argsort(-score,kind='stable')[:4];det=float(logsumexp(score[ix[:3]]))
  if tag in ('B14','B19','B21'):
   out.update(base_score=det,null_r2=float(x@x),adjustment=float(d['boost']*max(0.,d['center']-x@x)))
   det=float(adjusted(det,x@x,d['boost'],d['center']))
  cut=breaks(score[ix])
  n=int(np.max(cut*np.arange(1,4))) if det>thr else 0
  items=[dict(**desc(i),relative_weight=np.exp(score[i]-logsumexp(score)))for i in ix[:n]]
  # Tied members occupy the same position and have no within-group precedence.
  rank=1
  for j,item in enumerate(items):
   if j and cut[j-1]:rank=j+1
   item.update(rank=rank,log_weight=float(score[ix[j]]))
  items.sort(key=lambda item:(item['rank'],item['member1']))
  out['tied_groups']=[[v['member1']for v in items if v['rank']==rank]for rank in sorted(set(v['rank']for v in items))
                      if sum(v['rank']==rank for v in items)>1]
  if n and cut[0]:leader=items[0]
  out.update(criterion='前三项边际权重和的自然对数。跨过第三位的并列组整组舍去。逐帧接口将相邻对数权重差不超过 1e-8 的视为并列。并列项标记相同 rank，组内按杆号显示。',score=det,threshold=thr,alarm=bool(det>thr),
    shortlist=items,unique_lead=bool(leader),pass_in_simulation=bool(int(row['local'if tag=='B39'else'all15'if tag in ('B20','B21','B22','B23','B35')else'all12'if tag in ('B19','B27','B28','B32')else'all6'if mode=='nuisance'else'joint'])))
 out['decision']='保留名义模型。入围仅供复查，未对其他损伤机制和模型偏差作联合排除。'
 out['interval_note']='折减用小数表示。区间只给定该杆和当前模板，按系数均匀权重计算，不含候选选择、先验错误或工况估计的不确定性。'
 if mode=='nuisance':
  beta1=beta.copy();dh=None
  if leader and leader['d_hat']is not None:beta1,dh=refit(leader['member1']-1,leader['d_hat'])
  if tag=='B14':
   for j in range(10,14):
    if j!=9+selected:beta[j]=0.;beta1[j]=0.
   out['criterion']+=' 此规则按 adjustment 对原始分数加分。'
  if tag=='B19':
   for j in range(10,14):
    if j not in selected_cols:beta[j]=0.;beta1[j]=0.
   out['criterion']+=' 此规则按 adjustment 调整原始分数。'
  if tag=='B21':out['criterion']+=' 此规则按 adjustment 调整原始分数。'
  if tag in ('B24','B25','B26','B27','B28','B32','B34','B39') and getattr(a,'inactive',[]):
   beta[a.inactive]=0.
   beta1[a.inactive]=0.
  measured=flags(b,a.names,a.tau,a.q);derived=flags(beta1,a.names,se,a.q)
  out.update(auxiliary_flags=measured,model_flags=derived,healthy_fit=dict(zip(a.names,beta)),refitted=dict(zip(a.names,beta1)),refit_d=dh,
    statement='工况原因优先核对独立记录。拟合标记仅作诊断。确认异常后复测，不能据此自动更改模型。')
  if tag in ('B24','B25','B26','B27','B28','B32','B34'):
   out['statement']='联合检验按 condition_screen 判断整组异常，auxiliary_flags 和 model_flags 仅为单通道诊断。工况外推、多个支座同时移动或模型不符时应复测。'
  if tag=='B39':
   out['statement']='按 condition_screen 判断三类工况及移动支座集合。超过已验移动数或模型与观测不符时应保留原模型并复测。'
  count=int((abs(b[a.q+2:-1])>10.).sum())
  out['supports_above_10um']=count
  if tag in ('B27','B28','B32'):
   count=int((abs(b[a.q+2:-1])/a.tau[a.q+2:-1]>5.).sum())
   out.update(supports_above_5sd=count,support_cutoff_um=float(5*a.tau[a.q+2]))
   if tag in ('B28','B32'):out['support_warning_note']='五倍标准差仅用于检查超出单支座假定的多项异常。工况归因的统计量和阈值见 condition_screen。'
  mismatch=(tag not in ('B20','B21','B22','B23','B35') and count>=2 and (tag!='B19' or d['rule']=='original')) or (tag=='B19' and count==3)
  if tag=='B39':mismatch=count>d['maxmoving']
  out['support_count_warning']=bool(mismatch)
  if tag in ('B24','B25','B26'):
   # This is post-inference metadata. Never feed family comparisons into the score, threshold or fit.
   grid_path=ROOT/'结果/网架_联合指标复核.csv'
   if grid_path.exists():
    other=pick(rows(grid_path),key=key)
    false,hit,hj,dj=(float(other[j]) for j in ('H_upper','D_lower','joint_H_lower','joint_D_lower'))
    local_ok=false<=.05 and hit>=.80
    joint_ok=hj>=.95 and dj>=.80
    assert local_ok==bool(int(other['pass6'])) and joint_ok==bool(int(other['joint']))
    assert out['pass_in_simulation']==bool(int(other['batch_pass']))
    assert out['pass_joint_in_simulation']==bool(int(other['batch_joint']))
    out.update(pass_position_across_batches=local_ok,pass_joint_across_batches=joint_ok,
        cross_batch_bounds=dict(false_upper=false,hit_lower=hit,joint_healthy_lower=hj,joint_damage_lower=dj),
        cross_batch_note='B24、B25、B26 每批分配 0.05/3。跨批比较请看 pass_joint_across_batches。本批结果单列，均不证明现场适用。')
   else:
    out.update(pass_position_across_batches=None,pass_joint_across_batches=None,cross_batch_bounds=None,
        cross_batch_note='未提供跨批复核表。不能据本批结果推断跨批通过。')
  if mismatch:out['decision']='支座记录超出原规则的已检变化数量。暂缓单杆判断与修正。保留 alarm、shortlist 仅作对照诊断。'
 return out
def read_csv(template,file):
 # One row per frame, state and direction. Matched design; no imputation or aggregation across sensors.
 g=template['geometry'];pts=g['load_nodes1'];raw={}
 for a in rows(file):
  j=int(a['load_node1']);st=int(a['station1']);ax=a['axis'];state=a['state'];t=int(a['repeat1']);val=float(a['value_um'])
  ix=(j,st,ax,state,t)
  if j not in pts or abs(float(a['down_kN'])-g['down_kN'][pts.index(j)])>1.e-9 or not np.isfinite(float(a['down_kN'])) or ix in raw or not np.isfinite(val):
   raise ValueError('Duplicate observation, incorrect loading or invalid value.')
  raw[ix]=val
 def avg(j,s,axis,state):return float(np.mean([raw.pop((j,s,axis,state,v+1))for v in range(g['r'])]))
 if 'channel_nodes1'in g:
  template['delta_um']=[[avg(j,s,k,'current')-avg(j,s,k,'healthy')for s,k in zip(g['channel_nodes1'],g['channel_axes'])]for j in pts]
 else:template['delta_um']=[[[avg(j,s,k,'current')-avg(j,s,k,'healthy') for k in g['axes']]for s in g['stations1']]for j in pts]
 if raw:raise ValueError('Unexpected nodes, states, directions or repeated frame IDs')
 return template
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 g=p.add_mutually_exclusive_group(required=True);g.add_argument('--template');g.add_argument('--input',type=Path)
 p.add_argument('--raw',type=Path);p.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if a.out.exists():raise FileExistsError('Use a new output path.')
 if a.template:
  assert a.raw is None
  o=schema(a.template)
 else:
  cfg=J(a.input)
  if a.raw:cfg=read_csv(cfg,a.raw)
  o=invert(cfg)
 dum(a.out,o);print(a.out.name,o.get('decision','template'))
 if 'pass_joint_across_batches' in o:
  label=lambda flag:'未核查' if flag is None else ('通过' if flag else '未过')
  print('本批定位',label(o['pass_in_simulation']),'本批联合',label(o['pass_joint_in_simulation']),
        '跨批定位',label(o['pass_position_across_batches']),'跨批联合',label(o['pass_joint_across_batches']))

