"""EB: Estimate axial member loss or end slip under known loads. No simulated label is consumed by this module."""
from core import *
from multi import basis
from scipy.special import erfcx,erf
from argparse import ArgumentParser
MODES={'U':(False,0,0,0.),'E':(True,0,0,0.),'A':(False,1,8,1.25),'B':(False,2,4,1.25),'C':(False,2,8,1.25),'D':(False,2,4,5.),'F':(True,2,4,1.25)}
MODES.update({f'R{r}':(False,2,r,1.25)for r in range(1,9)})
def group(mode):return 'EC'if mode.startswith('R')else'EB'
def settingEB(g):
 if g not in (100,35):raise ValueError('Only G35 and G100 are covered.')
 d=pick(J(L/'B5.json')['designs'],g=g,p=2 if g==100 else 29)
 z=basis(d)
 assert z.q==8 and abs(z.sd-.625e-6)<1.e-19 and d['eta']==0.
 z.xa=.1/(1-.1*z.rho);z.xb=.25/(1-.25*z.rho)
 z.A0=(z.T**2).sum(1);z.logprior=np.log(z.w)-math.log(2)
 z.N2=(z.N*z.N).sum(1)
 z.slip=z.N*(1e6/z.k)[:,None]
 z.strain_map=1.e6/(z.E*z.A)
 return z
def logm(a,b,lo,hi):
 # Average exp(bx - ax²/2) over [lo, hi]. Stable even if the conditional optimum is outside.
 a,b,lo,hi=np.broadcast_arrays(a,b,lo,hi)
 s=np.sqrt(np.maximum(a,0));c=np.clip(b/np.maximum(a,1e-200),lo,hi);w=hi-lo
 assert (w>0).all() and (a>=-1.e-7).all()
 u=abs(b-a*c)*((c==lo)|(c==hi));t=s/np.sqrt(2.)
 v=u/np.maximum(np.sqrt(2.)*s,1e-130)
 tail=erfcx(v)-np.exp(-w*u-.5*a*w*w)*erfcx(v+w*t)
 core=erf(t*(c-lo))+erf(t*(hi-c))
 mass=np.sqrt(np.pi/2)*np.where(u>0,tail,core)/np.maximum(w*s,1e-130)
 small=(s*w<1.e-3)
 if small.any():
  x,g=np.polynomial.legendre.leggauss(12);h=lo[small,None]+w[small,None]*(1+x)/2-c[small,None]
  mass[small]=np.exp(h*(b[small]-a[small]*c[small])[:,None]-.5*h*h*a[small,None])@(g/2)
 assert np.isfinite(mass).all()and (mass>0).all()
 return np.log(mass)+c*(b-.5*a*c)
def initial(z,Y):
 Y=np.ascontiguousarray(Y,dtype=float).reshape(len(Y),-1)
 assert Y.shape[1]==z.T.shape[1] and np.isfinite(Y).all()
 b=Y@z.T.T;a=np.broadcast_to(z.A0,b.shape)
 log=logm(a,b,z.xa,z.xb)+z.logprior
 # These IDs direct measurements only, not top-1 decisions.
 J3=np.argsort(-log,axis=1,kind='stable')[:,:3]
 return NS(j=J3,b=b,a=a,log=log)
def base(z,m,E):
 j=m.j;n=len(j);r=np.arange(n)[:,None]
 if E is None:
  return NS(j=j,a=m.a[r,j],b=m.b[r,j],log=m.log)
 assert E.shape==(n,3,8)and np.isfinite(E).all()
 # E is mean difference in microstrain, independent per rod & load. Body strains include redistribution onto all measured rods.
 g=z.H[j]*z.strain_map[j][:,:,None]
 a=m.a+(g*g).sum(1)*z.N2[None,:]/(2.5**2)
 b=m.b+(g*(E@z.N.T)).sum(1)/(2.5**2)
 log=logm(a,b,z.xa,z.xb)+z.logprior
 h=z.strain_map[j];dot=(E*z.N[j]).sum(2)
 aa=a[r,j]+h*h*(1.-2*z.rho[j])*z.N2[j]/(2.5**2)
 bb=b[r,j]-h*dot/(2.5**2)
 return NS(j=j,a=aa,b=bb,log=log,body=(a[r,j],b[r,j]))
def accept(z,m,w,mode,U=None,details=False):
 uses,ne,rpt,sig=MODES[mode]
 j=w.j;n=len(j);r=np.arange(n)[:,None]
 a=np.repeat(w.a[:,:,None],2,axis=2);b=np.repeat(w.b[:,:,None],2,axis=2)
 if ne:
  assert U is not None and U.shape==(n,3,ne,8) and np.isfinite(U).all()
  slip=w.slip if hasattr(w,"slip")else z.slip[j];var=sig*sig*(2/rpt)
  a[:,:,:ne]+=(slip*slip).sum(2)[:,:,None]/var
  b[:,:,:ne]+=(U*slip[:,:,None,:]).sum(-1)/var
 elif U is not None:raise ValueError('Unexpected slip measurements.')
 e=logm(a,b,z.xa[j][:,:,None],z.xb[j][:,:,None])
 mix=np.logaddexp(e[:,:,0],e[:,:,1])-math.log(2)
 # Outside the three measured rods, the two mechanisms produce identical observations.
 body=w.log;end=w.log.copy()
 end[r,j]=mix+z.logprior[j]
 both=np.concatenate((body,end),axis=1)
 best=both.argmax(1);index=best%z.m;conn=best>=z.m
 score=both[np.arange(n),best];second=np.partition(both,-2,axis=1)[:,-2];unique=score-second>1.e-8
 prob=np.exp(score-logsumexp(both,axis=1))
 k=(j==index[:,None]).argmax(1);rows0=np.arange(n)
 assert np.all(~unique|(j==index[:,None]).any(1))
 # For ties, k is unused and the stored estimate is masked.
 aa,bb=w.body if uses else (m.a[r,j],m.b[r,j])
 ca=np.where(conn[:,None],a[rows0,k],aa[rows0,k,None])
 cb=np.where(conn[:,None],b[rows0,k],bb[rows0,k,None])
 i=j[rows0,k];lo=z.xa[i,None];hi=z.xb[i,None]
 lc=logm(ca,cb,lo,hi);q=np.exp(lc-logsumexp(lc,axis=1,keepdims=True))
 x=np.clip(cb/np.maximum(ca,1.e-200),lo,hi);rho=z.rho[i,None]
 dh=np.sum(q*(x/(1+rho*x)),axis=1)
 dmin=np.maximum(.10,dh-.05)[:,None];dmax=np.minimum(.25,dh+.05)[:,None]
 u=dmin/(1.-rho*dmin);v=dmax/(1.-rho*dmax)
 cc=logm(ca,cb,u,v)-lc+np.log((v-u)/(hi-lo))
 mass=np.minimum(1.,(q*np.exp(cc)).sum(1))
 assert np.max(cc)<1.e-5 and np.isfinite(mass).all()
 ans=dict(score=score,member=np.where(unique,index+1,0).astype('i2'),kind=np.where(unique,1+conn,0).astype('i1'),dhat=dh*unique,
     weight=prob,band=mass*unique,strong=unique&(prob>=.95)&(mass>=.95),end0=q[:,0]*conn*unique)
 if details:ans.update(logs=both)
 return ans

def templateEB(g,mode):
 if mode not in MODES:raise ValueError('Unknown EB mode')
 z=settingEB(g);spec=z.spec
 S={k:spec[k]for k in ('g','load_nodes1','down_kN','stations1','r','axes','frame_sd')}
 return dict(scheme=f'{group(mode)}_{g}_{mode}',geometry=S,sha256=digest(ROOT/f'input/G{g}.npz'),settings=dict(mode=mode,**dict(zip(('strain','ends','pairs_each_end','slip_sd_um'),MODES[mode]))),
   instructions='同载当前均值减健康均值，位移按载、站、XYZ，单位 μm。第一次仅填 delta_um，local 保留空对象。请确认机械荷载不变且无温度和支座偏差。',
   delta_um=np.full((8,len(z.s),3),None,dtype=object).tolist(),local={})
def fields(z,j,mode):
 e,ne,rpt,sd=MODES[mode];out={'members1':(j+1).tolist(),'ends1':(z.c[j]+1).tolist()}
 if e:out['strain_ue']=[[None]*8 for _ in range(3)]
 if ne:out['slip_um']=[[[None]*8 for _ in range(ne)]for _ in range(3)]
 return out
def finite(x,shape):
 a=np.asarray(x)
 if a.shape!=shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():raise ValueError(f'Expected complete real-valued array with shape {shape}')
 return a.astype(float)
def localinfer(data):
 if not isinstance(data,dict)or 'scheme'not in data:raise ValueError('Missing scheme')
 tag,g,mode=data['scheme'].split('_');g=int(g)
 if tag!=group(mode):raise ValueError('Check study and mode.')
 t=templateEB(g,mode)
 if any(data.get(k)!=t[k]for k in ('scheme','geometry','settings','sha256'))or set(data)!=set(t):raise ValueError('Input template differs from the locked design.')
 z=settingEB(g)
 y=finite(data['delta_um'],(8,len(z.s),3)).reshape(1,-1)/(z.sd*1.e6)
 m=initial(z,y);want=fields(z,m.j[0],mode);obs=data['local']
 if mode!='U'and obs=={}:
  return dict(stage='measure',requested_members1=want['members1'],order='杆身应变按所列三杆、八载。滑移按三杆、端、八载，A 只测起端。伸长为正。均为同载两状态之差。',
     next_input=dict(data,local=want))
 e,ne,rpt,sd=MODES[mode];E=U=None
 if mode!='U':
  if not isinstance(obs,dict)or set(obs)!=set(want)or any(obs[k]!=want[k]for k in ('members1','ends1')):raise ValueError('Use the requested members, order, ends and channels.')
  if e:E=finite(obs['strain_ue'],(3,8))[None]
  if ne:U=finite(obs['slip_um'],(3,ne,8))[None]
 elif obs!={}:raise ValueError('No local reading in mode U.')
 rule=J(rule_file(tag+'_rules.json'));assert digest(L/(tag+'.json'))==rule['plan']
 cutoff=rule['rules'][f'{g}_{mode}']['threshold']
 a=accept(z,m,base(z,m,E),mode,U,True)
 ranked=np.argsort(-a['logs'][0],kind='stable')
 pairs=[]
 for j in ranked[:6]:
  i=j%z.m
  pairs.append(dict(member1=int(i+1),kind='connection' if j>=z.m else 'body',relative_weight=float(np.exp(a['logs'][0,j]-logsumexp(a['logs'][0])))))
 limit=rows((T if (T/(tag+'.csv')).is_file()else ROOT/'结果')/(tag+'.csv'))
 counts=[x for x in limit if x['g']==str(g)and x['mode']==mode];assert len(counts)==3
 accuracy=all(int(x['meet'])for x in counts);risk=all(int(x['risk_pass'])for x in counts)
 hit=bool(a['score'][0]>cutoff);unique=bool(a['member'][0]);write=hit and bool(a['strong'][0])
 result=dict(stage='complete',scheme=data['scheme'],requested_members1=want['members1']if mode!='U'else[],alarm=hit,
  threshold=cutoff,score=a['score'][0],position_mechanism_test=accuracy,write_risk_test=risk,unique=hit and unique,leading=pairs[:3]if hit else[],provisional_write=write,
  note='排名权重仅在有损模型内归一，不能解释成实际可信度。连接端按给定先验平均。无局部观测时两类机制严格同分，排序不代表优先次序。未排除超出假定的误差源。',
  proposal=[],decision='保留原模型。')
 if hit and unique:
  i=int(a['member'][0]);k='body'if a['kind'][0]==1 else'connection';v=float(a['dhat'][0])
  result.update(estimate=dict(kind=k,member1=i,dhat=v,concentration=float(a['weight'][0]),mass_within_5pp=float(a['band'][0]),conditional_start_share=float(a['end0'][0])if k=='connection'else None))
  if write and risk and accuracy:
   result.update(proposal=[dict(member1=i,dhat=v)],decision='可按等效 EA 试算，仍须独立复测与换载。无法分开材料和截面变化，也未确定真实连接本构。')
  elif write:result['decision']='个例达到权重筛选值，方案整体验证未达到全部要求。只作诊断，暂缓修正。'
 if not unique and hit:result['decision']='有异常，杆位和成因存在并列解释，暂缓修正。'
 return result
if __name__=='__main__':
 p=ArgumentParser(description=__doc__);f=p.add_mutually_exclusive_group(required=True);f.add_argument('--input',type=Path);f.add_argument('--template',type=int,choices=[35,100])
 p.add_argument('--mode',choices=list(MODES),default='B');p.add_argument('--out',type=Path,required=True)
 p.add_argument('--form',type=Path)
 a=p.parse_args()
 if a.out.exists()or (a.form and (a.form.exists() or a.out.resolve()==a.form.resolve())):raise FileExistsError('Use a new file.')
 o=templateEB(a.template,a.mode)if a.template else localinfer(J(a.input))
 if a.form:
  if o.get('stage')!='measure':p.error('Use --form only when a second-stage measurement is requested.')
  dum(a.form,o['next_input'])
 dum(a.out,o);print(o.get('stage','template'),a.out)
