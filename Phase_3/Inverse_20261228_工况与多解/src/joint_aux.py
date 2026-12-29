"""ED: a plug-in score combining independent condition records and a second set of local readings."""
from local_joint import *
from supports import setting
from design import parse,greedy,Design
def layoutED(p):
 a=J(L/'B20.json')['designs'];d=a[0 if p==2 else -1]
 assert 2<=p<=9
 if p>3:
  m,s,l,P,axes,sig,r=parse(d);u=Design(m,P,sig,axes,r)
  allowed=np.setdiff1d(np.arange(len(m.nodes)),l)
  order=greedy((u.A*u.B[l].sum(0))[allowed],u.w,p,seed=np.searchsorted(allowed,s))
  d=dict(d,stations1=(m.nodes[allowed[order]]+1).tolist(),p=p,scalar_reads=p*384)
 assert not set(d['stations1']).intersection(d['load_nodes1'])
 return dict(d,origin=d['key'],key='ED_'+str(p))
def setED(d):
 z=setting(d);z.noise_width=27;M=z.M
 assert z.k==15 and abs(z.delta*1.e6-.8963903307153642)<1e-10
 assert np.array_equal(z.tau,np.r_[np.full(10,.05),np.full(4,2.),.05])
 Q=z.A*z.tau[None,:]
 z.C=np.eye(z.n)+Q@Q.T;z.Cinv=np.linalg.inv(z.C)
 v=z.Cinv.reshape(z.q,z.h,z.q,z.h)
 z.W=np.einsum('ia,satb,ib->ist',z.V,v,z.V,optimize=True)
 z.x0=np.ones((M.m,z.q))
 M.logprior=np.log(M.w)-math.log(2)
 M.xa=.1/(1.-.1*M.rho);M.xb=.25/(1.-.25*M.rho)
 return z
def request(z,y,b):
 # Correction for all 15 conditions using their observed values. A common covariance for global difference.
 h=(y-b@z.A.T)@z.Cinv
 v=z.M
 n=z.N0[None]+(b@z.Jx.reshape(-1,z.k).T).reshape(len(b),v.m,z.q)
 score=(h.reshape(-1,z.h)@z.V.T).reshape(len(b),z.q,v.m).transpose(0,2,1)
 beta=(n*score).sum(-1)
 alpha=np.einsum('bik,ikl,bil->bi',n,z.W,n,optimize=False)
 l=logm(alpha,beta,v.xa,v.xb)+v.logprior
 j=np.argsort(-l,axis=1,kind='stable')[:,:3]
 m=NS(j=j,log=l,a=alpha,b=beta)
 w=base(v,m,None)
 w.slip=n[np.arange(len(b))[:,None],j]*1.e6/v.k[j,None]
 return m,w
def slipmode(r):
 # Effective standard deviation adjusted for within-state exchangeable errors.
 k=f'ED{r}';MODES[k]=(False,2,r,1.375*math.sqrt(1+.1*(r-1)))
 return k
def decide(z,m,w,r,obs,details=False):
 return accept(z.M,m,w,slipmode(r),obs,details)

def configED(key):
 p=J(L/'ED.json')
 return pick(p['designs'],key=key)
def templateED(key,r):
 if r not in (1,4,8):raise ValueError('Supported pair counts are 1, 4, 8 per end.')
 z=setED(configED(key));d=z.d
 return dict(scheme=f'ED_{key}_{r}',geometry={k:d[k]for k in ('g','load_nodes1','down_kN','stations1','r','axes','frame_sd','eta')},
  sha256=digest(ROOT/'input/G100.npz'),local_pairs=r,
  instructions='第一轮填 delta_um 和 aux。按载位、站、XYZ，当前减健康的均值差，单位 μm。辅助量按字段单位填差值。复测两端，按相同顺序重现两轮工况。仅作阶段三数值试算。',
  delta_um=np.full((8,len(z.s),3),None,dtype=object).tolist(),aux=dict.fromkeys(z.names),local={})
def inferED(value):
 if not isinstance(value,dict)or 'scheme' not in value:raise ValueError('Missing scheme.')
 tag,key,code=value['scheme'].split('_');r=int(code)
 raw=templateED(key,r);z=setED(configED(key))
 if set(value)!=set(raw)or any(value[x]!=raw[x]for x in raw if x not in ('delta_um','aux','local')):
  raise ValueError('Layout, calibration or measurement convention has changed.')
 if not isinstance(value['aux'],dict)or set(value['aux'])!=set(z.names):raise ValueError('Check independent records.')
 b=finite([value['aux'][x] for x in z.names],(15,))[None]
 y=finite(value['delta_um'],(8,len(z.s),3)).reshape(1,-1)/(z.delta*1.e6)
 m,w=request(z,y,b);j=m.j[0];mode=slipmode(r)
 want=fields(z.M,j,mode);local=value['local']
 if local=={}:
  return dict(stage='measure',requested_members1=want['members1'],
     order=f'三杆、两端、八载。各端 {r} 对，伸长为正，录入同载两状态的均值差。缺测不可填零。',
     next_input=dict(value,local=want))
 if not isinstance(local,dict)or set(local)!=set(want)or any(local[k]!=want[k]for k in ('members1','ends1')):
  raise ValueError('Use all three requested members with both ends in the specified order.')
 obs=finite(local['slip_um'],(3,2,8))
 a=decide(z,m,w,r,obs[None],True);M=z.M
 rule=J(rule_file('ED_rules.json'))
 assert digest(L/'ED.json')==rule['plan']
 cutoff=rule['rules'][f'{key}_{r}']['threshold']
 ranked=np.argsort(-a['logs'][0],kind='stable')
 logs=a['logs'][0];weight=np.exp(logs-logsumexp(logs))
 items=[dict(member1=int(i%M.m+1),kind='connection'if i>=M.m else'body',relative_weight=float(weight[i]))for i in ranked[:3]]
 file='ED_summary.csv'
 bound=pick(rows((T if(T/file).is_file()else ROOT/'结果')/file),key=key,r=r)
 hit=bool(a['score'][0]>cutoff);unique=bool(a['member'][0]);write=bool(a['strong'][0])and hit;ok=bool(int(bound['both']))
 result=dict(stage='complete',scheme=value['scheme'],requested_members1=want['members1'],alarm=hit,threshold=cutoff,score=float(a['score'][0]),
  test_all_conditions=ok,unique=hit and unique,leading=items if hit else[],provisional_write=write,proposal=[],decision='保留原模型。',
  note='分数按工况记录近似计算。相对权重仅在有损假设中归一。同一杆可以有不同解释，并列时输出顺序没有优先含义。仅检验所列工况，不含多杆、非线性接头或复测时工况再变。需独立核实加载、温度、支座、基准及误差。')
 if hit and unique:
  i=int(a['member'][0]);k='body'if a['kind'][0]==1 else'connection';d=float(a['dhat'][0])
  result['estimate']=dict(kind=k,member1=i,dhat=d,concentration=float(a['weight'][0]),mass_within_5pp=float(a['band'][0]),
                          conditional_start_share=float(a['end0'][0]) if k=='connection'else None)
  if write and ok:
   result.update(proposal=[dict(member1=i,dhat=d)],decision='允许另存等效 EA 试算模型。需复测并另验新载。未确定材料、面积或接头具体本构。')
  elif not ok:result['decision']='该方案未通过全部工况检验，暂缓修正。'
  else:result['decision']='个例证据弱或幅值分散，暂缓修正。'
 elif hit:result['decision']='位置与机制有并列解释，暂缓修正。'
 return result
if __name__=='__main__':
 ap=ArgumentParser(description=__doc__)
 g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--input',type=Path);g.add_argument('--template',choices=['P2','P3','X3','P4'])
 ap.add_argument('--pairs',type=int,choices=(1,4,8),default=1);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--form',type=Path)
 opt=ap.parse_args()
 if opt.out.exists()or(opt.form and(opt.form.exists()or opt.form.resolve()==opt.out.resolve())):raise FileExistsError('Use new output paths.')
 ans=templateED(opt.template,opt.pairs)if opt.template else inferED(J(opt.input))
 if opt.form:
  if ans.get('stage')!='measure':ap.error('Request a form only after the initial measurement.')
  dum(opt.form,ans['next_input'])
 dum(opt.out,ans)
 print(ans.get('stage','template'),opt.out)
