"""Prospective tests of all zero, single, pair and triple supports on G100 with measured nuisance."""
from c3score import *
from conditions import cases
from ccases import heldout
from outsider import held_three
def configuration(quick,cycles=20):
 return dict(pop=135 if quick else 130,ncal=130 if quick else 2000,ntest=160 if quick else 5000,
  ps=[3,9],designs=[scheme(p) for p in [3,9]],loops=cycles,coverage=[.99,.975,.975,.975],
  forms=['healthy','single','double','triple'],conditions=['clean','drift'],M=64,MD=48,plan=digest(L/'C3.md'))
def truth(z,cfg,sc,part):
 n=cfg['ntest']if part=='test'else cfg['ncal'];pn=int(part=='test')
 h=cfg['conditions'].index(sc)
 r=rng(cfg['pop'],9,h,pn);J0=np.full((4*n,3),z.m,int)
 kind=np.repeat(np.arange(4),n)
 for k in [1,2,3]:
  v=r.choice(z.m,(n,k),p=z.w)
  while k>1:
   same=(np.diff(np.sort(v),axis=1)==0).any(1)
   if not same.any():break
   v[same]=r.choice(z.m,(same.sum(),k),p=z.w)
  J0[kind==k,:k]=np.sort(v,axis=1)
 d=r.uniform(.1,.25,J0.shape)*(J0<z.m);perm=r.permutation(len(d))
 phi=cases(z.b,len(d),cfg['pop']+h,sc,pn).phi
 ids=J0[perm];scale=z.m+1
 code=lambda b:(b[:,0]*scale+b[:,1])*scale+b[:,2]
 v=code(z.catalog);a=v.argsort();index=a[np.searchsorted(v[a],code(ids))]
 assert np.array_equal(z.catalog[index],ids)
 return NS(I=ids,d=d[perm],typ=kind[perm],index=index,phi=phi)
def observe(z,cfg,sc,part):
 t=truth(z,cfg,sc,part);n=len(t.d)
 g=rng(cfg['pop'],10,cfg['conditions'].index(sc),int(part=='test'))
 e=g.standard_normal((n,z.q,27))[:,:,:z.h].reshape(n,-1)
 b=t.phi+z.b.tau*g.standard_normal(t.phi.shape)
 y=forward(z,t.I,t.d,t.phi)+e
 return y,b
def hash_input(y,b):
 q=hashlib.sha256()
 for x in [y,b]:q.update(x.tobytes())
 return q.hexdigest()
def generate(z,sc,part,cfg,method,cut=None):
 y,b=observe(z,cfg,sc,part)
 Y=project3(z,y,b)
 o=method.predict(Y,cfg['loops'],cut)
 o['digest']=np.array(hash_input(y,b))
 if cut is not None:
  I=z.catalog[o['win']]
  r,theta=post(z,I,o['d'],y,b)
  o.update(theta=theta,r2=r,flag=r>z.limit)
 return o
def calibrate(z,sc,cfg,f):
 o=npz(f);y,b=observe(z,cfg,sc,'cal')
 assert hash_input(y,b)==o.digest
 t=truth(z,cfg,sc,'cal')
 f0=score3(z,project3(z,y,b),cfg['loops'],t.index[:,None])[0][:,0]
 gap=o.value-f0;assert gap.min()>-1.e-5
 lim=[]
 for i,prob in enumerate(cfg['coverage']):
  val=gap[t.typ==i];j=math.ceil(prob*(len(val)+1))-1
  lim.append(max(0.,float(np.sort(val)[j])))
 return lim
def plan(quick):
 tag='Cpilot4' if quick else'C3';folder=R/'observed'/tag;folder.mkdir(parents=True,exist_ok=True)
 f=folder/'trial.json'if quick else L/'C3.json'
 cfg=J(f) if f.exists()else configuration(quick)
 assert cfg==configuration(quick,cfg['loops'])
 if not f.exists():dum(f,cfg)
 return tag,folder,f,cfg
def issue(quick):
 tag,folder,f,cfg=plan(quick)
 print(tag,dev,digest(f),flush=True)
 checks=[];ts=time.perf_counter()
 for p in cfg['ps']:
  z=prepare3(p);M=Rank(z);checks.append(check(z))
  path=folder/f'p{p}';path.mkdir(exist_ok=True)
  cutfile=path/'rule.json'
  for phase in ('cal','test'):
   c=None if phase=='cal'else J(cutfile)['cut']
   for sc in cfg['conditions']:
    target=path/(sc+'_'+phase+'.npz')
    if not target.exists():store(target,**generate(z,sc,phase,cfg,M,c))
    print('inferred',p,phase,sc,round(time.perf_counter()-ts,2),flush=True)
   if phase=='cal':
    val=[calibrate(z,sc,cfg,path/(sc+'_cal.npz'))for sc in cfg['conditions']]
    spec=dict(values=val,cut=np.max(val,0).tolist())
    if not cutfile.exists():dum(cutfile,spec)
    else:assert np.allclose(J(cutfile)['cut'],spec['cut'])
    print('calibrated',p,spec['cut'],flush=True)
  del M,z;torch.cuda.empty_cache()
 tab(K/(tag+'_刚度核验.csv'),checks)
 rec=dict(plan=digest(f),actions=integrity(folder));seal=K/(tag+'_动作摘要.json')
 if seal.exists():assert J(seal)==rec
 else:dum(seal,rec)
def act(z,h,o,t,policy):
 I=z.catalog[o.win]
 if policy=='none':mask=np.zeros_like(o.common)
 elif policy=='shared':mask=o.common
 else:
  mask=o.alarm&(o.size==1) if policy=='unique'else o.alarm
  mask=mask[:,None]&(I!=z.m)
 edits=NS(I=np.where(mask,I,z.m),d=np.where(mask,o.d,0.))
 hit=edits.I[:,:,None]==t.I[:,None,:]
 ok=(hit.any(2)&mask)
 wrong=(mask&~ok).any(1)
 ade=np.abs(edits.d-np.where(hit,t.d[:,None,:],0.).sum(2))*ok
 joint=wrong|(ade>.05).any(1)
 exact=~wrong&(mask.sum(1)==t.typ)
 return NS(selection=edits,correct=ok.sum(1),d_sum=ade.sum(1),write=mask.any(1),wrong=wrong,joint=joint,exact=exact,tight=exact&~joint)
def test_one(z,cfg,sc,path):
 o=npz(path/(sc+'_test.npz'));cut=J(path/'rule.json')['cut']
 y,b=observe(z,cfg,sc,'test')
 assert hash_input(y,b)==o.digest
 t=truth(z,cfg,sc,'test');v=project3(z,y,b)
 w,dx=score3(z,v,cfg['loops'],t.index[:,None]);gap=o.value-w[:,0]
 assert gap.min()>-1.e-5
 ref=actual(z,t.I,dx[:,0],v);fiterr=np.max(abs(ref-w[:,0]))
 assert fiterr<1.e-6
 inset=gap<=np.array(cut)[t.typ]+1.e-8
 best=o.win==t.index
 assert np.all(best[(o.size==1)&inset])
 h=heldout(z);U,N=held_three(z,h,t);actions=[];brief=[]
 for k,name in enumerate(cfg['forms']):
  a=t.typ==k;n=int(a.sum());theta=np.abs(o.theta[a]-t.phi[a]).mean(0)
  success=o.alarm[a]if k==0 else o.alarm[a]&best[a]
  low,hi=cp(int(success.sum()),n,.05/(2*cfg['M']))
  brief.append(dict(p=len(z.s),scenario=sc,form=name,n=n,alarms=int(o.alarm[a].sum()),alert=int(o.flag[a].sum()),rate=success.mean(),target=success.sum(),lo=low,hi=hi,
     exact_lead=best[a].sum(),inside=inset[a].mean(),median_size=np.median(o.size[a]),kept_max=o.size[a].max(),cut=cut[k],F_MAE_pp=theta[:8].mean(),
     T_MAE_K=theta[8],G_MAE_K=theta[9],s_mean_MAE_um=theta[10:14].mean(),trend_MAE_K=theta[-1],physical_error=np.max(o.physical_error[a]),fiterr=fiterr))
 for policy in ('none','best','unique','shared'):
  a=act(z,h,o,t,policy);u,n=held_three(z,h,a.selection)
  eu=((u-U)**2).mean((1,2));en=((n-N)**2).mean((1,2))
  if policy=='shared':assert not np.any(inset&a.wrong)
  for k,name in enumerate(cfg['forms']):
   sel=t.typ==k;m=int(sel.sum());wr=int(a.write[sel].sum());den=m if k==0 else wr
   bad=int(a.wrong[sel].sum());risk=int(a.joint[sel].sum())
   lo,hi=cp(bad,den,.05/(2*cfg['M']))if den and policy!='none' else(0.,1.)
   lb,ub=cp(risk,den,.05/(2*cfg['MD']))if den and policy!='none' else(0.,1.)
   nr=a.correct[sel].sum()
   actions.append(dict(p=len(z.s),scenario=sc,form=name,policy=policy,n=m,writes=wr,den=den,wrong=bad,wrong_rate=bad/den if den else'',lo=lo,hi=hi,
    bad=risk,bad_rate=risk/den if den else'',bad_lo=lb,bad_hi=ub,good_writes=nr,d_mae_pp=100*a.d_sum[sel].sum()/nr if nr else'',
    complete=a.exact[sel].sum(),fraction=a.exact[sel].mean(),tight=a.tight[sel].sum(),tight_frac=a.tight[sel].mean(),
    u_um=math.sqrt(eu[sel].mean()),n_N=math.sqrt(en[sel].mean())))
 # Sensitivity of the fitted support's score to iterations, holding its location fixed.
 refined=score3(z,v,60,o.win[:,None])[0][:,0]
 prev=o.value;assert (refined-prev).min()>-1.e-6
 stat=dict(p=len(z.s),scenario=sc,n=len(y),median_change=np.median(refined-prev),p99_change=np.quantile(refined-prev,.99),max_change=np.max(refined-prev),
    above1=((refined-prev)>1).sum(),above01=((refined-prev)>.1).sum())
 return brief,actions,stat
def grade(quick=False):
 tag,folder,f,cfg=plan(quick)
 ref=J(K/(tag+'_动作摘要.json'));assert digest(f)==ref['plan']
 checkdir(folder,ref['actions'])
 out=[];detail=[];verify=[]
 for p in cfg['ps']:
  z=prepare3(p)
  for sc in cfg['conditions']:
   b,a,e=test_one(z,cfg,sc,folder/f'p{p}')
   print('graded',p,sc,'top',[round(x['rate'],3) for x in b],'wrote',[x['writes'] for x in a[-4:]],'complete',[x['complete']for x in a[-4:]],flush=True)
   out+=b;detail+=a;verify.append(e)
 tab(T/(tag+'.csv'),out);tab(T/(tag+'_actions.csv'),detail);tab(K/(tag+'_迭代核查.csv'),verify)
if __name__=='__main__':
 quick='test' in sys.argv[1:]
 if 'grade'not in sys.argv[1:]:issue(quick)
 grade(quick)
