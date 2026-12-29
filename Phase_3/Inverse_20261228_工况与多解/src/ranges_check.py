"""B33 independent endpoint check. Reconstruct element directions, full stiffness,
thermal loads, displaced restraints and support reactions from coordinates.
"""
from core import ROOT,base_model,T,K,R,rows,tab,np,time
from scipy.linalg import cho_factor,cho_solve
from ranges import layouts
from collections import defaultdict

def check(g,w,plans,tag='B33',storage=R):
 m=base_model(g);nf=len(m.free);nd=3*len(m.x);nm=len(m.c)
 fixed=np.array(sorted(set(range(nd))-set(m.free)))
 free=m.free;anch=fixed[fixed%3==2];support=anch//3+1
 loads=free[free%3==2];nodes=loads//3+1;q=len(loads)
 dc={int(j):i for i,j in enumerate(nodes)}
 assert len(support)>=w
 raw={(j,abs(2*t/(d['k']-1)-1))for d in plans for t,j in enumerate(d['load_nodes1'])}
 # Avoid representing +tau and -tau separately.
 cases=sorted(set((a,round(t,13)) for a,t in raw))
 jloads=[dc[a]for a,t in cases]
 tm=np.array([t for _,t in cases]);kk=len(cases)
 cc=np.zeros((nm,nd));lens=[]
 for i,(a,b) in enumerate(m.c):
  r=m.x[b]-m.x[a];l=np.sqrt(np.dot(r,r));lens.append(l)
  cc[i,3*b:3*b+3]=r/l;cc[i,3*a:3*a+3]=-r/l
 unit=np.array(lens);sc=m.E*m.A/unit
 p=q+2+len(anch);v=np.zeros((nd,p));f=np.zeros_like(v)
 v[anch,np.arange(q+2,p)]=1.e-6
 f[loads,np.arange(q)]=-9950.
 el=np.zeros((nm,p));el[:,q]=unit*.000012;el[:,q+1]=el[:,q]*np.array([{'upper_chord':1,'web':0,'lower_chord':-1}[r]for r in m.role])
 end=nf+nm;iz=end+np.flatnonzero(fixed%3==2)
 rawref=np.load(storage/f'ranges/G{g}_Z{w}.npz')
 low=np.full((nd+nm,kk),np.inf);high=-low;loNode=np.full((4,q),np.inf)
 assert low.shape==rawref['lo'].shape
 proofs=defaultdict(list);probes=[]
 for y in rows(T/(tag+'_endpoints.csv')):
  if int(y['g'])==g and int(y['active'])==w:proofs[int(y['member1'])].append(y)
 nb=0;balance=0.;total=0.;moment=0.
 for i1 in range(nm,-1,-1):
  k=sc.copy()
  if i1:k[i1-1]*=.75
  kbt=cc.T*k
  # Direct constrained solution, including prescribed displacements at every restraint.
  a=kbt@cc
  rhs=f+kbt@el-a[:,anch]@v[anch]
  lu=cho_factor(a[np.ix_(free,free)],check_finite=False)
  v[free]=cho_solve(lu,rhs[free],check_finite=False)
  N=(cc@v-el)*k[:,None]
  bal=a@v-kbt@el-f
  balance=max(balance,abs(bal[free]).max(),np.abs(cc.T@N-f-bal).max())
  F=f.copy();F[fixed]+=bal[fixed]
  F=F.reshape(-1,3,p)
  total=max(total,abs(F.sum(axis=0)).max())
  moment=max(moment,abs(np.cross(m.x[None,:,:],F.transpose(2,0,1)).sum(1)).max())
  out=np.vstack([v[free]*1000.,N/m.A[:,None]/1.e6,bal[fixed]/1000])
  if i1==0:
   reference=out[:,jloads]
   loNode[0]=out[iz,:q].min(0)
  fixedAbs=abs(out[:,q+2:])
  r=.65*abs(out[:,q+1])+100*(np.maximum.reduce(fixedAbs,1)if w==1 else fixedAbs.sum(1))
  x0=out[iz,:q]
  x1=np.minimum(.995*x0,1.005*x0)-r[iz,None]
  for jj,bv in enumerate([x0,x1-1.25*abs(out[iz,[q]])[:,None],x1-1.6*abs(out[iz,[q]])[:,None]],1):
   loNode[jj]=np.minimum(loNode[jj],np.min(bv,0))
  b=out[:,jloads]
  margin=abs(out[:,q,None])*(.35*tm+1.25)+r[:,None]
  np.minimum(low,np.minimum(b*.995,b*1.005)-margin,out=low)
  np.maximum(high,np.maximum(b*.995,b*1.005)+margin,out=high)
  for y in proofs[i1]:
   assert list(map(int,y['supports1'].split()))==list(support)
   v0=dc[int(y['load1'])]
   coef=np.zeros(p);coef[v0]=1+float(y['force_error_pct'])/100.
   tau=2*(int(y['slot1'])-1)/(int(y['k'])-1)-1.
   coef[q:q+2]=[float(y['T0_K'])+tau*float(y['Ta_K']),float(y['Tg_K'])]
   coef[q+2:]=list(map(float,y['dz_um'].split()))
   assert np.count_nonzero(coef[q+2:])==w
   name=y['output'];j=int(y['node_or_bar1'])-1
   if name=='member':h=nf+j
   else:
    dof=3*j+'XYZ'.index(y['axis'])
    if name=='reaction':h=end+int(np.where(fixed==dof)[0][0])
    else:h=int(np.where(free==dof)[0][0])
   val=out[h]@coef;err=abs(val-float(y['signed_value']))
   probes.append(dict(key=y['key'],metric=y['metric'],member1=i1,value=val,abs_error=err,unit=y['unit']))
   assert err<1.e-6
   nb+=1
 assert nb==9*len(plans) and balance<1.e-5 and total<1.e-5 and moment<1.e-4
 nerr=0.
 for y in rows((T if tag=='B33'else ROOT/'结果')/'B33_nodes.csv'):
  if int(y['g'])!=g or int(y['active'])!=w:continue
  for r,sname in enumerate(('nominal','loss_only','mid','any')):
   v1=loNode[r,dc[int(y['load1'])]]
   assert int(v1>=-1.e-9)==int(y[sname+'_ok'])
   nerr=max(nerr,abs(v1-float(y[sname+'_min_kN'])))
 err=max(np.max(abs(b-rawref[a]))for a,b in [('hi',high),('lo',low),('healthy',reference)])
 assert err<1.e-6 and nerr<1.e-6
 def rev(d):
  return [cases.index((node,round(abs(2*j/(d['k']-1)-1),13)))for j,node in enumerate(d['load_nodes1'])]
 lookup={d['key']:rev(d)for d in plans};nchan=0;cen=0.
 for y in rows(T/(tag+'_channels.csv')):
  if y['key']not in lookup:continue
  dof=3*(int(y['node1'])-1)+'XYZ'.index(y['axis'])
  if y['output']=='station':h=int(np.where(free==dof)[0][0])
  else:h=end+int(np.where(fixed==dof)[0][0])
  ids=lookup[y['key']];a=low[h,ids];b=high[h,ids];ref=reference[h,ids]
  for key1,value in zip(('nominal_min','nominal_max','min_value','max_value','span_with_zero','max_abs_change'),
    [min(ref),max(ref),min(a),max(b),max(0,max(b))-min(0,min(a)),max(max(ref-a),max(b-ref))]):
   cen=max(cen,abs(value-float(y[key1])))
  nchan+=1
 assert nchan==sum(d['p']*3+len(fixed)for d in plans) and cen<1.e-6
 # Comparison with B15 or B19 all-node outer bounds.
 if w==1:
  s0=next(x for x in rows(ROOT/'结果/B15_energy.csv') if x['g']==str(g)and x['title']=='all9.95'and x['changes']=='1')
  um=float(s0['displ_mm']);sm=float(s0['stress_MPa'])
 else:
  s=rows(ROOT/'核查/B19_四处支座.csv')
  um=max(float(x['mm'])for x in s);sm=max(float(x['MPa'])for x in s)
 amp=np.maximum(abs(low),abs(high))
 assert amp[:nf].max()<=um+1.e-7 and amp[nf:end].max()<=sm+1.e-7
 return dict(g=g,active=w,layouts=len(plans),endpoints=nm+1,n_combinations=kk,
   bounds=2*low.size,channels=nchan,witnesses=nb,channel_error=cen,endpoint_error=max(v['abs_error']for v in probes),
   signed_error=err,node_min_error=nerr,equilibrium_N=balance,total_N=total,max_moment_Nm=moment,max_abs_mm=amp[:nf].max(),
   outer_mm=um,max_abs_MPa=amp[nf:end].max(),outer_MPa=sm),probes

def run():
 all0=[];t=[];start=time.perf_counter()
 for (g,w),p in sorted(layouts().items()):
  y,v=check(g,w,p);all0.append(y);t+=v
  print(g,w,y['signed_error'],y['channel_error'],y['equilibrium_N'],y['max_moment_Nm'],round(time.perf_counter()-start,2),flush=True)
 tab(K/'B33_全刚度装配复算.csv',all0);tab(K/'B33_极值实例核对.csv',t)
if __name__=='__main__':run()
