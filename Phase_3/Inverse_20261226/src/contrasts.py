from evaluate import *
def classify(M):
 rho=M.rho; u=M.k*.1/(1-.1*rho)*np.linalg.norm(M.V,axis=0)**2
 important=u>=np.quantile(u,.75)
 weak=.1/(1-.1*rho)*np.linalg.norm(M.V,axis=0)*np.linalg.norm(M.N[:,:2],axis=1)/np.sqrt(2)/1.25e-6<2.4864748605
 stress=abs(M.N[:,:2]).max(1)/M.A/1.e6
 cls={'all':rho>=0,'important':important,'lowU_intersection':important&weak,'low':weak}
 cls.update({s:M.group==s for s in ['upper_chord','lower_chord','end_web','inner_web']})
 cls.update(stress_lt10=stress<10,stress_10to20=(stress>=10)&(stress<20),stress_ge20=stress>=20,red_lt10=1-rho<.1,red_10to20=(1-rho>=.1)&(1-rho<.2),red_ge20=1-rho>=.2)
 return cls,stress
def breakdown():
 r=OUT/'runs/confirm';pl=check(r)
 arms=list(pl['spec']);rows=[];summary=[];ex=[]
 pairs=[('J','R'),('P_opt','R'),('J','P_opt'),('J','P'),('JS','J'),('JG','J'),('TY','Tcut'),('TYplus','R'),('JE','J'),('L','R'),('TY','R'),('P','P_opt')]
 for g in pl['graphs']:
  M=model(g);y=get(r/f'truth/g{g}.npz');z={k:one(r,g,k,y) for k in arms};cls,stress=classify(M)
  for h,v in cls.items():
   sel=(y.st==2)&v[y.t];n=sel.sum()
   for k,b in pairs:
    l=z[k].hit[sel];a=z[b].hit[sel]
    rows.append(dict(g=g,method=k,ref=b,group=h,m=v.sum(),n=n,refhit=a.sum(),hit=l.sum(),gain=(l&~a).sum(),loss=(~l&a).sum(),miss=(~l).sum(),delta=mean(l.astype(float)-a)))
  for h in ('upper_chord','lower_chord','end_web','inner_web'):
   for m in (1,-1):
    sel=np.flatnonzero((y.st==2)&(M.group[y.t]==h)&((z['J'].hit.astype(int)-z['R'].hit)==m))
    if len(sel):
     i=sel[0];a=y.t[i]
     ex.append(dict(g=g,row=i,group=h,change=m,member1=a+1,d=y.d[i],stress=stress[a],redundancy=1-M.rho[a],**{k:' '.join(str(h) for h in z[k].o.issued[i] if h) for k in ['R','J','L','P_opt']}))
 for k,b in pairs:
  for h in cls:
   a=[z for z in rows if (z['method'],z['ref'],z['group'])==(k,b,h)];v=[u['delta'] for u in a if u['n']]
   if not v:continue
   m,l,u=boot(v,pl['key'])
   w={q:sum(u[q] for u in a) for q in 'm n refhit hit gain loss miss'.split()}
   summary.append(dict(method=k,ref=b,group=h,graphs=len(v),**w,ref_rate=w['refhit']/w['n'],rate=w['hit']/w['n'],delta=m,lo=l,hi=u))
 tab(OUT/'tables/design_strata.csv',summary);tab(OUT/'tables/design_graph_strata.csv',rows);tab(OUT/'tables/design_examples.csv',ex)
 assert sum(z['m'] for z in rows if z['method']=='J' and z['ref']=='R' and z['group']=='lowU_intersection')==99
def threshold(name):
 r=OUT/'runs'/name;pl=check(r);keys=pl['primary'];ag={}
 for k in keys:
  zs=[one(r,g,k) for g in pl['graphs']];q=np.concatenate([z.a.score[z.C] for z in zs])
  h=np.sort(np.concatenate([z.a.score[z.H] for z in zs]));d=np.sort(np.concatenate([z.a.score[z.D&z.pre] for z in zs]))
  ag[k]=(q,h,d)
 R=rng(pl['key'],87);n=len(q);j=(960*n+999)//1000-1;rows=[]
 for i in range(1000):
  ix=R.integers(0,n,n);r0={'rep':i}
  for k,(q,h,d) in ag.items():
   x=np.partition(q[ix],j)[j]
   r0.update({k+'_tau':x,k+'_alpha':1-np.searchsorted(h,x,'right')/len(h),k+'_r3':(len(d)-np.searchsorted(d,x,'right'))/pl['n'][2]})
  rows.append(r0)
 tab(r/'cal_boot.csv',rows)
 tab(r/'cal_range.csv',[dict(metric=k,**dict(zip(['p025','median','p975'],np.quantile([v[k] for v in rows],[.025,.5,.975])))) for k in rows[0] if k!='rep'])
if __name__=='__main__':
 if sys.argv[1]=='confirm':breakdown()
 threshold(sys.argv[1])
