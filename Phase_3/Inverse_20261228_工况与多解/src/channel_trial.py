"""A9: independent calibration/holdout on locked four-channel layouts. CSV entries are oriented coordinates."""
from channel_screen import *
from score import Solver,cat,dev
from channels import templates
def lock():
 m=stage(100);s=R/'channels';q=[]
 def reg(x,name):
  C=np.asarray(x['channels0'],dtype=int);l=np.searchsorted(m.nodes,np.asarray(x['loads1'],int)-1)
  st=np.unique(C//3);d=fixed_input(m,st,l,10.,'分向')
  v=dict(**d,channel_nodes1=(m.nodes[C//3]+1).tolist(),channel_axes=['XYZ'[j%3]for j in C],sigma=1.25,r=4,k=4,p=len(st),n=17,scalar_reads=len(C)*32)
  if any(all(z[k]==v[k]for k in v)for z in q):return
  q.append(dict(**v,key='A9_'+str(len(q)+1).zfill(3),origin=name))
 for name in ['mixed4','Z4']:
  x=J(s/f'design_{name}.json');a=max((v for v in x if v['pop']==3),key=lambda v:v['score'])
  reg(a,name)
 for p in [2,3,4]:
  for dis in [0,1]:
   x=[x for x in J(s/'chosen.json')if x['p']==p and x['dis']==dis and x['level']==3]
   assert len(x)==3
   reg(max(x,key=lambda v:v['r95']),f'p{p}_'+('disjoint'if dis else'overlap'))
 d=pick(J(L/'Axis.json')['designs'],key='Axis_026')
 st,l=indices(m,d);assert d['axes']=='Z'and d['p']==5
 reg(dict(channels0=st*3+2,loads1=d['load_nodes1']),'Axis_026')
 plan=dict(pop=154,ncal=500000,nH=500000,nD=500000,quantile=.953,M=2*len(q),designs=q,plan=digest(L/'A9.md'))
 file=L/'A9.json'
 if not file.exists():dum(file,plan)
 else:assert J(file)==plan
 print('A9 locked',len(q),digest(file),flush=True)
def inference(d,cfg):
 m=stage(100);T0=templates(m,d);sol=Solver(T0,m.rho,m.w)
 n=cfg['nD'];pop=cfg['pop'];i,x=truth(m,n,pop,100);out={};u=hashlib.sha256()
 def call(f,n):
  a=[]
  for Y in observe(T0,m.rho,n,i if f==2 else None,x,[pop,100,f],8192):
   u.update(Y.tobytes());r=sol.solve(Y)
   a.append(r['score'] if f<2 else r)
  return np.concatenate(a)if f<2 else cat(a)
 out['cal']=call(0,cfg['ncal']);out['threshold']=np.quantile(out['cal'],cfg['quantile'],method='higher')
 out['Hscore']=call(1,cfg['nH']);a=call(2,n)
 out.update(Dscore=a['score'],Dpre=a['pre'],Dlead=a['lead'],y_sha=np.array(u.hexdigest()))
 return out
def main(tag="A9"):
 if tag=="A9" and not (L/'A9.json').exists():lock()
 dfile=L/(tag+'.json');plan=J(dfile);folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True);t=time.perf_counter()
 assert digest(L/(tag+'.md'))==plan['plan']
 for d in plan['designs']:
  f=folder/(d['key']+'.npz')
  if not f.exists():store(f,**inference(d,plan))
  print(dev,d['key'],round(time.perf_counter()-t,1),flush=True)
 err=K/(tag+'_动作摘要.json');rec=dict(inputs=digest(dfile),actions=integrity(folder))
 if err.exists():assert J(err)==rec
 else:dum(err,rec)
 checkdir(folder,J(err)['actions']);assert digest(dfile)==J(err)['inputs']
 m=stage(100);i,x=truth(m,plan['nD'],plan['pop'],100)
 out=[];extra=[]
 for d in plan['designs']:
  a=npz(folder/(d['key']+'.npz'));u=a.threshold.item();assert u==np.quantile(a.cal,plan['quantile'],method='higher')
  H=a.Hscore>u;alarm=a.Dscore>u;hit=alarm&(a.Dpre==i[:,None]+1).any(1);first=alarm&(a.Dlead==i+1)
  overlap=len(set(d['stations1'])&set(d['load_nodes1']))
  v=dict(key=d['key'],g=100,origin=d['origin'],p=d['p'],channels=len(d['channel_nodes1']),raw=d['scalar_reads'],axes=''.join(d['channel_axes']),
         overlap=overlap,threshold=u,**metric(H.sum(),hit.sum(),len(H),len(alarm),plan['M']),first=first.mean(),alarm=alarm.mean(),
         sensors=' '.join(str(a)+b for a,b in zip(d['channel_nodes1'],d['channel_axes'])),loads=' '.join(map(str,d['load_nodes1'])))
  out.append(v);print(v['key'],v['sensors'],v['loads'],v['lo'],v['ahi'])
  for k in [*np.unique(m.role),'mild']:
   sel=x<=.15 if k=='mild'else m.role[i]==k
   extra.append(dict(key=d['key'],group=k,n=sel.sum(),hits=hit[sel].sum(),R3=hit[sel].mean(),first=first[sel].mean()))
 tab(T/(tag+'.csv'),out);tab(T/(tag+'_groups.csv'),extra)
if __name__=='__main__':main()
