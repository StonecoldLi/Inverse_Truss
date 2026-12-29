"""Score only after observation and action files have been sealed."""
from conditions import *
def classify(p,se,q=4):
 # Three-bit set of disturbance types and most supported support location.
 se=np.asarray(se);score=abs(p[:,:len(se)])/se
 a=ndtri(1-.01/(2*len(se)))
 return a,score
def states(a,z,se):
 k=len(se);q=z.q;j=q+2
 t,s=classify(a,se)
 y=s>t
 load=y[:,:q].any(1)
 temp=y[:,q:j].any(1)
 if k==z.k:temp|=y[:,-1]
 shift=y[:,j:j+z.nz].any(1)
 pos=np.where(shift,s[:,j:j+z.nz].argmax(1),-1)
 return load.astype(int)+2*temp+4*shift,pos
def causal(z,phi,scores,se):
 q=z.q;j=q+2;n=len(phi);k=len(se)
 guess,loc=states(scores,z,se)
 truth=(abs(phi[:,:q]).max(1)>0).astype(int)+2*(abs(phi[:,q:j]).max(1)>0)+4*(abs(phi[:,j:-1]).max(1)>0)
 real=np.where(truth>=4,np.argmax(abs(phi[:,j:-1]),axis=1),-1)
 exact=guess==truth
 mae=abs(scores-phi[:,:k])
 row=dict(n=n,load_ok=((guess&1)==(truth&1)).sum(),temp_ok=((guess&2)==(truth&2)).sum(),support_ok=((guess&4)==(truth&4)).sum(),
          location_ok=(loc==real).sum(),set_ok=exact.sum(),complete=(exact&(loc==real)).sum(),complete_rate=(exact&(loc==real)).mean(),
          F_MAE_pp=mae[:,:q].mean(),T_MAE_K=mae[:,q].mean(),G_MAE_K=mae[:,q+1].mean(),
          s_all_MAE_um=mae[:,j:j+z.nz].mean(),s_active_MAE_um=mae[np.arange(n),np.maximum(real,0)+j][real>=0].mean() if (real>=0).any()else '',
          slope_MAE_K=mae[:,-1].mean()if k==z.k else '')
 return row,guess,truth,loc==real
def grade(quick=False):
 tag='Btest' if quick else'B'
 folder=R/'observed'/tag;file=folder/'plan.json'if quick else L/'B.json'
 seal=J(K/(tag+'_动作摘要.json'));assert seal['plan']==digest(file)
 checkdir(folder,seal['actions'])
 p=J(file);assert p['layout_hash']==digest(L/'B_layouts.json')
 out=[];param=[];cuts=[];conf=[];dims=[];states_total=[]
 for d in J(L/'B_layouts.json'):
  key=d['key'];cfg=folder/(key+'.json')
  if quick and not cfg.exists():continue
  z=setting(d);cf=J(cfg);lim=cf['thresholds'];meta=cf['parameters']
  for rec in cf['calibration']:
   name=key+'_'+rec['scenario']+'_cal.npz'
   y=vars(npz(folder/name))[rec['mode']];v=float(np.quantile(y,.96,method='higher'))
   assert v==rec['threshold'] and v<=lim[rec['mode']]
   cuts.append(dict(key=key,**rec,chosen=lim[rec['mode']]))
  for mode in p['methods']:
   assert lim[mode]==max(x['threshold'] for x in cf['calibration'] if x['mode']==mode)
   dims.append(dict(key=key,mode=mode,p=d['p'],base_reads=d['scalar_reads'],**{k:v for k,v in meta[mode].items()if k!='se'}))
  for sc in scenarios:
   raw={word:vars(npz(folder/f'{key}_{sc}_{word}.npz'))for word in ('H','D')}
   nn=p['nfit'];truth=cases(z,p['nD'],p['pop'],sc,2)
   for mode in p['methods']:
    u=lim[mode]
    HH=raw['H'][mode+'_score'];DD=raw['D'][mode+'_score']
    assert len(HH)==p['nH'] and len(DD)==p['nD'] and np.isfinite(HH).all() and np.isfinite(DD).all()
    alarm=DD>u;fa=(HH>u);hits=alarm&(raw['D'][mode+'_pre']==truth.i[:,None]+1).any(1)
    lead=alarm&(raw['D'][mode+'_lead']==truth.i+1)
    assert (~lead|hits).all()
    err=abs(truth.d-raw['D'][mode+'_dhat'])*100
    row=dict(key=key,g=d['g'],p=d['p'],scenario=sc,method=mode,threshold=u,**metric(fa.sum(),hits.sum(),len(HH),len(DD),p['M']),
             alarmD=alarm.mean(),first=lead.mean(),alarms_lead_near=int((alarm&(abs(raw['D'][mode+'_gap'])<=1e-8)).sum()),alarms_list_near=int((alarm&(abs(raw['D'][mode+'_edgegap'])<=1e-8)).sum()),d_MAE_correct_pp=err[lead].mean() if lead.any()else'')
    if mode in ('adapt','track'):
     rr=lead[:nn]
     row.update(nfit=nn,correct_lead=rr.sum(),d_before_pp=err[:nn][rr].mean() if rr.any()else'',
       d_after_pp=(100*abs(truth.d[:nn]-raw['D'][mode+'_d']))[rr].mean() if rr.any()else'')
    out.append(row)
   for part,word in [(1,'H'),(2,'D')]:
    t=cases(z,p['n'+word],p['pop'],sc,part);a=raw[word]
    for mode in ('read','nullfit','adapt','track'):
     se=z.tau[:-1] if mode=='read'else meta['adapt'if mode=='nullfit'else mode]['se']
     r,guess,true,loc=causal(z,t.phi[:nn],a[mode],se)
     tag0=dict(key=key,g=d['g'],scenario=sc,part=word,method=mode)
     param.append(dict(**tag0,**r))
     for j,c in Counter(guess).items():conf.append(dict(**tag0,actual=true[0],guess=j,count=c))
     if mode in ('adapt','track'):
      alarm=a[mode+'_score'][:nn]>lim[mode]
      cl=(~alarm) if part==1 else alarm&(a[mode+'_pre'][:nn]==t.i[:nn,None]+1).any(1)
      states_total.append(dict(**tag0,n=nn,simultaneous=(cl&loc&(guess==true)).sum(),fraction=(cl&loc&(guess==true)).mean()))
  print(key,'checked',flush=True)
 for suffix,x in [('',out),('_parameters',param),('_cal',cuts),('_confusion',conf),('_design',dims),('_joint',states_total)]:
  tab(T/(tag+suffix+'.csv'),x)
 if not quick:assert len(out)*2==p['M']
if __name__=='__main__':grade('test'in sys.argv[1:])

