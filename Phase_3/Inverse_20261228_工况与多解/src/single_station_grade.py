"""Separate post-seal evaluator. Reconstruct simulated labels, tally all prespecified events, then bound them."""
from core import ROOT,base_model,stage,rng,weight,tab,J,dum,digest
from design import parse,templ
from pathlib import Path
import shutil,math,argparse,numpy as np
from scipy.stats import beta,binom
from scipy.special import ndtr,ndtri
BASE=ROOT/'附录/单站换载核查'
def check(folder):
 lock=J(folder/'lock.json');seal=J(folder/'sealed.json')
 assert digest(folder/'lock.json')==seal['lock'] and digest(BASE/'protocol.json')==lock['plan_sha256']
 assert not lock['test_mode'] and J(BASE/'protocol.json')==lock['parameters']
 for f,h in lock['sources'].items():assert digest(ROOT/f)==h
 assert set(seal['actions'])=={'calibration.npz',*(f'action{j}.npz'for j in range(1,5))}
 for file,h in seal['actions'].items():assert digest(folder/file)==h
 for f,h in lock['parameters']['digests'].items():assert digest(ROOT/f)==h
 return lock['parameters'],lock['names']
def labels(n,i,p,m):
 u=rng(p['main'],i,100)
 if i==2:return u.choice(75,n,p=weight(m.role)),u.uniform(.1,.25,n)
 if i==3:
  ix=u.permutation(np.repeat(np.arange(75,dtype='int16'),p['permember']))
  return ix,u.uniform(.10,.25,len(ix))
 if i==4:return np.full(n,p['id1']-1,dtype=int),np.full(n,p['damage_rate'])
 raise ValueError(i)
def tally(idx,amp,hits,alarms,phase,names,model,theta,stat,pairs):
 # Fixed sample sizes per member, conditional sizes in the damage bins.
 b=np.searchsorted([.15,.20],amp,side='right')
 if phase==3:
  codes=[idx,idx*3+b]
 else:
  codes=[np.zeros(len(hits),dtype='int16')]
 for code in codes:
  groups=int(code.max())+1
  count=np.bincount(code)
  assert np.all(count>0)
  if phase==3:assert groups in (75,225)
  def total(a):return np.asarray([np.bincount(code,weights=v,minlength=groups)for v in a.T]).T.astype(int)
  h=total(hits);ar=total(alarms)
  ga=total(hits[:,3:]&~hits[:,:3]);lo=total(~hits[:,3:]&hits[:,:3])
  assert np.array_equal(ga-lo,h[:,3:]-h[:,:3])
  for t,n in enumerate(count):
   w=t if groups==75 else t//3 if groups==225 else int(idx[0]) if phase==4 else None
   kind='member' if groups==75 else 'severity' if groups==225 else 'overall'if phase==2 else 'fixed'
   label=dict(scope=kind,member1=w+1 if w is not None else '',role=model.role[w]if w is not None else '',
              bin1=1+t%3 if groups==225 else '',n=int(n))
   for a,key in enumerate(names):
    stat.append(dict(**label,method=key,threshold=theta[a],success=int(h[t,a]),no_alarm=int(n-ar[t,a]),not_listed=int(ar[t,a]-h[t,a])))
   for a,u in enumerate('IUR'):
    pairs.append(dict(**label,method=u,gain=int(ga[t,a]),loss=int(lo[t,a]),both=int(h[t,a]-lo[t,a]),neither=int(n-h[t,a]-ga[t,a])))
def bounds(records,key,prefix,tail):
 n=np.array([r['n']for r in records]);k=np.array([r[key]for r in records])
 assert np.all((k>=0)&(k<=n))
 a=np.zeros(len(k));b=np.ones(len(k))
 l=k>0;u=k<n
 a[l]=beta.ppf(tail,k[l],n[l]-k[l]+1);b[u]=beta.isf(tail,k[u]+1,n[u]-k[u])
 err=max(np.abs(binom.sf(k[l]-1,n[l],a[l])-tail).max(),np.abs(binom.cdf(k[u],n[u],b[u])-tail).max())
 assert err<1e-10,err
 for r,v,x,y in zip(records,k/n,a,b):r.update({prefix+'rate':v,prefix+'lo':x,prefix+'hi':y})
 return float(err)
def diagnostics(p):
 rows=[];d=p['damage_rate']
 for j,design in enumerate(p['designs']):
  m=parse(design)[0];T=templ(design)
  for mode,eta in [('I',0.),('R',p['eta'])]:
   V=T/np.sqrt(1+(design['r']-1)*eta);lens=(V**2).sum(1)
   c=d/(1-m.rho*d);mag=c[:,None]*V
   opt=(mag@V.T)/np.maximum(lens,1.e-200)
   opt=opt.clip(.1/(1-m.rho*.1),.25/(1-m.rho*.25))
   dist=np.linalg.norm(mag[:,None]-opt[:,:,None]*V[None,:,:],axis=2)
   np.fill_diagonal(dist,np.inf);nearest=dist.argmin(1)
   for i,a in enumerate(mag):
    q=int(nearest[i]);assert q!=i;c2=opt[i,q];sep=float(np.linalg.norm(a))
    rows.append(dict(method=mode+str(design['k']),member1=i+1,role=m.role[i],
     signal_norm=sep,known_member_detection_ceiling=float(ndtr(sep+ndtri(.05))),
     near_member1=q+1,near_damage=c2/(1+c2*m.rho[q]),separation=float(dist[i,q]),
     sd_difference_um=design['sigma']*np.sqrt(2*((1-eta)/design['r']+eta))))
 return rows
def grade(folder,dest):
 p,names=check(folder)
 assert names==['I4','U4','R4','I8','U8','R8']
 m=base_model(100)
 with np.load(folder/'calibration.npz')as a:
  theta=a['threshold'];z=a['stat'];assert z.shape==(p['ncal'],2)
  for u,design in enumerate(p['designs']):
   assert theta[3*u]==theta[3*u+1]==design['threshold']
   assert np.sort(z[:,u])[math.ceil(.96*(p['ncal']-1))]==theta[3*u+2]
 stats=[];pairs=[];qc=[]
 expected=[0,p['healthy'],p['population'],p['permember']*75,p['fixed']]
 for i in range(1,5):
  with np.load(folder/f'action{i}.npz',allow_pickle=False)as a:
   score,raw,alarms,ties=a['score'],a['names'],a['alarm'],a['tie']
  n=len(score);assert n==expected[i] and score.shape==(n,6) and raw.shape==(n,6,3) and alarms.shape==ties.shape==score.shape
  assert np.isfinite(score).all()and np.all((score>theta)==alarms)
  assert raw.max()<=75 and np.all(raw[~alarms]==0)
  for l,r in ((0,1),(0,2),(1,2)):
   assert np.all((raw[:,:,l]!=raw[:,:,r])|(raw[:,:,r]==0))
  qc.append(dict(phase=i,rows=n,active_tie_diffs=int((alarms&ties).sum()),any_tie_diffs=int(ties.sum())))
  if i==1:
   for j,name in enumerate(names):
    stats.append(dict(scope='healthy',member1='',role='',bin1='',n=n,method=name,threshold=theta[j],success=int(alarms[:,j].sum()),no_alarm=int((~alarms[:,j]).sum()),not_listed=''))
  else:
   ids,amp=labels(n,i,p,m)
   hit=((raw==ids[:,None,None]+1).any(axis=2))&alarms
   tally(ids,amp,hit,alarms,i,names,m,theta,stats,pairs)
  del score,raw,alarms,ties
 assert len(stats)==6*303 and len(pairs)==3*302 and len(stats)+len(pairs)*2==p['intervals']
 tail=p['alpha']/(2*p['intervals'])
 errs=[bounds(stats,'success','',tail),bounds(pairs,'gain','gain_',tail),bounds(pairs,'loss','loss_',tail)]
 for a in pairs:
  a.update(delta=(a['gain']-a['loss'])/a['n'],delta_lo=a['gain_lo']-a['loss_hi'],delta_hi=a['gain_hi']-a['loss_lo'])
  a['comparison']='gain'if a['delta_lo']>0 else 'loss'if a['delta_hi']<0 else 'undecided'
 for r in stats:
  healthy=r['scope']=='healthy'
  assert r['success']+r['no_alarm']+(0 if healthy else r['not_listed'])==r['n']
  r['event']='false_alarm'if healthy else 'alarm_and_true_member_in_list'
  r['target_met']=int(r['hi']<=.05 if healthy else r['lo']>=.80)
 dest.mkdir(exist_ok=False,parents=True)
 tab(dest/'conditional.csv',stats);tab(dest/'paired.csv',pairs)
 tab(dest/'diagnostic.csv',diagnostics(p));tab(dest/'tiecheck.csv',qc)
 for f in ('lock.json','sealed.json'):shutil.copyfile(folder/f,dest/f)
 info=dict(sha256=digest(folder/'sealed.json'),grade=digest(Path(__file__)),intervals=p['intervals'],tail=tail,max_binomial_residual=max(errs),
   action_bytes=sum(t.stat().st_size for t in folder.glob('*.npz')),action_files=5,tie_cases=sum(t['active_tie_diffs']for t in qc))
 dum(dest/'checks.json',info);print(info)
 for a in stats:
  if a['scope']in ('overall','healthy','fixed'):print(a['scope'],a['method'],a['success'],a['n'],*[round(a[t],6)for t in ['rate','lo','hi']])
 for u in 'IUR':
  a=[r for r in pairs if r['method']==u and r['scope']=='member']
  print(u,'gain/loss/undecided',*[sum(r['comparison']==t for r in a)for t in ('gain','loss','undecided')])
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--sealed',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 args=ap.parse_args();grade(args.sealed,args.out)

