"""Preregistered G100 study, matched four-load and eight-load observations, frozen before grading."""
from core import ROOT,J,dum,rows,digest,rng
from design import parse,templ
from single_station_rule import Rules
from score import dev
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,sys,argparse,hashlib
BASE=ROOT/'附录/单站换载核查'
PLAN=BASE/'protocol.json'
LABELS=('I4','U4','R4','I8','U8','R8')
FILES=['src/'+t+'.py'for t in ('core','design','score','tie_rule','single_station_rule','single_station_run')]
def timestamp():return datetime.now(timezone.utc).isoformat()
def check_plan():
 p=J(PLAN)
 for k,h in p['digests'].items():assert digest(ROOT/k)==h,k
 assert [a['key']for a in p['designs']]==['Budget_020','Budget_022']
 assert [a['r']for a in p['designs']]==[16,8]
 assert all(a['stations1']==[12]and a['axes']=='XYZ'and a['sigma']==1.25 and a['scalar_reads']==384 and set(a['down_kN'])=={10.}for a in p['designs'])
 return p
def fixed(p):
 m=parse(p['designs'][0])[0];assert len(m.c)==75
 T=[templ(d)for d in p['designs']]
 common=[p['designs'][1]['load_nodes1'].index(j)for j in p['designs'][0]['load_nodes1']]
 np.testing.assert_allclose(T[0],T[1].reshape(75,8,3)[:,common,:].reshape(75,12)*np.sqrt(2),atol=1e-10,rtol=1e-12)
 return m,T,common
def size(p,i):return [p['ncal'],p['healthy'],p['population'],75*p['permember'],p['fixed']][i]
def latent(p,m,i):
 n=size(p,i);g=rng(p['main'],i,100)
 if i<=1:return np.zeros(n,dtype=np.int16),np.zeros(n)
 if i==2:ids=g.choice(75,n,p=m.w)
 elif i==3:ids=g.permutation(np.repeat(np.arange(75,dtype=np.int16),p['permember']))
 elif i==4:return np.full(n,p['id1']-1,dtype=np.int16),np.full(n,p['damage_rate'])
 else:raise ValueError(i)
 return ids,g.uniform(.10,.25,n)
def samples(p,static,i):
 m,T,shared=static;idx,d=latent(p,m,i)
 eta=p['eta'];g=rng(p['main'],i,201)
 for start in range(0,len(d),p['batch']):
  sl=slice(start,start+p['batch']);j=idx[sl];a=d[sl]
  c=a/(1-m.rho[j]*a);n=len(j)
  first=g.standard_normal((n,8,3));extra=g.standard_normal((n,4,3))
  shock=g.standard_normal((n,8,3))
  z4=((first[:,shared]+extra)/np.sqrt(2)).reshape(n,12)
  inputs=[]
  for h,(z,s) in enumerate(((z4,shock[:,shared].reshape(n,12)),(first.reshape(n,24),shock.reshape(n,24)))):
   mean=c[:,None]*T[h][j]
   r=p['designs'][h]['r']
   inputs.append((mean+z,mean+np.sqrt(1-eta)*z+np.sqrt(eta*r)*s))
  yield sl,inputs
def hash_sources():
 return {s:digest(ROOT/s)for s in FILES}
def run(out,trial=False):
 p=check_plan()
 if trial:
  p.update(main=p['check'],ncal=512,healthy=512,population=1000,permember=40,fixed=128,batch=256)
 m,T,shared=static=fixed(p)
 engines=[Rules(v,m,d['r'],p['eta'])for d,v in zip(p['designs'],T)]
 out.mkdir(exist_ok=False,parents=True)
 config=dict(plan_sha256=digest(PLAN),created_utc=timestamp(),device=dev,test_mode=trial,names=LABELS,parameters=p,sources=hash_sources())
 dum(out/'lock.json',config)
 print('Begin',dev,config['created_utc'],digest(out/'lock.json'),flush=True)
 data={};control=np.empty((p['ncal'],2),dtype='f8')
 for sl,obs in samples(p,static,0):
  for j,engine in enumerate(engines):control[sl,j]=engine.control(obs[j][1])
 cut=np.quantile(control,p['quantile'],axis=0,method='higher')
 theta=np.array([[a['threshold'],a['threshold'],cut[j]]for j,a in enumerate(p['designs'])]).ravel()
 np.savez(out/'calibration.npz',stat=control,threshold=theta)
 data['calibration.npz']=digest(out/'calibration.npz')
 print('calibration',control.shape,theta,flush=True)
 for i in range(1,5):
  n=size(p,i);score=np.empty((n,6));names=np.empty((n,6,3),dtype=np.uint8);tie=np.zeros((n,6),dtype=bool)
  for q,(sl,inputs)in enumerate(samples(p,static,i)):
   # No case identity or latent information is passed to the decision rule.
   for j,engine in enumerate(engines):
    for f,(stat,ids,changed) in enumerate(engine.predict(*inputs[j])):
     v=j*3+f
     score[sl,v]=stat;names[sl,v]=ids;tie[sl,v]=changed
   if q%50==49:print('phase',i,'batches done',q+1,flush=True)
  alarm=score>theta
  names[~alarm]=0
  target=out/f'action{i}.npz'
  np.savez(target,score=score,alarm=alarm,names=names,tie=tie)
  data[target.name]=digest(target)
  print('saved',target.name,n,'rows',timestamp(),flush=True)
  del alarm,names,score,tie
 assert hash_sources()==config['sources'] and digest(PLAN)==config['plan_sha256']
 dum(out/'sealed.json',dict(lock=digest(out/'lock.json'),actions=data,finished_utc=timestamp()))
 print('sealed',digest(out/'sealed.json'),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--new',type=Path,required=True)
 a.add_argument('--smoke',action='store_true')
 q=a.parse_args();run(q.new,q.smoke)

