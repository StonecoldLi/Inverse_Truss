"""Generate independent supplemental readings for an already requested station in four demos."""
from samples import *
from augment import augment
from inverse import save
def generate():
 for i,case in enumerate(['grid','reversal','defer','truss']):
  p=OUT/'toolkit'/case
  # Request is sealed before held truths are read to simulate measurement.
  m=readj(p/'model.json');s=Structure(m);rows=readt(p/'readings.csv');cal=readj(p/'calibration.json')
  first=infer(s,m,rows,cal);request=first['next_tests'][0]
  assert request['type']=='new_XYZ_station'
  dump(p/'request.json',dict(request=request,original=sha(p/'prediction.json'),channels=sha(p/'readings.csv')))
  truth=readj(p/'evaluation_only.json')
  f=np.array([m['forces_N'][k] for k in request['loads']]).T
  u=s.response(f)[0];v=s.response(f,truth['member1'],truth['d'])[0]
  rr=[];rg=rng(613,7,i)
  for l,name in enumerate(request['loads']):
   for a,axis in enumerate('XYZ'):
    k=np.searchsorted(s.free,3*(request['node1']-1)+a)
    e=rg.normal(0,request['sd_um'],2)
    rr.append(dict(load=name,kind='node',id1=request['node1'],axis=axis,unit='um',sd_frame=request['sd_um'],healthy=1.e6*u[k,l]+e[0],current=1.e6*v[k,l]+e[1]))
  tab(p/'additional.csv',rr)
def analyze():
 for case in ['grid','reversal','defer','truss']:
  p=OUT/'toolkit'/case
  a=augment(readj(p/'model.json'),readt(p/'readings.csv'),readj(p/'calibration.json'),readt(p/'additional.csv'))
  save(p/'augmented.json',a)
def evaluate():
 out=[]
 for j in ['grid','reversal','defer','truss']:
  p=OUT/'toolkit'/j
  a=readj(p/'augmented.json');m=readj(p/'model.json');s=Structure(m);v=readj(p/'evaluation_only.json')
  f=np.array(v['new_loads_N']);u0,N0=s.response(f);U,N=s.response(f,v['member1'],v['d']);U1,N1=s.response(f,a['write_member1'],a['d_write'])
  res=[];z=s.free%3==2
  for k in range(3):
   ix=N0[:,k].argsort()[:math.ceil((N0[:,k]<-1e-7).sum()*.1)]
   res.append(dict(example=j,load=k+1,truth=v['member1'],node=a['requested']['node1'],chosen=a['write_member1'],d_hat=a['d_write'],
       z_um=1e6*np.sqrt(np.mean((U1[z,k]-U[z,k])**2)),N=np.sqrt(np.mean((N1[ix,k]-N[ix,k])**2))))
  dump(p/'evaluation_extra.json',res);out.extend(res)
 tab(OUT/'tables/example_extra.csv',out)
if __name__=='__main__':globals()[sys.argv[1]]()
