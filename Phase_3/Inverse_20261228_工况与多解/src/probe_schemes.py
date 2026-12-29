"""Two deterministic interface observations per registered deployment. No threshold fitting or statistical scoring."""
from pathlib import Path
from functools import lru_cache
import csv,hashlib,json,math,argparse,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from invert import schema,invert
ROOT=Path(__file__).resolve().parents[1]
def readtab(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def serialize(x):
 return json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda z:z.item() if isinstance(z,np.generic) else z.tolist())
@lru_cache(maxsize=1)
def pair(g):
 with np.load(ROOT/'input'/f'G{g}.npz',allow_pickle=False)as m:
  x=m['x'];nodes=m['c'];ea=m['E']*m['A'];free=m['free']
 length=np.linalg.norm(x[nodes[:,1]]-x[nodes[:,0]],axis=1)
 v=(x[nodes[:,0]]-x[nodes[:,1]])/length[:,None]
 u=np.concatenate((v,-v),axis=1)
 shape=(x.size,x.size);j=len(nodes)//2
 loc=(nodes[:,:,None]*3+np.arange(3)).reshape(-1,6)
 rows=np.repeat(loc,6,axis=1).ravel();cols=np.tile(loc,(1,6)).ravel()
 states=[]
 for loss in [0.,.175]:
  k=ea/length;k[j]*=1-loss
  elem=np.einsum('ni,nj,n->nij',u,u,k)
  A=coo_matrix((elem.reshape(-1),(rows,cols)),shape=shape).tocsr()[free][:,free].tocsc()
  states.append((A,splu(A)))
 return free,j+1,len(nodes),states
def effect(geo):
 free,member,m,states=pair(geo['g'])
 index={int(d):j for j,d in enumerate(free)}
 li=[index[3*(n-1)+2] for n in geo['load_nodes1']]
 ch=list(zip(geo['channel_nodes1'],geo['channel_axes'],strict=True)) if 'channel_nodes1'in geo else [(n,a)for n in geo['stations1']for a in geo['axes']]
 si=[index[(n-1)*3+'XYZ'.index(a)] for n,a in ch]
 F=np.zeros((len(free),len(li)));F[li,np.arange(len(li))]=-np.array(geo['down_kN'])*1000.
 obs=[];res=[]
 for A,solve in states:
  U=solve.solve(F)
  res.append(float(np.max(np.abs(A@U-F))))
  obs.append(U[si].T*1e6)
 return member,m,obs[1]-obs[0],max(res)
def test(row,cross):
 key=row['key'];c=schema(key);g=c['geometry']
 assert c['scheme']==key and str(g['g'])==row['g']
 c['records']={name:0. for name in c['records']}
 n,nbars,exact,imbalance=effect(g);shape=np.shape(c['delta_um'])
 assert np.isfinite(exact).all()and exact.size==np.prod(shape)and imbalance<1e-4
 out=dict(key=key,g=g['g'],member1=n,damage=.175,peak_signal_um=float(np.max(np.abs(exact))),imbalance_N=imbalance)
 for name,delta in [('zero',np.zeros_like(exact)),('one',exact)]:
  c['delta_um']=delta.reshape(shape).tolist()
  values=invert(c)
  serialize(values)
  assert values['scheme']==key and values['model']==c['sha256']
  assert values['raw_displacement_count']==int(row['raw'])and len(c['records'])==int(row['aux'])
  ids=[int(x['member1'])for x in values['shortlist']]
  assert len(set(ids))==len(ids)<=3 and all(1<=i<=nbars for i in ids)
  assert values['alarm'] or not ids
  if 'pass_in_simulation'in values:assert values['pass_in_simulation']==bool(int(row['meets'])),key
  if key in cross:
   assert values['pass_joint_across_batches']==bool(int(cross[key]['joint']))
   assert values['pass_position_across_batches']==bool(int(cross[key]['pass6']))
  out[name+'_alarm']=int(values['alarm'])
  out[name+'_score']=values.get('score',values.get('log_stat',''))
  out[name+'_threshold']=values.get('threshold',0. if 'log_stat'in values else '')
  out[name+'_members1']=' '.join(map(str,ids))
  if name=='one':
   out['listed']=int(n in ids);out['dhat_if_listed']=next((v['d_hat'] for v in values['shortlist']if v['member1']==n),'')
 return out
def run(target):
 target.mkdir(exist_ok=False,parents=True)
 idx=readtab(ROOT/'结果/可调用方案索引.csv')
 cross={r['key']:r for r in readtab(ROOT/'结果/网架_联合指标复核.csv')}
 assert len(idx)==len(set(a['key'] for a in idx))
 idx.sort(key=lambda x:(0 if int(x['g'])==100 else int(x['g']),x['key']))
 start=time.monotonic();result=[];errors=[];last=None
 with (target/'接口边界两例.csv').open('x',encoding='utf-8-sig',newline='')as fp:
  for r in idx:
   try:
    info=test(r,cross)
    if not result:
     w=csv.DictWriter(fp,fieldnames=list(info));w.writeheader()
    w.writerow(info);result.append(info)
    if info['g']!=last or len(result)%40==0 or info['zero_alarm']:
     print(len(result),r['key'],'zero alarm',info['zero_alarm'],'elapsed',round(time.monotonic()-start,2),flush=True)
     fp.flush();last=info['g']
   except Exception as e:
    errors.append([r['key'],type(e).__name__,str(e)])
    print('ERROR',errors[-1],flush=True)
 report=dict(registered=len(idx),complete=len(result),records=2*len(result),structures=len(set(v['g']for v in result)),errors=errors,
  zero_alarm=[v['key'] for v in result if v['zero_alarm']],max_equilibrium_error_N=max((v['imbalance_N']for v in result),default=None),
  scope='Two constructed interface tests per scheme, not probability or accuracy estimates.',
  scripts={k:hashlib.sha256((ROOT/'src'/k).read_bytes()).hexdigest()for k in ['invert.py','probe_schemes.py']})
 (target/'接口边界核查.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 print(report['complete'],'schemes',len(errors),'errors',len(report['zero_alarm']),'exact-zero alarms',flush=True)
 assert not errors and len(result)==len(idx)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--new',type=Path,required=True)
 run(p.parse_args().new)

