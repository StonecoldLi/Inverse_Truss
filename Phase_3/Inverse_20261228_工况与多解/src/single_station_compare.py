"""Compare separately sealed CPU and CUDA action records. Requires only NumPy and SciPy."""
from core import J,digest,dum
from single_station_grade import check
from pathlib import Path
import numpy as np,argparse
def cross(s,t,path):
 p,a=check(s);q,b=check(t);assert p==q and a==b
 U,V=[J(z/'lock.json')for z in (s,t)]
 assert U['sources']==V['sources']
 detail=[]
 for fn in ['calibration.npz']+['action%d.npz'%j for j in range(1,5)]:
  with np.load(s/fn,allow_pickle=False)as x,np.load(t/fn,allow_pickle=False)as y:
   assert x.files==y.files
   for k in x.files:
    l=x[k];r=y[k];assert l.shape==r.shape and l.dtype==r.dtype
    m=0.;changes=0
    for j in range(0,len(l),65536):
     v=l[j:j+65536];w=r[j:j+65536]
     changes+=int(np.count_nonzero(v!=w))
     if v.dtype.kind=='f':
      assert np.isfinite(v).all()and np.isfinite(w).all()
      m=max(m,float(abs(v-w).max()))
    detail.append(dict(phase=fn,key=k,dtype=str(l.dtype),shape=l.shape,changed_scalars=changes,max_abs_float=m if l.dtype.kind=='f'else None))
    del l,r,v,w
 d=dict(devices=[U['device'],V['device']],locks=[digest(z/'lock.json')for z in(s,t)],seals=[digest(z/'sealed.json')for z in(s,t)],
  actions=sum(e['shape'][0]*e['shape'][1]for e in detail if e['key']=='alarm'),detail=detail)
 for name in ['alarm','names','tie']:
  d[name+'_changes']=sum(e['changed_scalars']for e in detail if e['key']==name)
 for name in ['stat','threshold','score']:
  d[name+'_max_abs']=max(e['max_abs_float']for e in detail if e['key']==name)
 assert not path.exists()
 dum(path,d);print({k:v for k,v in d.items() if k not in ('detail','locks','seals')})
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 for k in ['first','second','out']:parser.add_argument('--'+k,required=True,type=Path)
 a=parser.parse_args();cross(a.first,a.second,a.out)
