"""Independent check of the event decisions for B21, the s-grid, mechanical scale and interpolated bounds."""
from supports import *
from invert import invert
from interface_audit import data_for
from scipy.stats import binom
def main():
 p=J(L/'B21.json');folder=R/'observed/B21';seal=J(K/'B21_动作摘要.json')
 assert digest(L/'B21.json')==seal['plan'];checkdir(folder,seal['actions'])
 d=p['designs'][0];z=setting(d);s1=z.delta*1e6
 assert p['M']==len(p['batches'])*len(p['conditions'])*2 and z.n==48
 rates=rows(T/'B21_details.csv');segments=rows(T/'B21_segments.csv');a=rows(T/'B21.csv')[0]
 check=[];dec=[];direct_checks=[];limits=[]
 # The 'higher' empirical quantile is the ceil((N-1)q)-th sorted value at zero-based indexing.
 threshold=max(np.sort(npz(folder/f'cal_{sc}.npz').a)[math.ceil((p['cal']['n0']-1)*p['qt'])] for sc in p['conditions'])
 assert threshold==float(a['threshold'])
 tail=.05/(2*p['M'])
 for x in p['batches']:
  i=x['i'];s=x['s_um']
  assert abs(math.log(s/.625)/math.log(1.375*math.sqrt(1.7)/1.25)-x['t'])<1e-12
  # Independent physical basis using the actual scale for observation synthesis, upper-end scaling only in the reader.
  z0=setting(dict(d,sigma=s*2));z0.noise_width=9
  direct_checks.append(dict(i=i,s_um=s,**verify(z0,8)))
  for sc in p['conditions']:
   u=pick(rates,i=i,scenario=sc);data=npz(folder/f'test_{i}_{sc}.npz')
   assert float(u['threshold'])==threshold==data.threshold and len(data.H)==x['n1'] and len(data.A)==x['n2']
   assert int(u['fa'])==int(data.H.sum())
   e=max(abs(binom.cdf(int(u['fa']),x['n1'],float(u['ahi']))/tail-1),abs(binom.sf(int(u['hits'])-1,x['n2'],float(u['lo']))/tail-1))
   assert e<1.e-6
   check.append(dict(i=i,scenario=sc,s_um=s,tail_relative_error=e))
   for phase in [1,2]:
    b=p['block'];shard=x['n'+str(phase)]//b-1
    info=dict(pop=x['pop']*100+shard,n1=b,n2=b)
    sample=simulate(z0,info,sc,phase)
    Y,X=next(obs(z0,sample,info['pop'],phase,2))
    for j,(y,w)in enumerate(zip(Y,X)):
     o=invert(data_for(d,y*(s/s1),w));ix=shard*b+j
     assert not o['support_count_warning'] and o['threshold']==threshold
     assert o['alarm']==(data.H if phase==1 else data.A)[ix]
     if phase==2:
      expect=sorted(int(v)for v in data.ids[ix]if v)if o['alarm']else[]
      assert expect==sorted(g['member1']for g in o['shortlist'])
     dec.append(dict(i=i,scenario=sc,phase=phase,row0=ix,alarm=int(o['alarm']),matched=1))
  print(i,len(dec),flush=True)
 for q in segments:
  lo,hi=int(q['i0']),int(q['i1']);assert hi-lo==1
  s=[pick(rates,i=k,scenario=q['scenario'])for k in [lo,hi]]
  delta=math.log(float(s[1]['s_um']))-math.log(float(s[0]['s_um']))
  div=1-(2*z.n+1)*delta**2/8
  y=max(float(x['ahi'])for x in s)/div;v=1.-max(1-float(x['lo'])for x in s)/div
  assert max(abs(y-float(q['high'])),abs(v-float(q['low'])))<1e-12
  limits.append((y,v))
 assert abs(max(x[0]for x in limits)-float(a['high']))<1e-12 and abs(min(x[1]for x in limits)-float(a['low']))<1e-12
 tab(K/'B21_接口复算.csv',dec);tab(K/'B21_区间复算.csv',check);tab(K/'B21_平衡复算.csv',direct_checks)
 print(len(dec),max(x['tail_relative_error'] for x in check),len(limits))
if __name__=='__main__':main()
