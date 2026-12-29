"""Recheck B34/B35 placements against their entire force and measurement envelopes."""
from core import *
import ranges
from ranges_check import check
def run():
 groups={};brief=[];ch=[];cases=[];proof=[];out=[];checks=[]
 for tag,w in [('B34',1),('B35',4)]:
  for d in J(L/(tag+'.json'))['designs']:groups.setdefault((d['g'],w),[]).append(d)
 ranges.R=R/'contact';ranges.R.mkdir(exist_ok=True,parents=True)
 for (g,w),p in sorted(groups.items()):
  z=ranges.compute(model(g),w,p)
  for d in p:
   u,v,a,c=ranges.describe(z,d);brief.append(u);ch+=v;cases+=a;proof+=c
   m=d['contact']
   assert u['min_Rz_kN']>=m['min_Rz_kN']-1.e-8>=-1.e-7
   for k,f in [('max_abs_u_mm','peak_mm'),('max_abs_stress_MPa','stress_MPa'),('max_Rz_kN','max_Rz_kN'),('station_span_mm','span_mm')]:
    assert u[k]<=m[f]+1.e-8
   assert m['span_mm']<=8 and m['active']==w
 tab(T/'受压布置.csv',brief);tab(T/'受压布置_channels.csv',ch);tab(T/'受压布置_loads.csv',cases);tab(T/'受压布置_endpoints.csv',proof)
 for (g,w),p in sorted(groups.items()):
  a,b=check(g,w,p,'受压布置',ranges.R)
  print(g,w,a['signed_error'],a['endpoint_error'],flush=True);out.append(a);checks+=b
 assert len(brief)==20 and len(checks)==len(proof)==180
 tab(K/'受压布置_全刚度装配复算.csv',out);tab(K/'受压布置_极值实例核对.csv',checks)
if __name__=='__main__':run()
