"""Additional simultaneous check for the A9, A11 and A12 layouts together with the A10 exclusion bound."""
from core import *
def all_rates():
 d=[]
 for tag in ['A9','A11','A12']:
  for r in rows(T/(tag+'.csv')):
   lo=cp(int(r['hits']),int(r['nd']),.045/26)[0];hi=cp(int(r['fa']),int(r['nh']),.045/26)[1]
   d.append(dict(key=r['key'],p=r['p'],channels=r['channels'],sensors=r['sensors'],loads=r['loads'],overlap=r['overlap'],
     raw=r['raw'],alpha=r['alpha'],R3=r['R3'],ahi_all=hi,lo_all=lo,joint_all=int(hi<=.05 and lo>=.8)))
 assert len(d)==13
 tab(T/'分向方案联合复核.csv',d)
if __name__=='__main__':all_rates()
