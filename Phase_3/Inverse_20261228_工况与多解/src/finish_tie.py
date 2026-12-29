"""Complete the same-observation tie audit with later truss designs."""
from tie_check import *
if __name__=='__main__':
 path=K/'并列识别复算.csv'
 v=rows(path);keys={u['key'] for u in v}
 for tag in A_tags:
  p=J(L/(tag+'.json'))
  for d in p['designs']:
   if d['key'] not in keys:
    v.append(run_one(d,p));tab(path,v)
 print(len(v),{z:sum(int(u[z]) for u in v) for z in ('n','alarm_change','orig_rerank','new_rerank','unique_old','unique_new','lost','gained','hits','hits8')})
 print('changed pass',sum(int(u['original'])!=int(u['pass8'])for u in v))
