"""Tabulate completed isolated reproductions without changing them. Arguments are the new output folders."""
from reproduce import compare,root,js,sha
from pathlib import Path
import argparse,csv
def report(paths,output):
 results=[];steps=[]
 for folder in paths:
  rec=js(folder/'trace.json')
  assert rec['complete']and all(q.get('code')==0 for q in rec['steps'])
  v=compare(folder)
  assert v
  for k,b in v.items():
   assert b['rows']==b['reference']and not b['columns_differ']and b['outside_tolerance']==0
   b={field:value for field,value in b.items() if field!='changed_certificates'}
   results.append(dict(group=rec['group'],table=k,engine=rec['device'],threads=rec['threads'],python=rec['python'],**b))
 with output.open('w',encoding='utf-8-sig',newline='')as h:
  w=csv.DictWriter(h,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 print('groups',len(paths),'tables',len(results),'rows',sum(t['rows']for t in results),'identical',sum(t['sha_equal']for t in results),
   'within',sum(t['within_tolerance']for t in results),'max',max(t['max_abs_difference']for t in results))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folders',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();report(a.folders,a.out)
