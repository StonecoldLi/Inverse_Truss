"""Verify a separately generated matched-station trial against the public counts and distances."""
import argparse,csv,math,json,hashlib
from pathlib import Path
from single_station_grade import BASE
def read(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def delta(path,ref):
 a=read(path);b=read(ref);mask={'nearest','bin1','member1','n','success','no_alarm','not_listed','target_met','gain','loss','both','neither','near_member1','phase','rows','active_tie_diffs','any_tie_diffs'}
 assert len(a)==len(b)>0 and list(a[0])==list(b[0])
 n=0;ma=0;exact=0
 for j,(x,y)in enumerate(zip(a,b)):
  for k,v in x.items():
   if k in mask:
    assert v==y[k],(ref,j,k,v,y[k]);exact+=1
   if v==y[k]:continue
   t,u=float(v),float(y[k])
   assert math.isfinite(t)and math.isfinite(u)and math.isclose(t,u,abs_tol=1.e-8,rel_tol=1.e-8),(j,k,t,u)
   n+=1;ma=max(ma,abs(t-u))
 return dict(rows=len(a),integer_or_key_fields=exact,changed_floats=n,max_abs=ma,byte_equal=path.read_bytes()==ref.read_bytes())
def compare(results,out):
 m={}
 for f in ('conditional.csv','paired.csv','diagnostic.csv','tiecheck.csv'):m[f]=delta(results/f,BASE/'输出'/f)
 a,b=[json.loads((d/'lock.json').read_text(encoding='utf8'))for d in (results,BASE/'输出')]
 for k in ('plan_sha256','test_mode','names','parameters','sources'):assert a[k]==b[k]
 assert not a['test_mode']
 info=dict(results=m,device=a['device'],reference=b['device'],checked='Counts, schemes, binomial intervals, member ids and competing-member diagnostics',status='PASS')
 print(json.dumps(info,ensure_ascii=False))
 if out:
  with out.open('x',encoding='utf8')as fp:json.dump(info,fp,ensure_ascii=False,indent=2)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tables',type=Path,required=True);p.add_argument('--out',type=Path)
 o=p.parse_args();compare(o.tables,o.out)
