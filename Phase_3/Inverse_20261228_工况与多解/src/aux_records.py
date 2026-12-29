"""Average independent auxiliary differences for B27/B28/B32 after validating channel identity, units and count.
Example: python src/aux_records.py --scheme B27_G100_repeat --csv records.csv --out config.json
Use --template records.csv to get a blank table. The output config still needs displacement records.
"""
from weak import *
from invert import schema, pick_trial
import argparse
def layout(key):
 tag,d,mode=pick_trial(key)
 if tag not in ('B27','B28','B32'):raise ValueError('Independent differences table is defined for B27, B28, and B32.')
 z=setting(d)
 return [(name,n,name.rsplit('_',1)[1])for name,n in zip(z.names,counts(z))]
def expected(key):
 return [dict(record=name,unit=u,repeat1=j+1,difference='')for name,n,u in layout(key)for j in range(n)]
def aggregate(key,records):
 plan=layout(key);lookup={(r,j+1):u for r,n,u in plan for j in range(n)}
 came={}
 for row in records:
  if set(row)!={'record','unit','repeat1','difference'}:raise ValueError('Expected record,unit,repeat1,difference')
  pos=row['record'],int(row['repeat1'])
  if not pos in lookup or row['unit']!=lookup[pos] or pos in came:raise ValueError('Check channel, repeat number and unit.')
  x=float(row['difference'])
  if not math.isfinite(x):raise ValueError('A finite difference is required.')
  came[pos]=x
 if set(came)!=set(lookup):raise ValueError('Provide all planned repeats. No imputation.')
 return {r:math.fsum(came[r,j+1]for j in range(n))/int(n)for r,n,u in plan}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scheme',required=True)
 m=p.add_mutually_exclusive_group(required=True);m.add_argument('--template',type=Path);m.add_argument('--csv',type=Path)
 p.add_argument('--out',type=Path);a=p.parse_args()
 if a.template:
  if a.template.exists():raise FileExistsError(a.template)
  tab(a.template,expected(a.scheme));print(a.template);return
 if not a.out:p.error('Use --out NEW.json to create a new displacement configuration.')
 if a.out.exists():raise FileExistsError(a.out)
 config=schema(a.scheme);config['records']=aggregate(a.scheme,rows(a.csv))
 dum(a.out,config);print(a.out,len(config['records']))
if __name__=='__main__':main()
