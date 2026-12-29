"""Compare a complete replay with the immutable study. Exact file and scientific-column hashes.
Run inside the original study, or use the compact published audit/reference_outputs.csv.
"""
from pathlib import Path
import csv,json,hashlib,argparse,sys
from collections import Counter
D=Path(__file__).resolve().parents[1]
ignore={'seconds','ms','own_ms','ms_min','ms_max','median_batch_s','p95_batch_s','solver_s','infer_s','online_batch_s','setup','time','actions_sha','source_diffs','tested'}
def csv_in(p):
 with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def tab(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as fp:
  for b in iter(lambda:fp.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def norm(p):
 if p.suffix=='.csv':
  with p.open(encoding='utf-8-sig',newline='') as f:
   r=csv.reader(f);hdr=next(r,[]);cols=[i for i,v in enumerate(hdr) if v not in ignore]
   if len(cols)==len(hdr):return 'exact',digest(p)
   h=hashlib.sha256()
   for line in [hdr]:h.update(json.dumps([line[i] for i in cols]).encode())
   for line in r:
    h.update(json.dumps([line[i] for i in cols],ensure_ascii=False,separators=(',',':')).encode());h.update(b'\n')
   return 'columns',h.hexdigest()
 if p.suffix=='.json' and p.name.startswith('layout') and p.parent.name=='models':
  t=json.loads(p.read_text(encoding='utf-8-sig'));t.pop('seconds',None)
  return 'design',hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()
 return 'exact',digest(p)
def outputs(phase):
 main=[v['batch'] for v in csv_in(D/'tables/experiments.csv')]
 assert len(set(main))==28
 other=['learning','tangent','active','adaptive','bow']
 extra=['localcal','leaveout','competition','repeat_dependence','individual','cautious','load_veto']
 for k in main+other+([] if phase else extra):
  base=D/'runs'/k
  for p in sorted(base.rglob('*')):
   if not p.is_file():continue
   if p.suffix=='.npz':
    kind='arrays'
    if p.parent.name in ('actions','issued','decisions') or p.name.startswith('act'):kind='action_main' if k in main else 'action_other'
    elif p.parent.name in ('truth','ground','private'):kind='truth'
    elif p.name.startswith('validation'):kind='validation'
    yield kind,p
   elif p.suffix=='.csv':
    kind='numeric_csv'
    if p.name=='summary.csv' and k in main:kind='main_summary'
    if p.name=='submission.csv' and k=='bow':kind='bow_submission'
    yield kind,p
   elif p.suffix=='.json' and p.name in ('cuts.json','thresholds.json'):yield 'cut',p
   elif p.suffix=='.json' and p.parent.name=='channel':yield 'mask',p
 for p in sorted((D/'models').glob('*')):
  if p.suffix in ['.npz','.json']:yield 'network' if p.name.startswith('NN') else 'model',p
 for p in sorted((D/'tables').glob('*.csv')):
  if phase and p.name.startswith(('ceilings','individual')):continue
  yield 'table',p
 for k in ['toolkit','example','handoff']:
  for p in sorted((D/k).rglob('*')):
   if p.suffix not in ['.csv','.json','.npz']:continue
   if phase and (p.name=='calibration_local.json' or 'individual' in p.parts or p.name.startswith('individual')):continue
   yield 'interface',p
 for name in ['check.csv','direct_new_loads.csv','shifts.csv','seal_check.csv','sample_replay.csv','raw_replay.csv','short_pools.csv','nominal.csv']+([] if phase else ['extensions.csv','symmetric_limits.csv','individual_interface.csv']):
  yield 'audit',D/'audit'/name
 if not phase:
  for path in sorted((D/'figures').glob('*.png')):yield 'figures',path
  yield 'html',D/'逐座结果与测站图.html'
def go():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('replay',type=Path)
 ap.add_argument('--initial',action='store_true',help='compare only the first 48 steps')
 ap.add_argument('--make-reference',action='store_true',help='generate a new reference in the original study, requires full numerical arrays')
 ap.add_argument('--out',type=Path,help='output prefix for comparison; defaults to verification in replay directory')
 args=ap.parse_args();b=args.replay.resolve()
 if b==D or not (b/'progress.json').is_file():ap.error('Provide the separate replay directory.')
 status=json.loads((b/'progress.json').read_text(encoding='utf8'))
 assert status['scope']=='full' and len(status['done'])>=(48 if args.initial else 79)
 ref=D/'audit/reference_outputs.csv'
 if args.make_reference or args.initial:
  rr=[]
  for i,(kind,p) in enumerate(outputs(args.initial)):
   if i%3000==0:print('indexing',i,flush=True)
   mode,v=norm(p);rr.append(dict(category=kind,path=p.relative_to(D).as_posix(),mode=mode,reference=v))
  if not args.initial:tab(ref,rr)
 else:rr=csv_in(ref)
 assert len(rr)==len(set(q['path'] for q in rr)) and len(rr)>10000
 result=[];counts=Counter();bad=Counter()
 for i,t in enumerate(rr):
  if i%3000==0:print('comparing',i,flush=True)
  q=b/t['path'];m,v=norm(q) if q.is_file() else ('missing','')
  same=m==t['mode'] and v==t['reference'];counts[t['category']]+=1
  if not same:bad[t['category']]+=1;print('different',t['path'],flush=True)
  result.append(dict(**t,rerun=v,equal=int(same)))
 assert counts['main_summary']==28 and counts['validation']==40 and counts['network']==9
 summary=dict(steps=len(status['done']),checked=len(rr),different=sum(bad.values()),categories=dict(counts),differences=dict(bad),mode=dict(Counter(q['mode'] for q in rr)),ignored_columns=sorted(ignore))
 out=args.out or b/'verification'
 tab(out.with_suffix('.csv'),result);out.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
 print(summary,flush=True)
 if bad:sys.exit(1)
if __name__=='__main__':go()
