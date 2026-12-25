"""Evaluation only, after check. Arithmetic decomposition of registered endpoints."""
import csv,hashlib,io,json,sys,time,math
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import psutil
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
R=W.parents[3]
S=W.parents[2]/"stage_1/Stage1_Framework/results.md"
clock=time.perf_counter()
stamp=lambda:datetime.now().astimezone().isoformat()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
key=lambda p:p.relative_to(R).as_posix()
names=['check_receipt.json','score_receipt.json','summary_receipt.json','scored.csv','paired.csv','sources.csv',
       'off_grid.csv','reference.csv','severity.csv','audit_tables.py']
inputs=[W/n for n in names]+[S]
initial={key(p):sha(p) for p in inputs}
outputs={}
started=stamp()
def data(p):
    with (W/p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def store(name,rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    dest=W/name
    with dest.open('xb') as out:out.write(f.getvalue().encode('utf8'))
    outputs[key(dest)]=sha(dest)
for phase in ('check','score','summary'):
    for k,h in json.loads((W/(phase+'_receipt.json')).read_bytes())['outputs'].items():
        if k in initial:assert initial[k]==h
assert next(v['sha256'] for v in data('sources.csv') if v['path']==key(S))==initial[key(S)]
legacy=[]
for line in S.read_text(encoding='utf-8-sig').splitlines():
    if line.startswith(('|混合 p · A0|','|混合 p · Class2|','|混合 p · Class4|','|几何 p · A0|')):
        title,h,a,pre,hit,first,strong=line.strip('|').split('|')
        legacy.append(dict(stage='Stage1',protocol='three_folds',layout='mixGain' if '混合' in title else 'geo10',
                      method=title.split()[-1],n_per_scope=360,healthy_alarm=h,primary_alarm=a,primary_pre=pre,
                      primary_top=hit,primary_unique=first,strong_top=strong,paired_with_new='no',source=key(S)))
assert len(legacy)==4
store('history.csv',legacy)
def arm(r):return tuple(r[k] for k in ('branch','method','scenario','scope','d'))
sev={arm(r):r for r in data('severity.csv') if r['rep']==r['level']=='all'}
for file in ['off_grid.csv','reference.csv']:
    for r in data(file):
        if r['level']==r['rep']=='all':
            assert all(v==r[k] for k,v in sev[arm(r)].items())
groups=defaultdict(list)
for r in data('scored.csv'):
    if r['scope']!='single':continue
    d=r['d']
    scope='primary' if d in ('0.1','0.25') else 'strong' if d in ('0.5','0.8') else 'off_grid'
    for s,t in [('grade',d),(scope,''),('single','')]:
        groups[arm(r)[:3]+(s,t)].append(r)
stats=[]
for k,recs in sorted(groups.items()):
    r=sev[k]
    hit=[a for a in recs if a['unique_hit']=='1']
    wrong=[a for a in recs if a['unique_hit']=='0' and a['published']=='1']
    silent=[a for a in recs if a['published']=='0']
    n=len(recs)
    assert len(hit)+len(wrong)+len(silent)==n==int(r['n'])
    assert len(hit)==int(r['unique_hit']) and len(silent)==int(r['missing'])
    assert all(a['zero_l1']==a['l1'] for a in silent)
    saved=math.fsum(float(a['d'])-float(a['l1']) for a in hit)
    excess=math.fsum(float(a['l1'])-float(a['d']) for a in wrong)
    delta=(excess-saved)/n
    assert abs(delta-float(r['l1_minus_zero']))<1e-12
    stats.append(dict(zip(('branch','method','scenario','scope','d'),k),n=n,correct=len(hit),wrong_first=len(wrong),
                      unpublished=len(silent),net_saved_correct=saved,added_wrong=excess,
                      mean_wrong_estimate=excess/len(wrong) if wrong else '',delta_vs_zero=delta))
store('loss_breakdown.csv',stats)
selected=[]
count=0
for r in data('paired.csv'):
    count+=1
    if r['metric']=='l1':
        flip=int(r['lower_n'])+int(r['higher_n'])
    else:
        n=int(r['n'])
        a,b=int(r['added']),int(r['lost'])
        flip=a+b
        assert abs((a-b)/n-float(r['A_minus_B']))<1e-12
        if r['metric']=='top_hit':
            assert int(r['shared_pre_added'])+int(r['exclusive_pre_added'])==a
            assert int(r['shared_pre_lost'])+int(r['exclusive_pre_lost'])==b
    assert flip+int(r['unchanged'])==int(r['n'])
    if r['level']=='all' and r['rep']=='all':selected.append(r)
store('paired_headline.csv',selected)
assert all(sha(p)==initial[key(p)] for p in inputs)
log=dict(start=started,end=stamp(),inputs=initial,outputs=outputs,pairs_checked=count,
         elapsed_s=time.perf_counter()-clock,peak_mib=psutil.Process().memory_info().peak_wset/2**20,
         runtime=sys.version,computation='serial scalar arithmetic; no BLAS, no GPU, no model calls')
with (W/'audit_receipt.json').open('x',encoding='utf8') as f:json.dump(log,f,ensure_ascii=False,indent=2)
print(count,len(stats),len(selected),log['elapsed_s'],log['peak_mib'])
