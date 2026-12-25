"""Summarize one sequential execution. Keep variable timings in a separate run directory."""
import csv,json,sys,datetime,hashlib
from pathlib import Path
from collections import defaultdict
from statistics import median
from math import ceil
R=Path(__file__).resolve().parent
logs=R/'logs'
exec((R/'auxiliary.py').read_bytes())
dest=start_audit('timing',R,['thresholds.csv','results.csv','truth.csv']+[p.name for p in R.glob('*.py')]+['plan.md','config.json'],allow_timings=True)
def read(p):
    with p.open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def write(name,v):
    with (dest/name).open('x',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
stages=[];dirs={};previous=''
for mode in 'prepare node bounds issue infer third grade audit'.split():
    p=max(logs.glob(mode+'_20*'))
    j=json.loads((p/'session.json').read_bytes())
    assert j['mode']==mode and j['ok'] and not j['blocked']
    assert previous<j['at']
    previous=j['at']
    assert sha(p/'access.csv')==j['access_sha']
    assert all(sha(R/name)==h for name,h in j['code'].items())
    assert all(t['num_threads']==1 for t in j['threads']+j['threads_end'])
    assert all(v['allowed']=='1'for v in read(p/'access.csv'))
    keyed={x['path'].split('/')[-1]for x in read(p/'access.csv')if x['mode']=='r'}
    if mode in ('node','bounds','infer'):
        assert not keyed.intersection('truth.csv split.csv node_noise.npz heldback.csv third_profiles.npz main_x.npz frames.npz'.split())
    if mode=='node':assert not keyed.intersection(['intervals.npz','issued.csv'])
    dirs[mode]=p
    stages.append(dict(mode=mode,receipt=p.name,seconds=j['seconds'],peak_MiB=j['peak_MiB'],threads=1,blocked=j['blocked'],
        session_sha=sha(p/'session.json'),access_sha=sha(p/'access.csv')))
write('stages.csv',stages)
cal={(v['layout'],v['known']):v for v in read(R/'thresholds.csv')}
timing={(v['layout'],v['known'],v['id']):int(v['ns'])/1e6 for v in read(dirs['node']/'performance.csv')}
lookup={(r['layout'],r['method']):r for r in read(R/'results.csv')}
sets=defaultdict(list)
known_ids={r['id'] for r in read(R/'truth.csv') if r['known']=='1'}
for v in read(dirs['infer']/'performance.csv'):
    l,m,i=v['layout'],v['method'],v['id']
    if m=='known_node' and i not in known_ids:continue
    begin=timing[l,str(int(m=='known_node')),i];end=int(v['ns'])/1e6
    sets[l,m].append((begin,end,begin+end))
perf=[]
for (l,m),v in sets.items():
    y=lookup[l,m];reads=int(y['all_reads']);n=len(v)
    assert n==int(y['healthy'])+int(y['targets'])
    stats={}
    for name,t in zip(['node','decision','combined'],zip(*v)):
        stats[name+'_median_ms']=median(t)
        stats[name+'_p95_ms']=sorted(t)[ceil(.95*n)-1]
    perf.append(dict(layout=l,method=m,cases=n,templates=int(cal[l,str(int(m=='known_node'))]['templates']),
        online_beam_solves=0,node_each=4*int(l),local_each=float(y['local_avg']),total_reads=reads,**stats))
write('cost.csv',perf)
print(dest.name)
