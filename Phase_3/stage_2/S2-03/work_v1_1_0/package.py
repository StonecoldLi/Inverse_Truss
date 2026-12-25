"""Summarize executed phases, verify input chains and prepare a local inventory."""
import csv,io,json,sys,hashlib,datetime,re
from collections import Counter
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
root=W.parents[3]
def h(p):
    z=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):z.update(b)
    return z.hexdigest()
def rel(p):return p.relative_to(W).as_posix()
def key(p):return p.relative_to(root).as_posix()
inputs={};files={}
def obj(p):
    inputs[key(p)]=h(p)
    return json.loads(p.read_bytes())
def save(n,b):
    p=W/n
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    files[n]=h(p)
def tab(n,rr):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rr)
    save(n+'.csv',f.getvalue().encode())
def verify(p,expected):
    assert p.resolve()==p and p.is_relative_to(root)
    k=key(p)
    if k not in inputs:inputs[k]=h(p)
    assert inputs[k]==expected,k
def one(r):
    assert all(p['num_threads']==1 for k in ['before','after'] for p in r[k])
def summary():
    inputs[key(W/'package.py')]=h(W/'package.py')
    logs=[];batch=[];workers=[];ok=Counter()
    for p in sorted((W/'logs').glob('*/session.json')):
        r=obj(p)
        one(r)
        assert not r['denied']
        verify(p.with_name('access.csv'),r['access_sha256'])
        logs.append(dict(phase=r['phase'],g=r['g'],start=r['start'],end=r['end'],seconds=r['seconds'],
                     peak_mib=r['peak_mib'],threads=1,success=int(r['success']),reused=int(r.get('reused',0)),
                     denied=r['denied'],session=rel(p)))
        if r['success']:
            if r.get('reused'):continue
            assert r['history_unchanged']
            ok[r['phase']]+=1
            for k,v in {**r['inputs'],**r['outputs']}.items():verify(root/k,v)
            if r['phase'] in ('pilot','cal10','calx','submit','freeze'):
                assert not any(k.endswith(('/labels.csv','/scored.csv','/submitted.csv','/truth.csv')) for k in r['inputs'])
        else:
            assert r['phase']=='pilot' and r['g']==35 and "name 'np' is not defined" in r['error']
            for k,v in r['inputs'].items():
                q=root/k
                if q.parent==W and q.name in ('models.py','calibrate.py'):q=W/'attempts'/q.name
                verify(q,v)
    for p in sorted((W/'logs').glob('batch*.json')):
        r=obj(p)
        assert r['ok']
        for n,v in r['pins'].items():verify(W/n,v)
        batch.append(dict(stage=r['stage'],start=r['start'],end=r['end'],seconds=r['seconds'],
                          max_sample_mib=r['peak_combined_mib'],scheduled=len(r['exit']),record=rel(p)))
    for i in range(25,55):
        p=W/f'artifacts/submit/g{i}/worker.json'
        r=obj(p)
        one(r)
        for k,v in r['allowed_imports'].items():verify(root/k,v)
        assert r['real_open']
        workers.append(dict(g=i,peak_mib=r['peak_mib'],threads=1,open_probe_blocked=1,record=rel(p)))
    for n,path in [('old_audit.json',W.parent),('boundary_checks.json',root)]:
        a=obj(W/n);one(a)
        for k,v in a['inputs'].items():verify(path/k,v)
        for k,v in a['outputs'].items():verify((W.parent if n=='old_audit.json' else W)/k,v)
    assert ok==dict(pilot=3,cal10=30,calx=30,submit=30,freeze=1,resolve=1,score=1,report=1,check=1)
    order=['pilot','cal10','calx','submit','freeze','resolve','score','report','check']
    starts={k:min(r['start'] for r in logs if r['phase']==k) for k in order}
    ends={k:max(r['end'] for r in logs if r['phase']==k) for k in order}
    assert all(ends[a]<=starts[b] for a,b in zip(order,order[1:]))
    dt=datetime.datetime.fromisoformat
    seconds=(dt(ends['check'])-dt(starts['pilot'])).total_seconds()
    peak=max(t['peak_mib'] for t in logs+workers)
    rss=max(t['max_sample_mib'] for t in batch)
    assert seconds<5400 and peak<3584 and rss<10240
    for name,rr in [('sessions',logs),('batches',batch),('workers',workers)]:tab(name,rr)
    sources=[dict(path=k,sha256=v) for k,v in sorted(inputs.items()) if not (root/k).is_relative_to(W)]
    tab('sources',sources)
    r=obj(W/logs[-1]['session'])
    report=dict(versions={k:r[k] for k in ('python','numpy','scipy','threadpoolctl','psutil')},shards=dict(ok),
          start=starts['pilot'],finish=ends['check'],elapsed_including_gaps_s=seconds,attempts=len(logs),
          failures=sum(1-v['success'] for v in logs),threads=1,peak_mib=peak,batch_peak_sample_mib=rss,
          sources=len(sources),inputs=inputs,outputs=dict(files))
    save('resources.json',(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    print({k:v for k,v in report.items() if k not in ['inputs','outputs']})
if sys.argv[1]=='summary':summary()
else:
    assert sys.argv[1] in ('create','verify')
    for name in ['README.md','reproduction.md','old_notes.md']:
        for s in re.findall(r'\]\(([^)]+)\)',(W/name).read_text(encoding='utf-8')):
            assert s=='manifest.csv' or (W/s).is_file(),s
    for f in ('resources.json','validation.json','score_status.json','primary_pairs.csv','old_audit.json','review_design_check.csv'):
        assert (W/f).is_file()
    items=[]
    for p in sorted(W.rglob('*')):
        if not p.is_file() or p==W/'manifest.csv':continue
        assert p.resolve()==p and p.suffix.lower() in ('.csv','.py','.md','.json','.npz','.txt')
        items.append(dict(file=rel(p),bytes=p.stat().st_size,sha256=h(p)))
    assert sum(v['bytes'] for v in items)<6144*2**20
    if sys.argv[1]=='create':tab('manifest',items)
    with (W/'manifest.csv').open(encoding='utf-8',newline='') as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in items]
    print('files',len(items),'bytes',sum(r['bytes'] for r in items),'sha256',h(W/'manifest.csv'))
