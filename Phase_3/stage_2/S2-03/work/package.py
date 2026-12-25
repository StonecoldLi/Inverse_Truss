"""Summarize executed sessions once, inventory local delivery, or verify it read-only."""
import os,sys,json,csv,io,hashlib,datetime
from pathlib import Path
from collections import Counter
W=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(2**20),b''):h.update(v)
    return h.hexdigest()
def home(p):
    assert p.resolve()==p and p.is_relative_to(W)
    return p.relative_to(W).as_posix()
def stamp():return datetime.datetime.now().astimezone().isoformat()
def read(p):
    k=home(p)
    seen[k]=sha(p)
    return p.read_bytes()
def write(p,b):
    k=home(p)
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    made[k]=sha(p)
def table(p,records):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    write(W/p,f.getvalue().encode())
def obj(p):return json.loads(read(p))
def threads(data):
    s=set(t['num_threads'] for key in ['before','after'] for t in data[key])
    assert s=={1}
    return 1
def summary():
    assert obj(W/'validation.json')['passed']
    logs=[]; batches=[]; workers=[]; versions=set()
    total=Counter()
    for p in sorted((W/'logs').glob('*/session.json')):
        r=obj(p)
        assert sha(p.with_name('access.csv'))==r['access_sha256']
        seen[home(p.with_name('access.csv'))]=r['access_sha256']
        assert not r['denied']
        if r['success'] and not r.get('reused'):
            assert r['history_unchanged']
            total[r['phase']]+=1
        versions.add(tuple(r[k] for k in ('python','numpy','scipy','psutil','threadpoolctl')))
        logs.append(dict(phase=r['phase'],g=r['g'],start=r['start'],end=r['end'],seconds=r['seconds'],peak_mib=r['peak_mib'],
                         threads=threads(r),success=int(r['success']),reused=int(r.get('reused',0)),denied=r['denied'],session=home(p)))
    for p in sorted((W/'logs').glob('batch_*.json')):
        r=obj(p)
        for k,v in r['pins'].items():assert sha(W/k)==v
        batches.append(dict(stage=r['stage'],start=r['start'],end=r['end'],seconds=r['seconds'],
                       combined_peak_mib=r['peak_combined_mib'],new_jobs=len(r['exit']),reused=len(r['reuse']),
                       success=int(r.get('ok',False)),record=home(p)))
    for i in range(25,55):
        p=W/'artifacts'/'submit'/f'g{i}'/'worker.json'
        r=obj(p)
        assert r['real_open'] and r['base']=='S2-01/A0/1.0.0'
        workers.append(dict(g=i,threads=threads(r),denied_expected=int(r['real_open']),peak_mib=r['peak_mib'],record=home(p)))
    assert total==dict(pilot=3,design=27,main=30,extend=30,generate=30,submit=30,collect=1,score=1,report=1,check=1)
    assert len(versions)==1
    starts={s:min(v['start'] for v in logs if v['phase']==s) for s in total}
    ends={s:max(v['end'] for v in logs if v['phase']==s) for s in total}
    order=['pilot','design','main','extend','generate','submit','collect','score','report','check']
    for a,b in zip(order,order[1:]):assert ends[a]<=starts[b]
    dt=datetime.datetime.fromisoformat
    clock=(dt(ends['check'])-dt(starts['pilot'])).total_seconds()
    m=max(v['peak_mib'] for v in logs+workers)
    rss=max(v['combined_peak_mib'] for v in batches)
    assert clock<9000 and m<3584 and rss<10240
    table('sessions.csv',logs)
    table('batches.csv',batches)
    table('workers.csv',workers)
    data=dict(at=stamp(),versions=dict(zip(('python','numpy','scipy','psutil','threadpoolctl'),next(iter(versions)))),
              start=starts['pilot'],finish=ends['check'],wall_s_including_gaps=clock,peak_mib=m,
              batch_sample_peak_mib=rss,batch_seconds=sum(v['seconds'] for v in batches),attempts=len(logs),
              successful=dict(total),exceptions=sum(1-v['success'] for v in logs),inputs=seen,outputs=made)
    write(W/'resources.json',(json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
    print('wall_s',clock,'peak_mib',m,'batch_peak_mib',rss,'attempts',len(logs))
def inventory():
    rows=[]
    for f in sorted(W.rglob('*')):
        if not f.is_file() or f==W/'manifest.csv':continue
        name=home(f)
        assert not name.endswith(('.lock','.lck'))
        rows.append(dict(file=name,bytes=f.stat().st_size,sha256=sha(f)))
    assert sum(v['bytes'] for v in rows)<12288*2**20
    return rows
seen={'package.py':sha(W/'package.py')}
made={}
if sys.argv[1]=='summary':summary()
elif sys.argv[1] in ('create','verify'):
    p=W/'manifest.csv'
    for name in ['README.md','reproduction.md','resources.json','validation.json','cost.csv','grid.csv','paired.csv','layout.csv']:
        assert (W/name).is_file()
    files=inventory()
    if sys.argv[1]=='create':table('manifest.csv',files)
    with p.open(encoding='utf-8',newline='') as f:ref=list(csv.DictReader(f))
    assert [(r['file'],int(r['bytes']),r['sha256']) for r in ref]==[tuple(v.values()) for v in files]
    print('verified',len(files),'bytes',sum(v['bytes'] for v in files),'manifest_sha256',sha(p))
else:raise ValueError('summary | create | verify')
