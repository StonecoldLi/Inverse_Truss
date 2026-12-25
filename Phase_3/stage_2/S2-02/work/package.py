"""Packaging and read-only verification, Python -I -B. Does not import any estimator."""
import csv,hashlib,io,json,sys,re
from collections import Counter
from pathlib import Path
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv)==2
W=Path(__file__).resolve().parent
R=W.parents[3]
M=W/'manifest.csv'
T=W.parents[1]/'astra_phase3_stage2_todo_v1.0_20261223.md'
snap=W/'todo_before_S2-02_20261224.txt'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads((W/p).read_bytes())
def rows(p):
    with (W/p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def k(p):return p.relative_to(R).as_posix()
def inventory():
    return [dict(file=p.relative_to(W).as_posix(),bytes=p.stat().st_size,sha256=digest(p))
            for p in sorted(W.rglob('*')) if p.is_file() and p!=M]
def raw(a):
    b=io.StringIO(newline='')
    writer=csv.DictWriter(b,fieldnames=['file','bytes','sha256'],lineterminator='\n')
    writer.writeheader()
    writer.writerows(a)
    return b.getvalue().encode()
mode=sys.argv[1]
assert mode in ('create','verify','sources')
items=inventory()
if mode!='create':assert M.read_bytes()==raw(items),'inventory changed'
local={k(W/r['file']):r['sha256'] for r in items}
assert sum(r['bytes'] for r in items)<2**31
src={r['path']:r['sha256'] for r in rows('sources.csv')}
assert src[k(T)]==digest(snap)
def match(mapping,prior=False):
    for path,h in mapping.items():
        if prior and path in (k(W/'gate_config.json'),k(W/'pipeline.py')):
            path=k(W/'attempt_gate_01'/Path(path).name)
        assert local.get(path,src.get(path))==h,path
for path in ('README.md','reproduction.md'):
    for target in re.findall(r'\]\(([^)]+)\)',(W/path).read_text(encoding='utf8')):
        x=(W/target.split('#')[0]).resolve()
        assert x==M or k(x) in local or k(x) in src,(path,target)
phases='pilot cal verify generate gate calj verifyj submit score summary check'.split()
times=[]
for name in phases:
    rec=load(name+'_receipt.json')
    for tag in ['outputs','code','history']:match(rec[tag])
    times.append(rec['at'])
assert times==sorted(times)
assert load('gate.json')['pass'] and times[4]<times[5]<times[7]
assert times[6]<load('submission.json')['at']<=times[7]<load('score_status.json')['at']<=times[8]
assert load('score_status.json')['submission_sha']==digest(W/'submission.json')
match(load('submission.json')['files'])
for name in ['pilot','generate','gate','submit']:
    match(load(name+'_config.json')['files'])
match(load('attempt_gate_01/gate_config.json')['files'],True)
assert (W/'pipeline.py').read_bytes().replace(b'import struct\n',b'')==(W/'attempt_gate_01/pipeline.py').read_bytes()
audit=load('audit_receipt.json')
match(audit['inputs'])
match(audit['outputs'])
assert audit['pairs_checked']==197544
log=Counter()
failed=[]
for p in W.glob('logs/*/session.json'):
    v=load(p)
    assert v['denied']==0 and v['access']==digest(p.with_name('access.csv'))
    assert all(a['num_threads']==1 for b in ('before','after') for a in v[b])
    if v['ok']:
        log[v['phase']]+=1
        assert v['history_unchanged']
    else:failed.append(p.parent.name)
    match(v['outputs'],not v['ok'])
    match(v['history'])
    for row in rows(p.with_name('access.csv')):
        assert row['allowed']=='1'
        if row['mode']=='w':assert (R/row['path']).is_relative_to(W)
assert log==Counter(phases) and failed==['gate_20261224_204343_393246']
for name in ('gate','submit'):
    v=load(name+'_worker.json')
    match(v['project_imports'])
    assert all(a['num_threads']==1 for b in ('before','after') for a in v[b])
if mode=='sources':
    for path,h in src.items():
        p=R/path
        if p==T:p=snap
        assert (p==snap or p.is_relative_to(W.parents[2]/'stage_1') or p.is_relative_to(W.parents[1]/'S2-01'))
        assert p.resolve()==p and digest(p)==h,p
    print('source match',len(src),'including recorded task sheet snapshot')
if mode=='create':
    with M.open('xb') as out:out.write(raw(items))
print('OK',mode,len(items),'files',sum(r['bytes'] for r in items),'bytes',len(log),'stages',len(failed),'archived startup exception')
print('manifest SHA256',digest(M))
