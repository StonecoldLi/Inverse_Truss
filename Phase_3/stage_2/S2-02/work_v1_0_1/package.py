"""Read-only verify, or create manifests once after all stages."""
import csv,io,hashlib,json,re,sys
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__ and sys.argv[1:] in (['create'],['verify'])
W=Path(__file__).resolve().parent
R=W.parents[3]
B=W.parent/'work'
A=W.parent/'review'
M=W/'manifest.csv'
F=W/'sources.csv'
load=lambda p:json.loads((W/p).read_bytes())
key=lambda p:p.relative_to(R).as_posix()
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):d.update(part)
    return d.hexdigest()
def serialized(rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode('utf8')
def bind(p,raw):
    if sys.argv[1]=='create' and not p.exists():
        with p.open('xb') as f:f.write(raw)
    assert raw==p.read_bytes(),str(p)
def current():
    return [dict(file=p.relative_to(W).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(W.rglob('*')) if p.is_file() and p!=M]
if sys.argv[1]=='verify':assert M.read_bytes()==serialized(current())
assert sha(B/'manifest.csv')=='28c3bc4e68018c1032ea3505618fe3907c0116185e284984954c9b120df4b4b8'
assert sha(A/'review.md')=='68837c9ff0337e61bc057dd170ca2dadc91a213c94a4f06234a26d5723c5189d'
catalog={key(B/v['file']):v['sha256'] for v in csv.DictReader((B/'manifest.csv').open(encoding='utf8'))}
sources={}
digests={}
def verify(mapping):
    for k,h in mapping.items():
        p=R/k
        assert p.resolve()==p and (p.is_relative_to(W) or p.is_relative_to(A) or p.is_relative_to(B)
               or p==W.parents[1]/'S2-01/work/threshold.py')
        if k not in digests:digests[k]=sha(p)
        assert digests[k]==h,k
        if p.is_relative_to(B) and p!=B/'manifest.csv':assert catalog[k]==h
        if not p.is_relative_to(W):sources[k]=h
def threads(v):
    for tag in (('before','after') if 'before' in v else ('threads_before','threads_after')):
        assert v[tag] and all(r['num_threads']==1 for r in v[tag])
for name in ('submit','score','crosscheck','baseline'):
    v=load(name+'_receipt.json')
    verify(v['inputs'])
    verify(v.get('outputs',{}))
    if name in ('baseline','crosscheck'):threads(v)
verify(load("submission.json")['hashes'])
assert load("gate.json")['at']<load("submission.json")['at']<=load("submit_receipt.json")['at']<load("score_config.json")['at']
assert load('validation.json')['order_matched']==2160 and load('crosscheck_receipt.json')['decision_differences']==0
status=load('worker_status.json')
threads(status)
assert status['open_start'] and status['open_end'] and status['denied_as_expected']==272
times=[]
for p in sorted((W/'logs').glob('*/session.json')):
    v=load(p)
    assert v['success'] and v['denied']==0 and sha(p.with_name('access.csv'))==v['access_sha256']
    threads(v)
    verify(v['inputs'])
    verify(v['outputs'])
    if v['phase']=='submit':
        assert not any(x.endswith(('labels.csv','scored.csv','submitted.csv')) for x in v['inputs'])
    times.append(v['seconds'])
assert len(times)==2
elapsed=sum(times)+sum(load(n+'_receipt.json')['seconds'] for n in ('baseline','crosscheck'))
assert elapsed<600
for f in ('README.md','reproduction.md'):
    for s in re.findall(r'\]\(([^)]+)\)',(W/f).read_text(encoding='utf8')):
        p=(W/s.split('#')[0]).resolve()
        if key(p) in catalog:verify({key(p):catalog[key(p)]})
        assert (p.is_relative_to(W) and (p in (F,M) or p.is_file())) or key(p) in sources,s
bind(F,serialized([dict(path=k,sha256=v) for k,v in sorted(sources.items())]))
files=current()
assert sum(r['bytes'] for r in files)<300*2**20
bind(M,serialized(files))
print('OK',len(files),'supplement files',len(sources),'sources',round(elapsed,2),'seconds',sha(M))
