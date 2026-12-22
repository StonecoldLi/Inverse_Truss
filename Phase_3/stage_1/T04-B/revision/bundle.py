"""Read-only joins across the four investigations and sealed delivery index for the revision only."""
from pathlib import Path
import sys,hashlib,datetime,json,csv,io,time,math
start=time.perf_counter()
R=Path(__file__).resolve().parent
B=R.parent
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__ and R.name=='revision' and B.name=='T04-B'
assert sys.argv[1:] in [[],['create']]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def key(r):return r['condition'],r['g'],r['row']
def emit(p,b):
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
manifest=R/'manifest.csv'
assert sha(B/'cases.csv')=='7b8b62ba99e603228832f5691874f7adc26c693b849e2a62d0297751b04b5a9e'
cases={key(r):r for r in read(B/'cases.csv')}
arms={(k,p) for k in cases for p in ([''] if k[0]=='geo10' else ['','matched_'])}
assert len(arms)==13200
totals={}
# Every post-alarm action must keep the alarm. Verify q is the original physical mass.
ref=set()
for r in read(R/'refusal/decisions.csv'):
    k=key(r)
    prefix='' if r['policy']=='frozen' else 'matched_'
    assert (k,prefix) not in ref
    ref.add((k,prefix))
    t=cases[k]
    assert t['scope']==r['scope'] and t[prefix+'alarm']==r['alarm']
    assert abs(float(r['q'])-float(t['raw_in']))<1e-12
    assert int(r['issued'])==(int(t[prefix+'issued']) and float(t['raw_in'])>.5)
    assert int(r['refusal'])+int(r['issued'])==int(r['alarm'])
    if t['scope'] in ('primary','strong'):
        assert int(r['top_hit'])==int(t[prefix+'top_hit'])*int(r['issued'])
assert ref==arms
totals['refusal']=len(ref)
# New score and thresholds must not alter candidate identity or base score.
scale=set()
hits=[]
for r in read(R/'scale/cases.csv'):
    k=key(r)
    prefix='' if r['threshold']=='clean' else 'matched_'
    t=cases[k]
    method=r['method']
    ident=(k,prefix,method)
    assert ident not in scale
    scale.add(ident)
    assert t[prefix+'alarm']==r['base_alarm'] and all(r[a]==t[a] for a in ('score','member','member2','d','top','first'))
    assert int(r['alarm'])==int(float(r['adjusted'])>float(r['cut']) and t['tol_ok']=='1')
    if method=='log15':
        assert abs(float(r['adjusted'])-float(t['score'])+1.5*math.log(int(t['candidates'])))<1e-9
        if k[0]=='geo10' and t['scope']=='primary' and r['top_hit']!=t['top_hit']:hits.append(k)
assert hits==[('geo10','45','28')]
assert scale=={(k,p,m) for k,p in arms for m in ['log15','fitMean']}
totals['scale']=len(scale)
iv=set()
for r in read(R/'interval/scored.csv'):
    k=('geo10',r['g'],r['row'])
    t=cases[k]
    assert k not in iv
    iv.add(k)
    assert all(t[j]==r[j] for j in ('member','scope','d','first','top','alarm','top_hit'))
    assert r['first_hit']==t['hit'] and r['et_first']==t['covered']
assert iv=={k for k,t in cases.items() if k[0]=='geo10' and t['scope'] in ('primary','strong')}
totals['interval']=len(iv)
assert json.loads((R/'interval/score.json').read_bytes())['changes'][0]['g']=='48'
assert json.loads((R/'refusal/verified.json').read_bytes())['failures']==0
assert json.loads((R/'scale/checks.json').read_bytes())['stats']['base_rows']==7200
assert (R/'overview.html').read_text(encoding='utf8').count('class="track"')==24
totals['frozen']=len(cases)
if sys.argv[1:]:
    if not manifest.exists():
        assert all((R/p).exists() for p in ['README.md','replay.ps1','overview.html','interval/README.md','refusal/README.md','scale/README.md'])
        buf=io.StringIO(newline='')
        w=csv.writer(buf,lineterminator='\n')
        w.writerow(['path','bytes','sha256'])
        for p in sorted(R.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                assert not p.is_symlink() and R in p.resolve().parents
                w.writerow([p.relative_to(R).as_posix(),p.stat().st_size,sha(p)])
        emit(manifest,buf.getvalue().encode())
if manifest.exists():
    records=list(read(manifest))
    for t in records:
        p=R/t['path']
        assert R in p.resolve().parents and p.stat().st_size==int(t['bytes']) and sha(p)==t['sha256'],p
    totals.update(manifest=len(records),sha=sha(manifest))
now=datetime.datetime.now().astimezone()
emit(R/'logs'/now.strftime('%Y%m%d_%H%M%S_%f_bundle.json'),json.dumps(dict(utc_offset_time=now.isoformat(),
     inputs=['../cases.csv','refusal/decisions.csv','scale/cases.csv','interval/scored.csv','overview.html',
     'interval/score.json','refusal/verified.json','scale/checks.json'],results=totals,seconds=time.perf_counter()-start),indent=2).encode())
print(totals)
