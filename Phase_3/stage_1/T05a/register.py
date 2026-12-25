"""One-time record of the five verified execution items. Not called by replay."""
from pathlib import Path
import datetime,hashlib,json,csv,os,sys
root=Path(__file__).resolve().parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert root==Path.cwd() and root.name=='T05a' and sys.argv[1:]==['record-execution']
todo=root.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md'
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def tab(f):
    with Path(f).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
assert not (root/'manifest.csv').exists()
before=todo.read_bytes()
assert sha(before)=='7c84a586251e88826efad7bfe24408377bb5f8f2ada3ead4ab046dfcd0c348a4'
for p in ['source/README.md','ansys/README.md','ode/README.md','mechanics.md','README.md','operations.md','plan.md','analysis.json','audit.json','report.html','cost.csv']:
    assert Path(p).stat().st_size>0
for part in ['pilot','expanded']:
    check=load(part+'_checks.json')
    assert check['failed']==0 and check['sha']==sha(Path(part+'.csv').read_bytes())
    assert all(v==check['endpoints'] for v in check['convergence'].values())
assert len(tab('reversal.csv'))==792 and len(tab('quartets.csv'))==800
assert len(tab('gauges.csv'))==352 and len(tab('mapping_negative.csv'))==20
assert len(tab('source/members.csv'))==336 and len(tab('failures.csv'))==54
assert load('audit.json')['ode_rows']==1320 and load('ansys/summary.json')['steps']==480
for entry in ['20261223_131329_203950_pilot','20261223_131334_658348_expanded','20261223_131342_713708_analysis','20261223_131345_256154_audit']:
    r=load(root/'logs'/entry/'process.json')
    assert r['status']=='ok' and r['blocked']==0
    assert all(sha(Path(f).read_bytes())==v for f,v in r['files'].items())
lines=list(range(176,181))
parts=before.splitlines(True)
pos=[]
for i in lines:
    assert parts[i-1].startswith(b'- [ ] ')
    pos.append(sum(map(len,parts[:i-1]))+3)
    parts[i-1]=parts[i-1].replace(b'- [ ]',b'- [x]',1)
after=b''.join(parts)
assert [i for i,(l,r) in enumerate(zip(before,after)) if l!=r]==pos and len(before)==len(after)
with Path('checklist_v1.14_before.txt').open('xb') as h:h.write(before)
with todo.open('r+b') as h:
    assert h.read()==before
    for offset in pos:
        h.seek(offset)
        assert h.write(b'x')==1
    h.flush()
    os.fsync(h.fileno())
assert todo.read_bytes()==after
result=dict(when=datetime.datetime.now().astimezone().isoformat(),before=sha(before),after=sha(after),
    path=todo.name,lines=lines,byte_offsets=pos,script=sha(Path(__file__).read_bytes()),command=[sys.executable,'-I','-B']+sys.argv,
    role='execution only',review_signed=False,K5a_signed=False)
with Path('checklist_change.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
print(result)
