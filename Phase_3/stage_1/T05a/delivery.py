"""Verify the T05a snapshot, without solver startup or modifying the active checklist."""
from pathlib import Path
import hashlib,io,csv,sys,json,time,datetime,re
assert sys.flags.isolated and __debug__ and sys.dont_write_bytecode and sys.argv[1:] in ([],['create'])
root=Path(__file__).resolve().parent
assert root==Path.cwd() and root.name=='T05a'
index=root/'manifest.csv'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tab(name):
    with Path(name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(name):return json.loads(Path(name).read_bytes())
def main():
    rows=tab('results.csv')
    assert len(rows)==266
    z=[r for r in rows if r['test']=='quartet' and r['axis']=='all']
    assert [(r['family'],int(r['total']),int(r['eligible']),int(r['increments']),int(r['with_direct'])) for r in z]==[('actual',320,320,34,50),('controlled',480,438,340,358)]
    assert len(tab('failures.csv'))==54 and len(tab('physical_readings.csv'))==2640
    assert len(tab('source/members.csv'))==336 and len(tab('split.csv'))==4
    assert obj('audit.json')['ode_rows']==1320 and obj('ansys/summary.json')['steps']==480
    assert all(int(r['n'])==int(r['passed']) for r in tab('convergence.csv'))
    assert all(obj(job+'_checks.json')['failed']==0 and sha(job+'.csv')==obj(job+'_checks.json')['sha'] for job in ('pilot','expanded'))
    required=['beam.py','experiment.py','analysis.py','audit.py','plan.md','source/README.md','ode/README.md','ansys/README.md','README.md','mechanics.md','operations.md','report.html','replay.ps1','view_test.js','checklist_change.json']
    assert all(Path(p).is_file() for p in required)
    change=obj('checklist_change.json')
    initial=Path('checklist_v1.14_before.txt').read_bytes()
    assert hashlib.sha256(initial).hexdigest()==change['before']=='7c84a586251e88826efad7bfe24408377bb5f8f2ada3ead4ab046dfcd0c348a4'
    prior=initial.splitlines(True)
    assert change['lines']==list(range(176,181))
    for i in change['lines']:
        assert prior[i-1].startswith(b'- [ ] ')
        prior[i-1]=prior[i-1].replace(b'- [ ]',b'- [x]',1)
    assert hashlib.sha256(b''.join(prior)).hexdigest()==change['after']
    live=sha(root.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md')
    for f in root.rglob('*.md'):
        for name in re.findall(r'\]\(([^)]*)\)',f.read_text(encoding='utf-8-sig')):
            if name.startswith(('http://','https://')):continue
            p=(f.parent/name.split('#')[0]).resolve()
            if root in p.parents and p!=index:assert p.exists(),(f,name)
    if sys.argv[1:]==['create']:
        stream=io.StringIO(newline='')
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['path','bytes','sha256'])
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==index or '__pycache__' in p.parts:continue
            assert not p.is_symlink() and root in p.resolve().parents
            writer.writerow([p.relative_to(root).as_posix(),p.stat().st_size,sha(p)])
        with index.open('xb') as f:f.write(stream.getvalue().encode())
    files=tab(index)
    names={r['path'] for r in files}
    assert len(files)==len(names) and set(required)<=names
    for r in files:
        p=root/r['path']
        assert root in p.resolve().parents and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],p
    return dict(archived=len(files),manifest=sha(index),live=live,unchanged_since_ticks=live==change['after'],
       terminal_cases=1320,informative_quartets=[34,340],range_exclusions=54)
t=time.perf_counter()
stamp=datetime.datetime.now().astimezone()
result=main()
print(result)
with (root/'logs'/stamp.strftime('%Y%m%d_%H%M%S_%f_delivery.json')).open('x',encoding='utf8') as f:
    json.dump(dict(start=stamp.isoformat(),command=[sys.executable,'-I','-B']+sys.argv,elapsed=time.perf_counter()-t,summary=result),f,indent=2)
