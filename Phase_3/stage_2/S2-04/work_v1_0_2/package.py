"""Package this revision once and keep both checklist snapshots traceable."""
import datetime,io,csv,hashlib,json,re,sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import verify
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
verify.internal();verify.verify_old()
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=D/'protocol_snapshot.md'
todo=D.parents[1]/'astra_phase3_stage2_todo_v1.0_20261223.md'
b=old.read_bytes();z=todo.read_bytes()
assert b[:b.index(b'## S2-04')]==z[:z.index(b'## S2-04')]
assert b[b.index(b'## S2-05'):]==z[z.index(b'## S2-05'):]
changes=z[z.index(b'## S2-04'):z.index(b'## S2-05')]
assert changes.count(b'- [x] ')==4 and changes.count(b'- [ ] ')==1 and changes.count(b'work_v1_0_2/README.md')==1
links=[]
for p in (D/'README.md',D/'reproduction.md'):
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
        target=(D/link).resolve()
        assert target.is_relative_to(D.parent)
        if target.name not in ('package.json','manifest.csv'):assert target.is_file(),target
        links.append([p.name,link])
assert not (D/'manifest.csv').exists()
evidence=dict(version='1.0.2',at=datetime.datetime.now().astimezone().isoformat(),
    original_manifest=H(D.parent/'work/manifest.csv'),review=H(D.parent/'review/review.md'),
    reading_csv_scope='The original reading.csv records the checklist before S2-04 execution was entered.',
    prior_to_original_entry=json.loads((D/'checks.json').read_bytes())['protocol_before_execution'],
    after_original_before_maintenance=H(old),after_maintenance=H(todo),
    reads='This pass verifies all 995 original manifest entries and the six stage I/O lists, checks review.md, the live checklist and the snapshot, and indexes all files in this release except the manifest itself.',
    writes=['manifest.csv','package.json'],links=links)
with (D/'package.json').open('x',encoding='utf8') as f:json.dump(evidence,f,indent=2,ensure_ascii=False)
entries=[dict(file=p.relative_to(D).as_posix(),bytes=p.stat().st_size,sha256=H(p)) for p in sorted(D.rglob('*')) if p.is_file()]
with (D/'manifest.csv').open('x',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,list(entries[0]),lineterminator='\n')
    w.writeheader();w.writerows(entries)
print(len(entries),'entries',len(links),'links')
