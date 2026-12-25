"""Record supporting documents, validate local links, and index this work directory once."""
import csv,hashlib,io,sys,re,json,datetime
from pathlib import Path
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
P=ROOT/'Phase_3'
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def create(n,records):
    with (W/n).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(records[0]),lineterminator='\n')
        w.writeheader();w.writerows(records)
docs=['stage_2/astra_phase3_stage2_todo_v1.0_20261223.md','stage_1/T03-B/proxy/README.md',
      'stage_1/T03-B_Review_KR/evidence.md','stage_1/Stage1_Framework/methods.md','stage_1/T03-B_Review_KR/decision.md',
      'stage_1/T03-B/proxy/run.py','stage_2/S2-03/work/run.py','stage_2/S2-03/work/generate.py']
refs=[]
for i,k in enumerate(docs):
    p=P/k
    refs.append(dict(path=p.relative_to(ROOT).as_posix(),purpose='protocol_pre_entry' if not i else
               'reading' if i<=4 else 'source_interface_only',sha256=sha(p)))
create('reading.csv',refs)
links=[]
for p in sorted(W.glob('*.md')):
    for k in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
        target=(W/k.split('#')[0]).resolve()
        assert target.is_relative_to(ROOT)
        if target not in (W/'manifest.csv',W/'package.json'):assert target.is_file(),(p,k)
        links.append([p.name,k])
paths=sorted(p for p in W.rglob('*') if p.is_file())
assert not (W/'manifest.csv').exists()
assert all(p.resolve()==p for p in paths)
log=dict(generated=datetime.datetime.now().astimezone().isoformat(),links=links,
    accessed='Index reads every manifest entry below work, plus the exact documents in reading.csv. Manifest excludes itself.',
    prior_files=len(paths),outputs=['reading.csv','package.json','manifest.csv'])
(W/'package.json').write_text(json.dumps(log,indent=2),encoding='utf8')
paths.append(W/'package.json')
create('manifest.csv',[dict(file=p.relative_to(W).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(paths)])
print('links',len(links),'manifest entries',len(paths))
