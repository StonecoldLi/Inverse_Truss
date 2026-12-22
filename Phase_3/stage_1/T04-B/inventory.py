"""Make one immutable inventory with a snapshot of the append-only lineage journal."""
import csv,hashlib,sys,json
from pathlib import Path
D=Path(__file__).resolve().parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
manifest=D/'manifest.csv'
live=D/'lineage'/'access.jsonl'
saved=D/'lineage_at_delivery.jsonl'
def check_append():
    with live.open('rb') as h:assert h.read(saved.stat().st_size)==saved.read_bytes()
if not manifest.exists():
    assert (D/'checklist_change.json').exists() and (D/'verification.json').exists()
    if not saved.exists():
        with saved.open('xb') as out:out.write(live.read_bytes())
    check_append()
    entries=[]
    for p in sorted(D.rglob('*')):
        if p==live or not p.is_file() or '__pycache__' in p.parts:continue
        assert not p.is_symlink()
        raw=p.read_bytes()
        entries.append((p.relative_to(D).as_posix(),len(raw),hashlib.sha256(raw).hexdigest()))
    with manifest.open('x',newline='',encoding='utf-8') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['path','bytes','sha256'])
        w.writerows(entries)
check_append()
print('lineage receipt prefix verified',len(saved.read_bytes().splitlines()),'entries')
