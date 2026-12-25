"""Check the maintenance package and exact sources, without running any models."""
import csv,io,json,sys,hashlib
from pathlib import Path
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and sys.argv[1:] in ([],['create'])
W=Path(__file__).resolve().parent
M=W/'manifest.csv'
R=W.parents[3]
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()
items=[dict(file=p.name,bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(W.iterdir()) if p.is_file() and p!=M]
f=io.StringIO(newline='')
w=csv.DictWriter(f,fieldnames=['file','bytes','sha256'],lineterminator='\n')
w.writeheader()
w.writerows(items)
b=f.getvalue().encode('utf8')
if sys.argv[1:]==[]:assert M.read_bytes()==b
meta=json.loads((W/'receipt.json').read_bytes())
for k,h in meta['files'].items():assert digest(W/k)==h
with (W/'inputs.csv').open(encoding='utf8',newline='') as file:
    sources=list(csv.DictReader(file))
for v in sources:
    p=R/v['path']
    assert p.resolve()==p and (p.is_relative_to(W.parent) or p==W.parents[1]/'S2-01/work/threshold.py')
    assert digest(p)==v['sha256'],p
assert meta['cases']==15660 and meta['differences']==0 and meta['new_invalid_accepted']==0
assert meta['malformed']==360 and meta['malformed_config']==330 and meta['bounds_rows']==9
assert all(r['num_threads']==1 for r in meta['threads_before']+meta['threads_after'])
assert digest(W/'check_first_attempt.py.txt')=='ba7ffcf414e593b4b91342dc7566c8929d4d386071ad5b12f0374b960244ac0f'
if sys.argv[1:]==['create']:
    with M.open('xb') as file:file.write(b)
print('OK',len(items),'files',len(sources),'sources',digest(M))
