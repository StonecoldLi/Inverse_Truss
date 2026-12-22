"""Read-only cross-check of supplementary evidence; new rerun files are outside the handed-over list."""
from pathlib import Path
import csv, hashlib, json, re
D=Path(__file__).resolve().parent
S=D.parent
def obj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def match(base,mapping):
    for name,h in mapping.items():
        p=(base/name).resolve()
        assert p.is_relative_to(base) and p.relative_to(S).parts[0] in ('T03-A','T03-B','T03-B_Revision',D.name),name
        if p.is_relative_to(S/'T03-A'):
            assert p.relative_to(S/'T03-A').parts[0] in ('split.csv','manifest.csv','private','replay','registry')
        assert sha(p)==h,name
if not __debug__:raise RuntimeError('Assertions required')
main=D/'runs'/'20261222_183420_965216.json'
q=obj(main)
assert q['ok'] and len(q['tables'])==26 and sha(main.with_suffix('.csv'))==q['access_sha']
match(D,q['scripts']);match(D/'tables',q['tables'])
for name in ['forward_20261222T101807223992Z','compare_20261222T102119979487Z']:
    p=D/'weights'/name
    r=obj(p/'receipt.json')
    assert r['status']=='success'
    match(S,r['inputs']);match(p,r['outputs'])
    for k in r['outputs']:
        if k.endswith('.py.txt'):assert sha(p.parent/k[:-4])==r['outputs'][k]
p=D/'posterior'
r=obj(p/'receipt_20261222T102159_371806Z.json')
assert sha(p/'check.py')==r['code']
match(S,r['inputs']);match(p,r['outputs']);match(p,r['log'])
r=obj(D/'bound/run01/run.json')
assert r['pass_count']==317 and r['fail_count']==0
match(S,r['inputs']);match(S,r['outputs'])
for f in [D/'README.md',D/'audit.md',D/'weights/README.md',D/'bound/README.md',D/'posterior/README.md',D/'report.html']:
    text=f.read_text(encoding='utf-8')
    for v in re.findall(r'\]\(([^)]+)\)|href="([^"]+)"',text):
        ref=(v[0] or v[1]).split('#')[0]
        if ref and '://' not in ref:
            target=(f.parent/ref).resolve()
            assert S.parent in target.parents and target.exists(),(f.name,ref)
with (D/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:items=list(csv.DictReader(f))
assert len(items)==len({r['file'] for r in items})
match(D,{r['file']:r['sha256'] for r in items})
assert all((D/r['file']).stat().st_size==int(r['bytes']) for r in items)
print('PASS',len(items),'files, 26 central tables, 4 numerical receipts, code, logs, links')
print('manifest SHA-256',sha(D/'manifest.csv'))
