"""Read-only file integrity check. Ignores everything outside the delivered manifest."""
import sys,csv,hashlib,json
from pathlib import Path
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(name,h):
    p=W/name
    assert p.resolve()==p and p.is_relative_to(W) and sha(p)==h,p
def read(name):
    with (W/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def data(n):return json.loads((W/n).read_bytes())
files=read('manifest.csv')
assert len(files)==len(set(r['file'] for r in files))
for r in files:check(r['file'],r['sha256'])
for k,h in data('artifacts/seal/g0/fixed.json')['files'].items():check((ROOT/k).relative_to(W),h)
for k,h in data('artifacts/report/g0/receipt.json')['outputs'].items():
    p=(ROOT/k).relative_to(W)
    archived=W/'artifacts/raw_report'/p
    check(archived.relative_to(W) if archived.is_file() else p,h)
for stage in ('release','quality'):
    for k,h in data('artifacts/'+stage+'.json')['outputs'].items():check(k,h)
assert len(read('gradients.csv'))==1080
assert len(read('recovery.csv'))==17160
assert len(read('H4.csv'))==30
assert all(r['valid']=='True' and r['scoring_failures']=='0' for r in read('H4.csv'))
assert sum(int(r['n']) for r in read('trajectory_check.csv'))==len((W/'traces.csv').read_bytes().splitlines())-1
print('OK',len(files),'files, signed inputs, provisional tables and final outputs. SHA256',sha(W/'manifest.csv'))
