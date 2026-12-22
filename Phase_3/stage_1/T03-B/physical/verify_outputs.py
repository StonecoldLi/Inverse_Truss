"""Read-only check of the physical receipts, CSV and evidence content. Does not open historical data."""
from pathlib import Path
import csv,sys,hashlib,json,collections
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
D=Path(__file__).resolve().parent
def digest(file):
    f=(D/file).resolve()
    assert f.is_relative_to(D)
    return hashlib.sha256(f.read_bytes()).hexdigest()
def read(file):
    with (D/file).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def valid(file,hashval):
    assert digest(file)==hashval==(D/(str(file)+'.sha256')).read_text(encoding='ascii')
seen=set()
for receipt in sorted((D/'logs').glob('*.json')):
    r=json.loads(receipt.read_bytes())
    if not r['ok']:
        print('retained failed attempt',receipt.name)
        continue
    job=r['stage']
    assert job not in seen and r['blocked']==0
    assert not r['verify']
    seen.add(job)
    for stage in ('before','after'):
        assert r[stage] and all(t['num_threads']==1 for t in r[stage])
    for key,val in r['sources'].items():assert digest(key)==val
    audit=receipt.with_suffix('.csv')
    events=list(read(audit))
    valid(audit.relative_to(D),digest(audit))
    assert all(t['allowed']=='1' for t in events)
    assert len(events)==r['events']
    if job!='summary':
        assert not any(('/private/' in t['path'] or '/eval/' in t['path'] or '/targets/' in t['path']) for t in events)
    else:
        pos=next(i for i,v in enumerate(events) if v['path'].endswith('T03-A/private/cases.csv'))
        for label in ('base','11','29','47'):
            assert any(t['path'].endswith('/physical/'+label+'.csv') for t in events[:pos])
    for key,val in r['outputs'].items():valid(key,val)
    print(job,r['events'],r['blocked'],len(r['outputs']),r['seconds'],r['peak_bytes'])
assert seen=={'base','11','29','47','summary'}
archive=D/'logs/summary_02'
r=json.loads((archive/'summary_130706_284638.json').read_bytes())
assert r['sources']['summary.py']==digest(archive/'summary.py.txt')
valid(archive/'diagnostics.csv',r['outputs']['diagnostics.csv'])
for name in ('integration.csv','replay_checks.csv','adaptive_checks.csv','reconciliation.json','g25r6.csv'):
    valid(name,r['outputs'][name])
diff=collections.Counter()
new=list(read('diagnostics.csv'))
old=list(read(archive/'diagnostics.csv'))
assert len(old)==len(new)==334
for x,y in zip(old,new):
    assert x.keys()==y.keys()
    for k in x:
        if x[k]!=y[k]:
            assert x[k]=='' and y[k].isdigit()
            diff[k]+=1
assert diff=={'proposal_hit':170,'actual_hit':112,'unique_pair':90}
print('summary blank cells filled',dict(diff))
for f in ('base','11','29','47'):
    keys=set()
    for q in read(f+'.csv'):
        k=(q['method'],q['g'],q['row'],q['eval_fold'])
        assert k not in keys
        keys.add(k)
        assert q['seed']==('0' if f=='base' else f)
        assert all(0<=float(a)<=.8 for key in ('amplitudes','pair_rates') for a in q[key].split('|') if a)
        assert float(q['ms'])>=0 and float(q['score'])>=0
        if q['prob']:assert 0<=float(q['prob'])<=1
    assert len(keys)==(22408 if f=='base' else 21905)
    print(f,len(keys))
print('receipts, thread counts, local outputs and frozen keys verified')
