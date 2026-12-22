"""Check cross-table consistency and the dated addendum index. No input data generation."""
from pathlib import Path
import sys,csv,json,io,hashlib,datetime,time
t=time.perf_counter()
R=Path(__file__).resolve().parent
B=R.parent
assert R.name=='K4b' and B.name=='T04-B' and __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert sys.argv[1:] in ([],['create'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(f):
    with (R/f).open('r',encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def obj(f):return json.loads((R/f).read_bytes())
inputs=['pins.json','plan.md','snapshot.py','compatibility.json','boundary.csv','replay_result.json','reproduced.csv',
    'probability/checks.json','transitions/checks.json','transitions/flows.csv','endpoint/comparison.json',
    'endpoint/certificate.json','endpoint/coverage.csv','../reliability/bins.csv','../manifest.csv']
pins=obj('pins.json')
assert sha(B/'manifest.csv')==pins['original']
original={r['path']:r['sha256'] for r in rows('../manifest.csv')}
for k,v in pins['chain'].items():assert sha(B/k)==v==original[k]
run=obj('replay_result.json')
assert run['geo10_counts']==[17,26,14,6,4] and run['verified_with']==pins['checklist_applied']
recreated=rows('reproduced.csv')
assert len(recreated)==run['recreated']==run['same_bytes']==29
assert all(r['sha256']==original[r['path']] for r in recreated)
s=obj('compatibility.json')
assert sha(R/'boundary.csv')==s['boundary_sha'] and not s['wrapper_frozen']
tests=rows('boundary.csv')
assert len(tests)==48 and len([r for r in tests if r['case'].startswith('geo10/') and r['original']=='identical'])==30
assert sum(r['original']=='empty_partition_ValueError' for r in tests)==9
assert s['one_step_and_equality']==9 and s['wrong_binding_rejections']==210
prob=obj('probability/checks.json')
assert not prob['disagreements'] and prob['brier']['rows']==108
assert prob['gates']['fit_q']['rounded_changes']==3 and prob['gates']['evaluation']['rounded_changes']==0
assert prob['gates']['evaluation']['n']==run['rows']['oof.csv']==7200
a=obj('transitions/checks.json')
assert not a['mismatches'] and a['cuts']==54 and a['original_rows']==7200
flow=rows('transitions/flows.csv')
for r in flow:
    if r['method']=='half':assert r['alarm_pre']==r['alarm_post'] and r['alarm_in']==r['alarm_out']=='0'
    for mode in ('in','out'):
        if r['scope'] in ('primary','strong','d10','d25','d50','d80'):
            assert int(r['wrong_'+mode])==int(r['other_top_'+mode])+int(r['outside_'+mode])
            assert int(r['top_hit_'+mode])==int(r['other_top_'+mode])+int(r['hit_'+mode])
assert len(flow)==a['summaries']
q=obj('endpoint/comparison.json')
certificate=obj('endpoint/certificate.json')
assert q['grid_change_keys']==[[certificate['g'],certificate['row']]]==[['48','30']]
assert certificate['float_ties']==certificate['grid_ties']==6 and certificate['mass_direct']=='0.95'
cov=rows('endpoint/coverage.csv')
assert [(r['method'],int(r['covered'])) for r in cov if r['tier']=='d80']==[('et',0),('grid',40),('continuous',41)]
bins=[r for r in rows('../reliability/bins.csv') if r['scope']=='primary' and r['event']=='damage' and r['series']=='cal']
assert len(bins)==10 and sum(int(r['n']) for r in bins)==720 and sum(int(r['n']) for r in bins if r['bin'] in ('4','5'))==694
assert (int(bins[6]['n']),int(bins[6]['positive']),int(bins[9]['n']))==(14,6,4)
summary=dict(recreated=29,original_rows=7200,probability_comparisons=108,transitions=len(flow),intervals=q['cases'],compatibility_checks=len(tests))
manifest=R/'manifest.csv'
if sys.argv[1:]==[] and not manifest.is_file():
    raise FileNotFoundError('Missing K4b manifest. Restore the issued index before replay.')
if sys.argv[1:]==['create'] and not manifest.exists():
    assert all((R/p).is_file() for p in ('README.md','operations.md','replay.ps1','endpoint/README.md','probability/README.md','transitions/README.md'))
    assert not list(R.glob('work_*'))
    buf=io.StringIO(newline='')
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(('path','bytes','sha256'))
    for p in sorted(R.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts:continue
        assert R in p.resolve().parents and not p.is_symlink()
        writer.writerow((p.relative_to(R).as_posix(),p.stat().st_size,sha(p)))
    with manifest.open('xb') as h:h.write(buf.getvalue().encode())
if manifest.exists():
    indexed=rows('manifest.csv')
    for row in indexed:
        p=R/row['path']
        assert R in p.resolve().parents and p.stat().st_size==int(row['bytes']) and sha(p)==row['sha256'],row['path']
    summary.update(files=len(indexed),manifest=sha(manifest))
now=datetime.datetime.now().astimezone()
out=R/'logs'/now.strftime('%Y%m%d_%H%M%S_%f_bundle.json')
with out.open('x',encoding='utf8') as h:
    json.dump(dict(completed=now.isoformat(),argv=[sys.executable,'-I','-B']+sys.argv,sha=sha(R/'bundle.py'),
       fixed_inputs={p:sha(R/p) for p in inputs},result=summary,seconds=time.perf_counter()-t),h,indent=2)
print(summary)
