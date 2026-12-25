"""Offline delivery checks for S3-01. Never imports upstream programs."""
import csv, hashlib, json, re, subprocess, sys
from pathlib import Path

if not __debug__:
    raise SystemExit("Use ordinary Python, not -O.")
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
def text(p):
    return (W/p).read_text(encoding='utf-8-sig')
def table(p):
    with (W/p).open(encoding='utf-8-sig',newline='') as f:
        b=list(csv.DictReader(f))
    assert all(None not in row and None not in row.values() for row in b),p
    return b
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

files={}
for ledger in ('sources.csv','sources45.csv','sources6.csv','sources_known.csv'):
    for r in table(ledger):
        p=r['path']
        assert files.setdefault(p,r['sha256'])==r['sha256']
assert len(files)==75
src={r['alias']:r for name in ('sources.csv','sources_known.csv') for r in table(name)}
claims=table('claims.csv')
keys={r['ID'] for r in claims}
assert len(keys)==len(claims)==30
assert {*(f'R{i}' for i in range(1,7)),*(f'V1-Q{i}' for i in range(1,4)),*(f'Idea{i}' for i in range(1,6))}<=keys
refs={r['ref_id'] for r in table('references.csv')}
for r in claims:
    assert set(r['文献键'].split())<=refs|{'—'}
    for col in ('建议版本与原行','大纲单元与行'):
        for k,nums in re.findall(r'([A-Z]+):([0-9,-]+)',r[col]):
            assert all(1<=int(n)<=int(src[k]['lines']) for n in re.findall(r'\d+',nums)),(k,nums)
            if col=='建议版本与原行': assert src[k]['path']+'#L'+nums in r['建议原件定位']
    for col in r: assert r[col].strip(),(r['ID'],col)
streams=table('evaluation/streams.csv')
seeds=[int(r[k]) for r in streams for k in list(r)[1:10]]
assert len(set(seeds))==len(seeds)==63 and all(r['status']=='reserved_unused' for r in streams)
for name in ('README.md','protocol.md','outline_delta.md','plan.md','source_note.md'):
    for url in re.findall(r'\]\(([^)\n]+)\)',text(name)):
        if url.startswith('https://'): continue
        if '--seal' in sys.argv and url=='delivery.sha256': continue
        dest=(W/url.split('#')[0]).resolve()
        if W not in dest.parents: assert dest.relative_to(ROOT).as_posix() in files,url
        assert dest.is_file(),(name,url)
results=json.loads(text('audit6.json'))
assert not results['failures'] and not results['missing_or_blocked']
assert sum(len(b['rows']) for b in results['batches'].values())==36
for b in results['batches'].values():
    assert b['max_CP_abs_error']<5.e-14
    assert all(r['archived_failure_count'] in [None,0] for r in b['rows'].values())
a=results['batches']['continuous']['rows']
for d,cross in [('z_55',[[49115,1098],[2413,7374]]),('xyz_35',[[49295,1118],[2296,7291]])]:
    assert a[d+'/B_cont']['cross_alarm_by_pre_yes_first']==cross
assert len(table('45endpoints.csv'))==601 and len(table('45primary.csv'))==360
bent=table('45bent.csv')
for layout,cases,hits,fine,respond,refuse in [('Z72',672,206,167,109,97),('D24',672,158,110,72,86)]:
    items=[r for r in bent if r['layout']==layout]
    assert len(items)==len({r['id'] for r in items})==cases
    assert sum(r['fine']==r['member'] for r in items)==fine
    assert [sum(int(r[k]) for r in items) for k in ('prehit','hit1','joint1','mechref')]==[hits,hits,respond,refuse]
s=json.loads(text('audit45.json'))
assert s['S2-04_endpoints']['truth_eligible']==4371 and s['S2-04_endpoints']['flag_changes']==0
assert s['S2-04_primary']['both_wrong']==23 and s['S2-04_primary']['same_wrong_rod']==3
# Local-only CLI checks. Rebuild summaries in memory under their explicit source lists.
for name in ('fixture_submit.py','evaluation/fixture_score.py','evidence.py','refs_check.py','audit45.py','audit6.py'):
    subprocess.run([sys.executable,'-X','utf8','-B',str(W/name)],cwd=ROOT,check=True)
attachment_names=[
 'plan.md','README.md','claims.csv','protocol.md','split.csv','outline_delta.md','references.csv','source_note.md',
 'audit45.py','audit45.json','audit6.py','audit6.json','45primary.csv','45endpoints.csv','45bent.csv',
 'evidence.py','evidence.json','known.json','refs_check.py','sources.csv','sources45.csv','sources6.csv','sources_known.csv',
 'fixture_submit.py','fixture_submission.json','fixture.sha256','evaluation/fixture_score.py',
 'evaluation/fixture_scored.csv','evaluation/streams.csv','issues.csv','verify.py']
manifest=''.join(sha(W/n)+'  '+n+'\n' for n in attachment_names)
if '--seal' in sys.argv:
    with (W/'delivery.sha256').open('xb') as f: f.write(manifest.encode())
assert manifest==text('delivery.sha256')
print('PASS: 75 unique inputs including plan, 30 claims, 46 references/leads, 63 reserved seeds, 31 delivery files verified.')
