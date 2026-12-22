"""Reconcile reports, experiment traces, allowed historical inputs and independent read-only receipts."""
from driver import *
import subprocess,collections,re
from urllib.parse import unquote
def trace_check(p):
    r=obj(p);f=p.with_suffix('.csv');arg=' '.join(r['command'][4:])
    assert r['blocked']==0 and sha(f)==r['events_sha256']
    assert r['before'] and all(x['threads']==1 for x in r['before'])
    if r['ok']:assert r['after'] and all(x['threads']==1 for x in r['after'])
    assert r['job']==r['command'][4] and r['input_manifest']==cfg['source_hashes']
    plan=dict(r['plan'])
    if r['job']=='third' and not r['ok']:
        assert 'NameError' in r['traceback'] and "name 'Path' is not defined" in r['traceback']
        assert plan.pop('transfer.py')==sha('history/transfer_first.txt')
    if arg=='index diagnostics' and not r['ok']:
        assert "KeyError: 'cut'" in r['traceback'] and Path('history/decomposition_first.txt').is_file()
    if not r['ok'] and p.parent.name=='logs':
        assert arg=='third'
    validate(plan)
    ext=set();n=0;area=D.relative_to(R).as_posix()
    for e in read(f):
        n+=1
        assert int(e['allowed']) and '..' not in Path(e['path']).parts
        if e['path']==area or e['path'].startswith(area+'/'):
            if r['job']=='train':
                assert e['path'].split('/')[-2] not in {'evaluation','cross','review','checks','transfer','posterior','sensitivity','census','risk'}
            continue
        assert not int(e['write']),e
        name=e['path']
        loc=R/name
        ext.add(loc)
        if r['job'] in ('train','learn','pre','single','pair','bias','test','replay','verify_pair'):
            assert (loc.is_relative_to(A) or loc.is_relative_to(B)) and not loc.is_relative_to(A/'private')
            assert not loc.is_relative_to(B/'eval') and not loc.is_relative_to(A/'checks')
        if loc.is_relative_to(R/'Phase_2'):assert r['job']=='third' and name.endswith('/main_x.npz')
    assert r['events']==n
    row=dict(receipt=p.as_posix(),command=arg,ok=int(r['ok']),started=r['started'],ended=r['ended'],
             seconds=r['seconds'],peak_python_bytes=r['peak_bytes'],events=n,blocked=0,threads=1,sha256=sha(p))
    return row,ext
def sources(items):
    # Validation does not follow arbitrary paths from access files.
    reg={R/'Phase_2'/'stage_2'/'02'/'learning'/s['role']/s['tag']/'main_x.npz':s['inputs_sha'] for s in split.values()}
    extra={A/'manifest.csv':cfg['source_hashes']['a'],B/'manifest.csv':cfg['source_hashes']['b'],
           V/'review.md':cfg['source_hashes']['review'],V/'recomputed_main_table.csv':obj('review/answered.json')['recomputed']}
    for key in ('proxy/evaluation/legacy_members.csv','eval/calibration_keys.csv'):
        allow.add(B/key)
    # Third-load inputs were checked at opening. Verification only checks the logged names
    # and their pinned hashes from split.csv. It never opens the 55 third-load sources again.
    out=[]
    for p in sorted(items):
        if p in reg:
            out.append(dict(file=p.relative_to(R).as_posix(),sha256=reg[p],check='previously_opened_by_third_only'))
            continue
        if p in extra:expected=extra[p]
        elif p.is_relative_to(A):expected=pina[p.relative_to(A).as_posix()]
        elif p.is_relative_to(B):expected=pinb[p.relative_to(B).as_posix()]
        else:raise AssertionError(p)
        assert p in allow and sha(p)==expected,p
        out.append(dict(file=p.relative_to(R).as_posix(),sha256=expected,check='hashed'))
    assert sum(q['check']=='previously_opened_by_third_only' for q in out)==55
    return out
def original():
    pin_b('handoff.py')
    run=subprocess.run([sys.executable,'-I','-B','handoff.py','verify'],cwd=B,creationflags=subprocess.CREATE_NO_WINDOW,
          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
    body=run.stdout.decode('utf8','replace')
    assert run.returncode==0 and cfg['source_hashes']['b'] in body and '892 files' in body and 'blocked 0' in body,body
    return dict(command=['python','-I','-B','handoff.py','verify'],cwd='../T03-B',exit=run.returncode,output=body)
def check_stages():
    assert sha(V/'review.md')==cfg['source_hashes']['review']
    t=obj('training/pre.json');validate(t['sources']);validate(t['readout'])
    assert len(t['input_pins'])==185 and all(sha(pin_a(p))==h for p,h in t['input_pins'].items())
    src=obj('training/replay.json');validate(src['pins'])
    assert src['steps']==14500 and src['draws']==58000 and src['checkpoints']==58 and src['folds']==9
    for s in cfg['seeds']:
        path=Path(f'training/{s}')
        start=obj(path/'start.json');done=obj(path/'done.json')
        assert start['pre']==sha('training/pre.json') and t['timestamp']<start['timestamp']<done['finished']
        validate(start['source'])
        for k,f in [('weights','weights.json'),('trace','trace.csv'),('selection','selection.csv'),('start','start.json')]:
            assert sha(path/f)==done[k]
    sub=obj('evaluation/submitted.json')
    validate(sub['files']);score=obj('evaluation/receipt.json')
    assert score['submitted']==sha('evaluation/submitted.json') and score['n']==125800 and score['fail']==12
    validate(score['source']);validate({'evaluation/'+k+'.csv':v for k,v in score['outputs'].items()})
    assert all(sha(p+'.csv')==score['outputs'][p] for p in ('results','failures'))
    for branch,n in [('single',17805),('pair',64098),('bias',3375),('learn',52572)]:
        q=obj('pred/'+branch+'.json');validate(q['source'])
        assert q['rows']==n and q['time']<=sub['time'] and q['sha']==sha('pred/'+branch+'.csv')
        if branch=='learn':validate(q['model'])
    q=obj('posterior/receipt.json')
    assert q['receipt']==sha('evaluation/receipt.json') and q['max_mass_err']<1.e-8
    validate(q['source'])
    after=obj('transfer/receipt.json')
    for name in ('pins','outputs'):validate(after[name])
    assert after['graphs']==55 and after['scored']+after['bias_skipped']==score['n']
    if Path('transfer/opening.json').exists():
        first=obj('transfer/opening.json')
        assert first['pin']=={**after['pins'],'transfer.py':sha('history/transfer_first.txt')}
        assert sub['time']<first['time']<obj('transfer/restart.json')['time']
    cross=obj('cross/receipt.json')
    assert cross['returncode']==0 and cross['released'] and cross['spec']==sha('cross_spec.md')
    assert all(sha(Path('cross/job')/k)==h for k,h in cross['files'].items())
    assert obj('cross/summary.json')['passed']==96
    for dest,keys in [('sensitivity/upper',['code']),('sensitivity/shared_event',['files']),('sensitivity/repeat',['outputs']),
                      ('checks/proof',['code']),('checks/contrast',['inputs','outputs']),('checks/attribution',['inputs','outputs']),
                      ('checks/demo',['code']),('checks/report',['files']),('risk/receipt',['source','outputs']),('census/receipt',['inputs','outputs'])]:
        unit=obj(dest+'.json')
        for k in keys:validate(unit[k])
    assert sha('report.html')==obj('checks/report.json')['sha256']==obj('checks/layout.json')['document']
    assert obj('checks/layout.json')['audit']==sha('layout.py')
    census=obj('census/receipt.json');assert census['obs']==213952 and census['replay']==19440
    for f in range(3):
        a=obj(f'risk/h{f}.json');validate(a['source']);validate(a['outputs'])
        a=obj(f'sensitivity/fold{f}.json');validate(a['pins'])
        assert a['hash']==sha(f'sensitivity/fold{f}.csv')
        for q in read(f'sensitivity/fold{f}.csv'):
            g=q['g']
            assert sha(f'sensitivity/{g}.npy')==q['results_sha'] and sha(f'sensitivity/{g}_keys.csv')==q['key_sha']
            b=obj(f'census/{g}.json')
            assert b['source']==census['inputs'] and sha(f'census/{g}.npy')==b['predictions']
    for row in read('checks/demo_commands.csv'):
        for k,f in [('nominal','nominal.npz'),('observation','observation.npz'),('policy','policy.json'),('output','example_output.json')]:
            assert sha(Path('demo')/row['directory']/f)==row[k]
def links():
    checked=0
    for p in sorted(D.rglob('*.md'))+[D/'report.html']:
        text=p.read_text(encoding='utf-8')
        paths=re.findall(r'\]\(([^)]+)\)',text) if p.suffix=='.md' else re.findall(r'href="([^"]+)"',text)
        for target in paths:
            if target.startswith(('https://','http://','#')):continue
            s=Path(os.path.abspath(p.parent/unquote(target.split('#')[0])))
            assert s.is_relative_to(D.parents[1])
            if s==D/'manifest.csv' or s in (D/'process.csv',D/'inputs.csv',D/'inventory.json'):continue
            assert s.exists(),(p,s)
            checked+=1
    return checked
def inventory():
    data=[]
    for p in sorted(D.rglob('*')):
        if p.is_relative_to(D/'receipts') or p==D/'manifest.csv' or not p.is_file():continue
        assert p.resolve()==p and p.suffix!='.pyc'
        data.append(dict(file=p.relative_to(D).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    return data
def deliver(verify):
    assert Path('manifest.csv').exists()==verify,'Index once, use verify for an indexed delivery'
    check_stages()
    records=[];external=set()
    logs=sorted(Path('logs').glob('*.json'));receipts=sorted(Path('receipts').glob('*.json'))
    for root in [Path('logs'),Path('receipts')]:
        assert {q.stem for q in root.glob('*.json')}=={q.stem for q in root.glob('*.csv')}
    for file in logs+receipts:
        row,files=trace_check(file)
        if file.parent.name=='logs':
            records.append(row);external.update(files)
    original_state=original()
    links_n=links()
    files=sources(external)
    success={q['command'] for q in records if q['ok']}
    assert set(('pre','train 11','train 29','train 47','learn','single','pair','bias','score','third','review','cross','interval',
                'stress 0','stress 1','stress 2','repeat','source 0','source 1','source 2','source 3','source score','blindcheck',
                'spot','test','report health 0','report health 1','report health 2','ceiling','report bound','report risk','report tables','report'))<=success
    index_runs=[]
    reviewed={}
    for p in receipts:
        r=obj(p);cmd=' '.join(r['command'][4:])
        if r['ok']:
            reviewed[cmd]=r
            if cmd=='index':index_runs.append(r)
    assert all(q in reviewed for q in ('index diagnostics','index layout','verify_score','verify_pair','check_report','check_cross','replay'))
    assert reviewed['replay']['result']['equal']==52572 and reviewed['verify_pair']['result']['replayed']==990
    assert max(q['ended'] for q in records if q['command']=='score' and q['ok'])<min(q['started'] for q in records if q['command']=='third')
    if not verify:
        assert sha(todo)==cfg['source_hashes']['list']
        # Give the frozen receipts their own digest. Subsequent audits only append new receipts.
        meta=dict(version=cfg['version'],historical=original_state,checklist_sha=sha(todo),links=links_n,
            logs=len(records),success=sum(r['ok'] for r in records),blocked=sum(r['blocked'] for r in records),
            python_events=sum(r['events'] for r in records),successful_process_seconds=sum(r['seconds'] for r in records if r['ok']),
            max_process_peak=max(r['peak_python_bytes'] for r in records),historical_files_logged=len(files),
            preserved_receipts={p.as_posix():sha(p) for p in receipts},source=code('archive.py handover.py layout.py decomposition.py'))
        table('process.csv',sorted(records,key=lambda x:x['started']));table('inputs.csv',files)
        dump('inventory.json',meta)
        table('manifest.csv',inventory())
    else:
        meta=obj('inventory.json')
        validate(meta['source']);validate(meta['preserved_receipts'])
        assert meta['logs']==len(records) and len(files)==meta['historical_files_logged']
        assert list(read('inputs.csv'))==files
        assert len(index_runs)>=1 and any(r['result']['manifest']==sha('manifest.csv') for r in index_runs)
    rows=inventory()
    assert list(read('manifest.csv'))==[{k:str(v) for k,v in r.items()} for r in rows]
    final=dict(manifest=sha('manifest.csv'),files=len(rows),bytes=sum(q['bytes'] for q in rows),logs=len(records),receipts_checked=len(receipts),
               links=links_n,historical_verified=892,inputs=len(files),todo_unchanged=sha(todo)==cfg['source_hashes']['list'],success_index=len(index_runs))
    print(final)
    return final
