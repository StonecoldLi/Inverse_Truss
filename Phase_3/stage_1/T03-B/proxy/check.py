"""Read-only replay of frozen proxy files and direct recount of case-level decisions."""
from collections import Counter,defaultdict
import csv, math, numpy as np, time
def stream(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def run(h):
    D=h.D;P=D/'pred';E=D/'evaluation';L=D/'logs';C=D/'curves'
    manifest=h.obj(P/'submit.json');ev=h.obj(E/'receipt.json')
    assert manifest['anonymous']==h.sha(P/'anonymous.csv') and manifest['setup']==h.sha(P/'setup.csv')
    assert h.sha(P/'submit.json')==ev['submit'] and ev['score']==h.sha(D/'score.py')
    assert h.sha(D/'inverse.py')==manifest['source']
    jobs={}
    for stamp in {manifest['stamp'],ev['stamp']}:
        kind='infer' if stamp==manifest['stamp'] else 'score'
        z=h.obj(L/(kind+'_'+stamp+'.json'));jobs[stamp]=z
        assert z['ok'] and z['blocked']==0 and all(p['num_threads']==1 for p in z['before']+z['after'])
        assert z['results']['receipt']==h.sha(P/'submit.json' if kind=='infer' else E/'receipt.json')
        if kind=='infer':
            assert all('/private/' not in q for q in z['inputs'])
    assert jobs[manifest['stamp']]['end']<jobs[ev['stamp']]['start']
    for o in manifest,ev:
        assert h.sha(D/'plan.md')==o['plan'] and h.sha(D/'run.py')==o['run']
    for name,sha in ev['files'].items():assert h.sha(E/(name+'.csv'))==sha
    for name,n in [('train130',130),('select18',18),('large12',12),('legacy_members',480),('members',930)]:
        assert len(h.read(E/(name+'.csv')))==n
    assert sum(m['legacy_MG_overlap']=='True' for m in h.read(E/'members.csv'))==1
    assert all(m['D0_explicit_fit']=='False' and m['B11_explicit_fit']=='False' for m in h.read(E/'members.csv'))
    readings=h.read(P/'setup.csv');assert len(readings)==57
    angles=[];build=[];num_checks=0
    for g in h.GS:
        row=h.obj(C/(g+'.json'));tag=row['stamp'];src=C/(g+'.npz')
        if tag not in jobs:jobs[tag]=h.obj(L/('library_'+tag+'.json'))
        assert jobs[tag]['ok'] and jobs[tag]['blocked']==0
        assert all(p['num_threads']==1 for p in jobs[tag]['before']+jobs[tag]['after'])
        assert row['sha']==manifest['curves'][g]==h.sha(src)
        assert row['source']==h.sha(h.T/f'registry/{g}.npz')
        assert row['frozen']==h.sha(D/'frozen.py') and row['plan']==manifest['plan'] and row['run']==manifest['run']
        assert g in jobs[tag]['results']['graphs'] and jobs[tag]['end']<jobs[manifest['stamp']]['start']
        direct=h.read(C/(g+'.csv'));assert len(direct)==12
        assert all(float(q[k])<=1.e-8 for q in direct for k in ('D0_mm','B11_mm','explicit_equal_EA_mm'))
        num_checks+=len(direct)
        for v in ('D0','B11'):
            assert row[v+'_fd_n']==2*row['members'] and row[v+'_fd_ratio']<=1
        x=h.split[g]
        for ns,sig in [('main',(float(x['sigma_C06']),float(x['sigma_WX']))),('fixed',(.01,.01))]:
            q,=[r for r in readings if r['g']==g and (float(r['sigma_C06']),float(r['sigma_WX']))==sig]
            assert all(float(q[k+'_projection_error'])<=1.e-8 for k in ('gridA','0a','B11'))
            angles.append(dict(g=g,noise=ns,members=row['members'],**{k:int(q[k]) for k in ('0a_nonweak','B11_nonweak','0a_reverse','B11_reverse')}))
        build.append(row)
    checks={}
    for k,v in jobs.items():
        acl=h.read(L/(v['stage']+'_'+k+'.csv'))
        assert len(acl)==v['events'] and all(q['allowed']=='1' for q in acl)
        if v['stage']!='score':assert all('/private/' not in q['path'] for q in acl)
    table=defaultdict(Counter);scores=defaultdict(list);support=Counter();changes=Counter()
    rows=h.read(E/'cases.csv')
    old=D/'evaluation_first_invalid'
    if old.exists():
        original=h.obj(old/'receipt.json')
        assert original['submit']==ev['submit'] and original['files']['thresholds']==ev['files']['thresholds']
        assert h.sha(old/'cases.csv')==original['files']['cases'] and h.sha(L/'score_first.txt')==original['score']
        for a,b in zip(stream(old/'cases.csv'),rows):
            changes.update(k for k,v in a.items() if b[k]!=v)
        assert set(changes)<=set('hit top_hit recovered extra l1 error in_screen in_screen_n legacy_MG_overlap'.split())
    assert len(rows)==26400 and len(h.read(E/'blind.csv'))==396
    for q in rows:
        if q['scope']=='healthy':scores[q['method'],q['noise'],q['fold']].append(float(q['score']))
    assert len(scores)==66 and all(len(t)==120 for t in scores.values())
    cuts={k:sorted(t)[114] for k,t in scores.items()}
    data=h.read(E/'for_third.csv')
    assert len(data)==len(rows)
    for r,t in zip(rows,data):
        g=r['g'];method=r['method'];ns=r['noise'];scope=r['scope'];tag=(method,ns,scope)
        assert (int(r['fold'])+1)%3==int(r['cal_fold']) and r['fold']==h.split[g]['fold']
        c=cuts[method,ns,r['cal_fold']];assert c==float(r['cut'])
        alert=float(r['score'])>c and int(r['tol_ok'])==1
        valid=alert and int(r['group'])==1;op=r['first'] if valid else '';rate=float(r['rate']) if valid else 0.
        assert valid==(op!='') and 0<=rate<=.8
        actual={r['member']:float(r['d']),r['member2']:float(r['d2'])};actual.pop('',None)
        best=(len(actual)==1 and op in actual)
        near=set(r['top'].split('|'))-{''} if alert and int(r['group'])<=3 else set()
        top=bool(actual) and set(actual)<=near
        assert len(near)<=3
        err=sum(abs(actual.get(k,0)-(rate if k==op else 0)) for k in set(actual)|{op})
        assert abs(err-float(r['l1']))<1.e-12
        for k,v in [('hit',best),('top_hit',top),('alarm',alert),('issued',valid)]:assert r[k]==t[k]==str(v)
        assert t['first']==op and float(t['rate'])==rate
        assert all(t[k]==r[k] for k in ('method','seed','g','row'))
        rec=table[tag];rec.update(n=1,hit=int(best),alarm=int(alert),top_hit=int(top),extra=len(near-set(actual)),
                                  recovered=len(near&set(actual)),failed=int(r['failed']),refusal=int(r['refusal']=='True'))
        if scope=='primary':support[method,ns,g,r['role'],r['d']]+=1
        assert int(r['failed'])==0
    assert len(support)==11*2*30*6 and set(support.values())=={2}
    main=h.read(E/'results.csv');assert len(main)==66
    for q in main:
        key=q['method'],q['noise'],q['scope']
        rec=table[key]
        assert all(int(q[k])==v for k,v in rec.items())
        H=table[key[:2]+('healthy',)]
        assert H['alarm']==int(q['false_alarm']) and H['n']==int(q['health_n'])==360
        assert int(q['n'])==(120 if q['scope']=='pair' else 360)
        assert int(q['err05'])<=int(q['valid'])<=int(q['hit'])
    for p in h.read(E/'paired.csv'):
        assert int(p['left_top'])-int(p['right_top'])==int(p['gain'])-int(p['loss'])
    concise=dict(job_hashes={t:jobs[t]['inputs']['Phase_3/stage_1/T03-B/proxy/run.py'] for t in jobs},
        rows=len(rows),references=num_checks,summary_rows=len(main),changed_against_invalid=dict(changes),
        build_s=sum(q['batched_setup_total_s'] for q in build),control_s=sum(q['control_s'] for q in build),
        max_residual_error_mm=max(float(r[k+'_projection_error']) for r in readings for k in ['gridA','0a','B11']),
        by_noise={ns:{k:sum(q[k] for q in angles if q['noise']==ns) for k in ('members','0a_nonweak','B11_nonweak','0a_reverse','B11_reverse')} for ns in ('main','fixed')})
    final=L/'technical.json'
    if final.exists():
        prior=h.obj(final)
        assert prior['results']==concise and prior['source']==h.sha(D/'check.py')
    else:
        after=h.pools()
        evidence=dict(source=h.sha(D/'check.py'),command=h.log['command'],start=h.log['start'],end=h.now(),
            before=h.log['before'],after=after,seconds=time.perf_counter()-h.start,peak=h.psutil.Process().memory_info().peak_wset,
            events=len(h.events),blocked=sum(1-i[-1] for i in h.events),results=concise)
        assert evidence['blocked']==0
        h.dump(final,evidence)
        h.table(L/'technical_access.csv',[dict(zip(('time','event','path','write','allowed'),q)) for q in h.events[:evidence['events']]])
    print(concise)
    return concise
