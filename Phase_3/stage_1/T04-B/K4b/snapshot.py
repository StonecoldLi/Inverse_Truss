"""Replay only the original T04-B post-physics snapshot in a temporary copy.
No refitting, checklist edit, live-source execution, or independent review.
"""
from pathlib import Path
import csv,datetime,hashlib,json,os,re,sys,subprocess,tempfile,time,traceback,io
from collections import Counter
start=time.perf_counter()
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
assert sys.argv[1:] in ([],['--check'])
R=Path(__file__).resolve().parent
B=R.parent
S=B.parent
P=S.parent
V=S/'T04-B_Review'
K=S/'T04-B_Review_KR'
LIVE=P/'astra_phase3_stage1_todo_v1.0_20261221.md'
assert (R.name,B.name,S.name,P.name)==('K4b','T04-B','stage_1','Phase_3')
base='ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c'
revision='e86252e04d062c980ca22e9c253ddd1683c7c017358a6dd480054e371fcd9c21'
kr={'checklist_v1.12_after.txt':'4a67d9901101e3cda4e2ecbcb6dddd09effbcae0fdb2bffd397a3f3f921bcce9',
'checklist.patch':'4db9bd6c7fc2c4c199e8e328264acfe281073404f2db88bbcc305d0ec410bfac',
'checks.txt':'f7e1b8fe55292391a9b593c189a197f03ca6bf61e2a85d069ce18fcc0c756f1f',
'decision.md':'040736b9623e005adcaa74ca535ed71887de2428b8e5940ec15e9d42c07bf3d2',
'evidence.md':'40d0f7d5ff4eba01279c6f539e293a773dcc539341377ea3cf898619aba8637c'}
v13='30d14371073f73678694447ed97ee24cf64405393dd730861f51dc8726c6deab'
tag=datetime.datetime.now().astimezone()
log=R/'logs'/tag.strftime('%Y%m%d_%H%M%S_%f')
log.mkdir(parents=True,exist_ok=False)
events=[]
workspace=None
reads={R/'snapshot.py',R/'plan.md',B/'manifest.csv',B/'revision/manifest.csv',LIVE}|{K/x for x in kr}
writes=set()
def relative(p):return os.path.relpath(p,R).replace('\\','/')
def watch(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if P.parent not in p.parents:return
    w=bool(args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    temporary=workspace is not None and workspace in p.parents
    ok=temporary or log in p.parents or p in writes or (not w and p in reads)
    events.append([relative(p),'w' if w else 'r',int(ok)])
    if not ok:raise PermissionError(relative(p))
sys.addaudithook(watch)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def checked(p,h):
    assert sha(p)==h,relative(p)
def j(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(p,b):
    assert p.parent==R or log in p.parents or workspace in p.parents
    if p.parent==R:writes.add(p)
    if p.exists():assert p.read_bytes()==b,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as h:h.write(b)
def save(p,x):put(p,(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def table(p,header,a):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(header)
    w.writerows(a)
    put(p,buf.getvalue().encode())
def inside(d,p):
    dest=(d/p).resolve()
    assert d in dest.parents and not (d/p).is_symlink() and not Path(p).is_absolute() and '..' not in Path(p).parts
    return dest
def inventory(d,h,n):
    checked(d/'manifest.csv',h)
    a=rows(d/'manifest.csv')
    assert n==len({r['path'] for r in a})==len(a)
    for r in a:
        p=inside(d,r['path'])
        reads.add(p)
        assert p.stat().st_size==int(r['bytes'])
        checked(p,r['sha256'])
    return {r['path']:r['sha256'] for r in a}
def patch(old,delta):
    """Rebuild the dated v1.13 in memory using the six recorded unified-diff hunks."""
    src=old.splitlines(True)
    lines=delta.splitlines(True)
    assert lines[0].startswith(b'diff --git') and lines[2].startswith(b'+++ ')
    i,k,blocks=3,0,0
    out=[]
    while i<len(lines):
        item=re.match(rb'@@ -(\d+),(\d+) \+(\d+),(\d+) @@',lines[i])
        assert item,lines[i]
        a,n,b,m=map(int,item.groups())
        i+=1
        blocks+=1
        assert k<=a-1
        out.extend(src[k:a-1])
        k=a-1
        assert len(out)==b-1
        while i<len(lines) and not lines[i].startswith(b'@@'):
            op,line=lines[i][:1],lines[i][1:]
            assert op in (b' ',b'-',b'+')
            if op!=b'+':
                assert src[k]==line,(k,i)
                k+=1
            if op!=b'-':out.append(line)
            i+=1
        assert k==a-1+n and len(out)==b-1+m
    assert blocks==6
    return b''.join(out+src[k:])
def preflight():
    global files,history
    files=inventory(B,base,197)
    inventory(B/'revision',revision,141)
    for p,h in kr.items():checked(K/p,h)
    rc=j(B/'revision/checks.json')
    for parent,ref in [(V,rc['review_sha256']),(B,rc['post_manifest_sha256'])]:
        for name,h in ref.items():
            p=inside(parent,name)
            reads.add(p)
            checked(p,h)
    assert len(rc['review_sha256'])==7 and len(rc['post_manifest_sha256'])==4
    before=(B/'checklist_v1.12.md').read_bytes()
    delta=j(B/'checklist_change.json')
    after=(K/'checklist_v1.12_after.txt').read_bytes()
    assert (digest(before),digest(after))==(delta['before'],delta['after'])
    ib=[i for i,(x,y) in enumerate(zip(before,after)) if x!=y]
    assert ib==delta['byte_offsets'] and len(after)==len(before) and len(ib)==2
    assert [before[:i].count(b'\n')+1 for i in ib]==delta['lines']==[161,164]
    assert all(before[i-3:i+2]==b'- [ ]' and after[i-3:i+2]==b'- [x]' for i in ib)
    current=patch(after,(K/'checklist.patch').read_bytes())
    assert digest(current)==v13 and b'v1.13' in current
    receipt['live_sha256']=sha(LIVE)
    receipt['live_equals_K4b']=receipt['live_sha256']==v13
    for file,expected in [('predicted.json','predicted'),('freeze.json','freeze'),('oof.csv','oof'),('cases.csv','cases_sha256')]:
        checked(B/file,j(B/'score.json')[expected])
    submission=j(B/'predicted.json')
    assert submission['rows']==7200 and submission['freeze']==files['freeze.json'] and submission['oof']==files['oof.csv']
    fr=j(B/'freeze.json')
    assert not fr['independent'] and fr['general_threshold'] is None and not fr['trigger'] and fr['extra_reads']==0
    routes=j(B/'routes.json')
    cfg=j(B/'config.json')
    for mapping in [fr['sha256'],routes['origin'],routes['routes']]:
        for n,h in mapping.items():assert files[n]==h
    history={}
    for name,h in cfg['sources'].items():
        if not name.startswith('../'):
            assert files[name]==h
            continue
        p=inside(S,name[3:])
        reads.add(p)
        checked(p,h)
        history[p]=h
    assert len(cfg['sources'])==16 and not cfg['independent'] and cfg['receipt'] is None
    assert len(fr['sha256'])==18 and len(routes['origin'])==4 and len(routes['routes'])==9
    checked(V/'recomputed_main_table.csv',files['results.csv'])
    exact=[]
    split=rows(B/'split.csv')
    assert len(split)==len({r['parent'] for r in split})==30
    assert sum(int(r['p']) for r in split)==1344
    for r in split:
        i=int(r['fold'])
        m=fr['models'][i]
        assert m==j(B/f'fold{i}.json') and i==m['fold']
        assert r['g'] in cfg['folds'][str(i)]['evaluate']
        assert r['loads']=='C06|W+X' and int(r['p'])==(int(r['free_z'])+9)//10
        exact.append([r['g'],r['parent'],r['inputs_sha'],i,files[f'fold{i}.json'],m['cuts']['geo10'],m['q_cut'],r['members'],r['p'],2*int(r['p']),2*int(r['p']),0])
    table(R/'fold_binding.csv',['g','parent','inputs_sha','eval_fold','model_sha256','score_cut','q_cut','members','points','healthy_reads','current_reads','extra_reads'],exact)
    assert [int(r['g']) for r in split]==list(range(25,55))
    pin=dict(original=base,revision=revision,review_KR=kr,checklist_before=digest(before),checklist_applied=digest(after),
             changed_lines=delta['lines'],patch_hunks=6,checklist_K4b=v13,source_count=16,freeze_files=18,route_files=9,
             chain={k:files[k] for k in ['freeze.json','predicted.json','oof.csv','score.json','cases.csv','results.csv','paired.csv','reliability/brier.csv']},
             binding_sha=sha(R/'fold_binding.csv'),scope='existing graph and original evaluation fold only',deployment=None)
    save(R/'pins.json',pin)
    return after,current
def invoke(folder,task,*,negative=False):
    reliability=task=='reliability'
    d=folder/'reliability' if reliability else folder
    doing=['analyze.py'] if reliability else ['run.py',task]
    assert task in ('predict','score','report','reliability','verify','index')
    for name in [doing[0]]+(['figures.py'] if reliability else ['model.py','pipeline.py']):
        checked(d/name,files[(d/name).relative_to(folder).as_posix()])
    cmd=[sys.executable,'-I','-B']+doing
    logs=d/'logs'
    previous=set(logs.glob('*.json'))
    t=time.perf_counter()
    completed=subprocess.run(cmd,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=240,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    elapsed=time.perf_counter()-t
    label='v1.13_negative' if negative else task
    put(log/(label+'.txt'),completed.stdout)
    found=list(set(logs.glob('*.json'))-previous)
    assert len(found)==1,(task,completed.returncode,completed.stdout[-500:])
    src=found[0]
    rec=j(src)
    trace=src.with_suffix('.csv')
    checked(trace,rec.get('events_sha',rec.get('access_sha')))
    put(log/(label+'.csv'),trace.read_bytes())
    put(log/(label+'.json'),src.read_bytes())
    if task=='predict':
        sources={a['path'] for a in rows(trace) if a['mode']=='r'}
        assert {s for s in sources if s.startswith('routing/')}=={f'routing/f{i}/evaluate.csv' for i in range(3)}
        assert not (sources&{'cases.csv','truth.csv','score.json','results.csv'})
        # The frozen program reopens its own new output to compute the submission digest.
        oof_events=[a['mode'] for a in rows(trace) if a['path']=='oof.csv']
        assert oof_events[0]=='w' and oof_events[-1]=='r' and 'w' not in oof_events[oof_events.index('r'):]
    assert rec['blocked']==0 and all(p.get('n',p.get('num_threads'))==1 for p in rec['threads'])
    receipt['jobs'].append(dict(job=label,argv=cmd,exit=completed.returncode,seconds=elapsed,log_sha=sha(src),opens=len(rows(trace)),peak_bytes=rec.get('peak_bytes')))
    if negative:
        assert completed.returncode and 'assert sha(todo)' in rec['status'] and 'AssertionError' in rec['status'],rec['status']
    else:
        assert completed.returncode==0 and rec.get('status','ok')=='ok' and rec.get('ok',True),completed.stdout[-1000:]
    print(label,'version assertion confirmed' if negative else 'ok',round(elapsed,2),flush=True)
def execute(v12,v13bytes):
    home=workspace/'Phase_3'
    dev=home/'stage_1'/'T04-B'
    def copyone(n):
        assert n in files
        src=inside(B,n)
        checked(src,files[n])
        put(dev/n,src.read_bytes())
    # A second, deliberately incompatible tree demonstrates that the original
    # verification command really fails at its checklist assertion and nowhere earlier.
    badhome=workspace/'probe'/'Phase_3'
    bad=badhome/'stage_1'/'T04-B'
    put(badhome/LIVE.name,v13bytes)
    for n in ['run.py','verify.py','model.py','pipeline.py','checklist_v1.12.md']:
        put(bad/n,(B/n).read_bytes())
    invoke(bad,'verify',negative=True)
    # Start the original prediction without label tables or historical outputs.
    inputs=['run.py','model.py','pipeline.py','config.json','freeze.json','routes.json','split.csv']+[
        f'fold{i}.json' for i in range(3)]+[f'routing/f{i}/evaluate.csv' for i in range(3)]
    for n in inputs:copyone(n)
    assert not (dev/'cases.csv').exists() and not (dev/'oof.csv').exists() and not (dev.parent/'T04-A').exists()
    invoke(dev,'predict')
    generated=['oof.csv','predicted.json']
    for n in generated:checked(dev/n,files[n])
    # Compare the submission before copying any labels for scoring.
    for src,h in history.items():
        checked(src,h)
        put(dev.parent/src.relative_to(S),src.read_bytes())
    put(home/LIVE.name,v12)
    invoke(dev,'score')
    scored=['cases.csv','score.json','failures.csv']
    for n in scored:checked(dev/n,files[n])
    generated.extend(scored)
    report=['results.csv','paired.csv','strata.csv','cost.csv','timing.csv','healthy_alerts.csv','flips.csv']
    ver=['verification.json','probability_by_condition.csv','policy_tests.csv']
    reliability=[k for k in files if k.startswith('reliability/') and '/logs/' not in k and Path(k).suffix in ('.html','.csv','.svg')]
    # Carry original CPU timing logs rather than treating new times as original timings.
    for n in sorted(set(files)-set(generated+report+ver+reliability)):
        copyone(n)
    invoke(dev,'report')
    invoke(dev,'reliability')
    for n in report+reliability:checked(dev/n,files[n])
    invoke(dev,'verify')
    generated.extend(report+reliability+ver)
    for n in generated:checked(dev/n,files[n])
    put(dev/'manifest.csv',(B/'manifest.csv').read_bytes())
    invoke(dev,'index')
    for n,h in files.items():checked(dev/n,h)
    actual={n:len(rows(dev/n)) for n in ['oof.csv','cases.csv','thresholds.csv','results.csv','paired.csv','reliability/brier.csv','failures.csv']}
    assert list(actual.values())==[7200,7200,18,88,186,36,0]
    x=rows(dev/'cases.csv')
    assert len({(r['condition'],r['g'],r['row']) for r in x})==7200
    folds={r['g']:r['eval_fold'] for r in rows(R/'fold_binding.csv')}
    assert all(folds[r['g']]==r['fold'] for r in x)
    def total(scope,col):
        q=[r for r in x if r['scope']==scope and r['condition']=='geo10']
        assert len(q)==360
        return sum(int(r[col]) for r in q)
    main=[total('healthy','alarm')]+[total('primary',k) for k in ('alarm','raw_top','top_hit','hit')]
    assert main==[17,26,14,6,4]
    table(R/'reproduced.csv',['path','bytes','sha256','data_rows'],[[k,(dev/k).stat().st_size,sha(dev/k),actual.get(k,'')] for k in generated])
    ans=dict(original_files=197,recreated=len(generated),same_bytes=len(generated),rows=actual,geo10_counts=main,
             version_probe='v1.13 fails original version check',verified_with=digest(v12),submitted_before_label_copy=True,
             replay_start='original held-out physical predictions, three folds',refit=False,revision_used_in_decisions=False)
    save(R/'replay_result.json',ans)
    receipt.update(ans)
receipt=dict(started=tag.isoformat(),argv=[sys.executable,'-I','-B']+sys.argv,python=sys.version,jobs=[],ok=False)
try:
    receipt.update(code_sha=sha(R/'snapshot.py'),plan_sha=sha(R/'plan.md'))
    v12,updated=preflight()
    if sys.argv[1:]==[]:
        tmp=tempfile.TemporaryDirectory(prefix='work_',dir=R)
        workspace=Path(tmp.name).resolve()
        assert workspace.parent==R and workspace.name.startswith('work_')
        try:execute(v12,updated)
        finally:
            assert workspace.resolve()==workspace and workspace.parent==R and workspace.name.startswith('work_')
            tmp.cleanup()
            assert not workspace.exists()
            receipt['private_copy_removed']=True
    assert sha(LIVE)==receipt['live_sha256']
    preflight()
    assert not any(e[2]==0 for e in events)
    receipt['ok']=True
    print('verified original 197, revision 141, review 7 + 5, v1.13 patch, 3 folds',receipt.get('geo10_counts'),flush=True)
except BaseException:
    receipt['error']=traceback.format_exc()
    raise
finally:
    receipt.update(seconds=time.perf_counter()-start,blocked=sum(e[2]==0 for e in events))
    table(log/'access.csv',['path','mode','allowed'],events[:])
    receipt['access_sha']=sha(log/'access.csv')
    save(log/'session.json',receipt)
    print(relative(log/'session.json'))
