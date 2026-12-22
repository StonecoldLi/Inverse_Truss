"""Final receipt and inventory. Check only the recorded T03-B checkboxes and read-only source proofs."""
from pathlib import Path
import sys,os,csv,io,datetime,json,time,hashlib,platform,traceback
D=Path(__file__).resolve().parent;R=D.parents[2];A=D.parent/'T03-A';todo=D.parents[1]/'astra_phase3_stage1_todo_v1.0_20261221.md'
assert Path.cwd()==D and sys.flags.isolated and not sys.flags.optimize and sys.dont_write_bytecode
job=sys.argv[1];assert job in ('mark','index','verify')
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()
def csvbytes(fields,rows):
    t=io.StringIO(newline='');w=csv.writer(t);w.writerow(fields);w.writerows(rows)
    return t.getvalue().encode('utf-8-sig')
def put(name,data):
    p=Path(name)
    if p.exists():assert p.read_bytes()==data,p
    else:
        with p.open('xb') as f:f.write(data)
def dump(name,v):put(name,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False).encode())
runs=[];start=time.perf_counter()
def audit(e,a):
    if e not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(R):return
    w=e=='os.mkdir' or e=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p.is_relative_to(D) and (not w or job!='verify') or p==todo and (not w or job=='mark') or not w and p==A/'manifest.csv'
    runs.append((now(),e,p.relative_to(R).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(audit)
def verify_evidence():
    assert sha(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    info=obj('release/summary.json')
    assert info['models']==21 and info['weights']==63 and info['logs']==45
    assert all(sha(k)==v for k,v in info['files'].items())
    for k,h in obj('eval/frozen.json').items():
        if not k.startswith('../'):assert sha(k)==h,k
    for k,h in obj('eval/checksums.json').items():assert sha(D/'eval'/k)==h,k
    for k,h in obj('third/summary.json')['outputs'].items():assert sha(D/'third'/k)==h
    assert obj('third/summary.json')['rows']==164300
    assert obj('third/opening.json')['script']==sha('third/check.py')
    for k,h in obj('third/opening.json')['bound'].items():assert sha('third/plan.md' if k=='plan' else k)==h
    assert all(sha('proxy/evaluation/'+k+'.csv')==h for k,h in obj('proxy/evaluation/receipt.json')['files'].items())
    assert len(read('replayed/compared.csv'))==2970 and len(read('release/process.csv'))==45
    assert sum(int(q['matched']) for q in read('input_check/matched.csv'))==6211
    assert len(read('main.csv'))==56 and not read('failures.csv') and len(read('eval/thresholds.csv'))==408
    assert obj('physical/reconciliation.json')['adaptive_n']==108
    assert all(sha('physical/'+n)==Path('physical/'+n+'.sha256').read_text().strip() for n in ('base.csv','11.csv','29.csv','47.csv','diagnostics.csv','integration.csv'))
    assert len(read('proxy/evaluation/train130.csv'))==130 and len(read('proxy/evaluation/select18.csv'))==18 and len(read('proxy/evaluation/large12.csv'))==12
    for f in ['README.md','operations.md','report.html','proxy/README.md','physical/README.md','eval/protocol.md','eval/reliability_main.svg']:
        assert Path(f).stat().st_size>200,f
def changes(before):
    fields=[b'- [ ] ',b'- [x] '];lines=before.splitlines(keepends=True)
    for j,s in [(133,'C 的提名与复核'),(134,'概率和区间'),(135,'D 的样本暴露'),(136,'训练与报告')]:
        assert lines[j-1].startswith(fields[0]) and s.encode() in lines[j-1],j
        lines[j-1]=lines[j-1].replace(*fields,1)
    assert lines[131].startswith(fields[0])
    return b''.join(lines)
def inventory():
    rows=[]
    for p in sorted(D.rglob('*')):
        if p.is_file() and p!=D/'manifest.csv':
            assert p.resolve()==p
            rows.append((p.relative_to(D).as_posix(),p.stat().st_size,sha(p)))
    return csvbytes(('file','bytes','sha256'),rows),len(rows)
stamp=now();rec=dict(job=job,command=[sys.executable,'-I','-B',*sys.argv],time=stamp,python=sys.version,cpu=platform.processor(),script=sha(__file__),implementation='single Python process, no BLAS',ok=False)
try:
    verify_evidence()
    old=obj('checks.json')['prior'][todo.as_posix()]
    if job=='mark':
        assert sha(todo)==old
        before=todo.read_bytes();after=changes(before)
        put('checklist_before.txt',before)
        assert sha('checklist_before.txt')==old and todo.read_bytes()==before
        with todo.open('r+b') as f:
            assert f.read()==before
            f.seek(0);f.write(after);f.truncate()
        assert todo.read_bytes()==after
        dump('checklist_change.json',dict(time=now(),prior=old,after=sha(todo),lines=[133,134,135,136],pending=[132]))
    else:
        assert sha('checklist_before.txt')==old
        m=obj('checklist_change.json')
        assert hashlib.sha256(changes(Path('checklist_before.txt').read_bytes())).hexdigest()==m['after']
        print('checklist at handoff unchanged:',sha(todo)==m['after'])
    rec.update(ok=True)
except BaseException:
    rec['error']=traceback.format_exc()
    raise
finally:
    rec.update(seconds=time.perf_counter()-start,end=now(),events=len(runs),blocked=sum(1-z[-1] for z in runs))
    if job=='mark' or job=='index' and not rec['ok']:
        key='logs/handoff_'+datetime.datetime.now().strftime('%H%M%S_%f')
        put(key+'.csv',csvbytes(['time','event','file','write','allowed'],runs.copy()))
        dump(key+'.json',rec)
    print(job,rec['ok'],rec['events'],rec['blocked'])
    assert not rec['blocked']
if job!='mark':
    data,n=inventory()
    if job=='index':put('manifest.csv',data)
    assert Path('manifest.csv').read_bytes()==data
    print(n,'files',sha('manifest.csv'),'audit events including inventory',len(runs),'blocked',sum(1-z[-1] for z in runs))
