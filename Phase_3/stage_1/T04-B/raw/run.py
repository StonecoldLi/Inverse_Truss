"""T04-B original A0 replay. Labels are available only in check and verify jobs."""
from pathlib import Path
import sys,os,csv,hashlib,json,datetime,time,traceback,io
from collections import Counter
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import scipy,psutil,threadpoolctl
D=Path(__file__).resolve().parent
S=D.parents[1]
A=S/'T03-A'
T=S/'T04-A'
os.chdir(D)
sys.path.insert(0,str(D))
job=sys.argv[1]
assert job in ('main','check','bias','verify') and sys.flags.isolated and not sys.flags.optimize and sys.dont_write_bytecode
case=job in ('main','bias')
stamp=datetime.datetime.now().astimezone()
start=time.perf_counter()
manifest='ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'
allow={T/'manifest.csv',T/'config.json',D.parent/'plan.md'}
if case:
    allow.update([T/'layout.csv',A/'layout.csv',T/'core.py',T/'inference.py'])
    allow.update(P/f'{g}.npz' for P in (A/'registry',A/'replay',T/'cache') for g in range(25,55))
else:
    allow.update([T/'split.csv',S/'T03-B/split.csv',T/'thresholds.csv',T/'cases.csv'])
issued={}
opened=Counter()
bad=[]
current=[]
def audit(event,args):
    if event!='open' or isinstance(args[0],int):return
    p=Path(os.fsdecode(args[0])).resolve()
    if not p.is_relative_to(S.parents[1]):return
    mode=args[1] or ('w' if args[2]&(os.O_WRONLY|os.O_RDWR) else 'r')
    opened[str(p.relative_to(S.parents[1])),mode]+=1
    if not p.is_relative_to(D) and (p not in allow or any(k in mode for k in '+wxa')):
        bad.append(str(p))
        raise PermissionError(p)
sys.addaudithook(audit)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda:f.read(2**20),b''):h.update(blk)
    return h.hexdigest()
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def bytes_out(path,data):
    if path.exists():
        assert path.read_bytes()==data,('existing data differ',str(path))
    else:
        with path.open('xb') as f:f.write(data)
def save(name,obj):
    bytes_out(D/name,(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def table(name,z,fields=None):
    path=D/name
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=fields or list(z[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(z)
    if path.exists() and name in ('main.csv','features.csv','stress.csv'):
        old=list(rows(path))
        fresh=list(csv.DictReader(io.StringIO(b.getvalue())))
        for collection in (old,fresh):
            for r in collection:
                for k in ('ms','prob_ms'):r.pop(k)
        assert old==fresh,name
    else:bytes_out(path,b.getvalue().encode())
def digest():
    assert sha(T/'manifest.csv')==manifest
    hist={r['file']:r['sha256'] for r in rows(T/'manifest.csv')}
    assert sha(T/'config.json')==hist['config.json']
    cfg=read(T/'config.json')['inputs']
    for p in sorted(allow):
        key=p.relative_to(S.parent).as_posix()
        value=sha(p)
        if p.is_relative_to(T) and p.name!='manifest.csv':
            assert value==hist[p.relative_to(T).as_posix()],key
        elif p!=D.parent/'plan.md' and p!=T/'manifest.csv':
            assert value==cfg[key],key
        issued[key]=value
    for f in ('run.py','plan.md','physics.py' if case else 'audit_results.py'):
        issued['raw/'+f]=sha(D/f)
def neg_controls(fit,packet,geo,g):
    loc=geo['coordinates']
    dup=loc.copy();dup[0]=loc[-1]
    wrong=loc.copy();wrong[0,0]+=1.e-5
    invalid=packet['valid'].copy();invalid[0,1]=False
    nan=packet['delta_mm'].copy();nan[0,0]=np.nan
    tests=[]
    for k,change,meta in [
        ('hidden',dict(member='unavailable'),{}),('key',dict(row=1),{}),
        ('mask',dict(valid=invalid),{}),('load',dict(loads=('W+X','C06')),{}),
        ('nan',dict(delta_mm=nan),{}),('channel',dict(delta_mm=nan[:,:1]),{}),
        ('sigma',dict(sigma_mm=packet['sigma_mm']*2),{}),('mask_type',dict(valid=invalid.astype(int)),{}),
        ('axis',{},dict(axis='Y')),('unit',{},dict(units='m')),('unknown',{},dict(coordinates=wrong)),
        ('duplicate',{},dict(coordinates=dup)),('missing',{},dict(coordinates=loc[:-1]))]:
        try:fit.whiten(dict(packet,**change),**dict(geo,**meta))
        except ValueError as e:tests.append(dict(g=g,test=k,rejected=1,reason=str(e)))
        else:raise AssertionError((g,k))
    return tests
conditions=['geo10','support','loadplus','loadminus','section','drift']
fields='g row condition score group_n tol_ok top first rate amplitudes lo hi failed candidates prob logit_d logit_in ms prob_ms quad_err'.split()
def receipt(name,data):
    r=read(D/name)
    assert r['sha256']==sha(D/data) and r['inputs']['raw/physics.py']==sha(D/'physics.py')
    return r
def run():
    if job=='bias':
        b=read(D/'baseline.json')
        assert b['rows']==1200 and b['mismatches']==0 and b['sha256']==receipt('submitted.json','main.csv')['sha256']
    import physics
    env=physics.original([p.read_bytes() for p in (T/'core.py',T/'inference.py')])
    old=list(rows(A/'layout.csv'))
    layout=list(rows(T/'layout.csv'))
    out=[];tests=[];maps=0
    names=conditions[:1] if job=='main' else conditions[1:]
    for g in range(25,55):
        current[:]=[g]
        tick=time.perf_counter()
        with np.load(A/f'registry/{g}.npz',allow_pickle=False) as x,np.load(A/f'replay/{g}.npz',allow_pickle=False) as o,np.load(T/f'cache/{g}.npz',allow_pickle=False) as c:
            pick=x['pick'];ids=x['member_ids'];h=x['rho'];s=x['sigma']
            loc=x['xyz_m'][pick];Z=x['T'];p=len(pick);nodes=x['node_ids']
            assert np.array_equal(Z,c['T'][:,:p]) and np.array_equal(ids,c['ids'])
            assert np.array_equal(h,c['rho']) and np.array_equal(s,c['sigma'])
            assert np.array_equal(nodes[pick],c['nodes'][:p])
            assert set(o.files)=={'delta_mm','valid','sigma_mm'}
            orig=[r for r in old if r['g']==str(g)]
            positions=[r for r in layout if r['g']==str(g)][:p]
            assert len(positions)==len(orig)==p and len(set(pick))==p and p==(len(c['nodes'])+9)//10
            free=set(x['free'])
            for j,(a,b) in enumerate(zip(positions,orig)):
                assert a['rank']==b['rank']==str(j+1) and a['slot']==b['slot']==str(pick[j])
                assert a['geo']==b['node']==nodes[pick[j]]
                assert a['dof']==b['dof']==str(3*pick[j]+2) and int(a['dof']) in free
                assert np.array_equal([float(a[k]) for k in 'xyz'],loc[j]) and b['axis']=='Z' and b['unit']=='mm'
                maps+=1
            fit=physics.Fitted(env,Z,h,ids,s,loc,job=='main')
            rng=np.random.default_rng([40427,g])
            seq=rng.permutation(p)
            new=rng.permutation(len(nodes))
            renumbered=np.empty((len(nodes),3))
            renumbered[new]=x['xyz_m']
            moved=renumbered[new[pick[seq]]]
            assert not np.array_equal(seq,np.arange(p)) and np.array_equal(moved,loc[seq])
            idx=c['row'];ok=o['valid'][idx];sigma=o['sigma_mm'][idx]
            assert len(set(idx))==len(idx)==40
            if job=='main':
                y=o['delta_mm'][idx]
                assert np.array_equal(c['delta'][:,:p],y)
            stats['prep_ms'].append((time.perf_counter()-tick)*1000)
            for name in names:
                if job=='bias':
                    tick=time.perf_counter()
                    y=c[name]
                    stats['prep_ms'][-1]+=(time.perf_counter()-tick)*1000
                assert y.shape==(40,p,2)
                for j,row in enumerate(idx):
                    current[:]=[g,int(row),name]
                    packet=dict(delta_mm=y[j].copy(),valid=ok[j].copy(),loads=('C06','W+X'),sigma_mm=sigma[j].copy())
                    meta=dict(coordinates=loc,axis='Z',units='mm')
                    if j==0 and name==names[0]:
                        tests.extend(neg_controls(fit,packet,meta,g))
                        assert not np.array_equal(fit.whiten(packet,**meta),fit.whiten(dict(packet,delta_mm=y[j,seq]),**meta))
                    remapped=dict(packet,delta_mm=y[j,seq],valid=ok[j,seq])
                    mmeta=dict(meta,coordinates=moved)
                    assert np.array_equal(fit.whiten(packet,**meta),fit.whiten(remapped,**mmeta))
                    pred=fit(remapped,**mmeta)
                    out.append(dict(g=g,row=int(row),condition=name,**pred))
        if g%5==4:print(g,len(out),round(time.perf_counter()-start,2),flush=True)
    assert maps==1344 and len(out)==len(names)*1200 and len(tests)==390
    table(job+'_negative.csv',tests)
    if job=='main':
        dst='main.csv';receipt_name='submitted.json'
    else:
        table('stress.csv',out,fields)
        out=list(rows(D/'main.csv'))+out
        dst='features.csv';receipt_name='features.json'
    table(dst,out,fields)
    doc=dict(rows=len(out),sha256=sha(D/dst),positions=maps,remapped=1200*len(names),negative=len(tests),
        rows_by_condition=dict(Counter(r['condition'] for r in out)),empty_by_condition=dict(Counter(r['condition'] for r in out if not r['top'])),
        failures=sum(int(r['failed']) for r in out),max_quad_err=max(float(r['quad_err']) for r in out),inputs=issued)
    if job=='bias':doc.update(main_sha256=sha(D/'main.csv'),baseline_sha256=sha(D/'baseline.json'),stress_sha256=sha(D/'stress.csv'))
    save(receipt_name,doc)
    return {k:v for k,v in doc.items() if k!='inputs'}
stats=dict(job=job,started=stamp.isoformat(),cwd=str(D),executable=sys.executable,argv=sys.orig_argv if hasattr(sys,'orig_argv') else ['-I','-B']+sys.argv,
    python=sys.version,numpy=np.__version__,scipy=scipy.__version__,threads=threadpoolctl.threadpool_info(),prep_ms=[],inputs=issued)
try:
    digest()
    if case:answer=run()
    else:
        import audit_results
        answer=audit_results.check(globals())
    stats['threads_end']=threadpoolctl.threadpool_info()
    assert all(s['num_threads']==1 for s in stats['threads_end']) and not bad
    stats['result']=answer
    print(answer)
except BaseException:
    stats.update(failed_key=current,traceback=traceback.format_exc())
    raise
finally:
    stats.update(seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,denied=bad,
                 opens=[dict(path=p,mode=m,n=v) for (p,m),v in opened.items()])
    (D/'logs').mkdir(exist_ok=True)
    save('logs/'+job+'_'+stamp.strftime('%Y%m%d_%H%M%S_%f')+'.json',stats)
