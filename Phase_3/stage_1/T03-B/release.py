"""Reconcile anonymous files and locked checkpoints. No historical data access."""
from pathlib import Path
import os,sys,time,datetime,io,hashlib,math,csv,json,traceback,platform
from collections import defaultdict
D=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize and Path.cwd()==D
assert sys.argv[1] in ('create','verify')
verify=sys.argv[1]=='verify'
for k in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS'):os.environ[k+'_NUM_THREADS']='1'
stamp=lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
ev=[];t=time.perf_counter()
def guard(mode,a):
    if mode not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(D.parents[2]):return
    w=mode=='os.mkdir' or mode=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p.is_relative_to(D) and (p==D or p.parent==D or p.relative_to(D).parts[0] in ('pre','logs','weights','nn','selection','release'))
    if w:ok=ok and not verify and (p.is_relative_to(D/'release') or p.parent==D/'nn')
    ev.append(dict(time=stamp(),event=mode,path=p.relative_to(D.parents[2]).as_posix(),write=int(w),allowed=int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def obj(p):return json.loads(Path(p).read_bytes())
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def chk(p):assert sha(p)==Path(str(p)+'.sha256').read_text().strip(),p
def put(p,x):
    p=Path(p)
    if verify or p.exists():assert p.read_bytes()==x,p
    else:
        if not p.parent.exists():p.parent.mkdir()
        with p.open('xb') as fp:fp.write(x)
def table(p,rows):
    a=io.StringIO(newline='');w=csv.DictWriter(a,list(rows[0]));w.writeheader();w.writerows(rows)
    put(p,a.getvalue().encode('utf-8-sig'))
def dump(p,v):put(p,json.dumps(v,indent=2,allow_nan=False).encode())
def check_log(j):
    assert j['ok'] and j['blocked']==0
    for step in ['before','after']:
        assert j[step]['intra']==j[step]['interop']==1 and all(t['num_threads']==1 for t in j[step]['libraries'])
def main():
    cfg=obj('config.json');req=read('requests.csv');sel=read('selection/labels.csv')
    assert all(sha(k)==v for k,v in cfg['fixed'].items()) and sha('selection/labels.csv')==cfg['selection']
    folds={q['g']:int(q['fold']) for q in read('split.csv')}
    expected=[(q['g'],q['row'],q['eval_fold']) for q in req];assert len(set(expected))==len(req)==4381
    assert all(folds[g] in (int(f),(int(f)+1)%3) for g,j,f in expected)
    assert all(folds[q['g']]==(int(q['eval_fold'])+2)%3 for q in sel)
    trace=[];summary=[];cost=[];proc=[];combined={};steps=0
    for seed in cfg['seeds']:
        pre=f'pre/{seed}/ok.json';c=obj(pre)
        assert c['ok'] and c['seed']==seed and c['updates']==0 and c['grad']==56 and c['mapping']==75 and c['transforms']==525
        assert all(sha(p)==v for p,v in c['bound'].items()) and c['delta_inputs']==cfg['delta_inputs']
        def logget(k,a):
            logs=[p for p in Path('logs').glob(f'{k}_{seed}_{a}_*.json') if obj(p)['ok']]
            assert len(logs)==1,logs
            p=logs[0];u=obj(p);check_log(u)
            assert len(read(p.with_suffix('.csv')))==u['events'] and u['preflight']==sha(pre)
            proc.append(dict(mode=k,seed=seed,arm=a,start=u['time'],end=u['finished'],seconds=u['seconds'],events=u['events'],blocked=u['blocked'],peak_bytes=u['peak_bytes'],log=p.as_posix(),digest=sha(p)))
            return u
        gate=logget('check','B')
        rows=[];refdraw=None
        for a in cfg['arms']:
            loc=Path(f'weights/{seed}/{a}');p=loc/'done.json';chk(p)
            b=obj(p);st=obj(loc/'start.json');cv=read(loc/'curve.csv');vv=read(loc/'selection.csv')
            assert st['initial']==c['weights'][a] and st['file']==sha(loc/'start.pt') and st['bound']==c['bound']
            assert b['initial']==sha(loc/'start.json') and b['train']==sha(loc/'curve.csv') and b['validation']==sha(loc/'selection.csv')
            assert b['bound']==c['bound'] and b['preflight']==sha(pre) and b['steps']==len(cv)<=cfg['max_steps']
            tr=logget('train',a);sub=logget('submit',a)
            assert tr['record']==sub['weights']==sha(p) and sub['inference']==sha('infer.py')
            assert gate['finished']<=tr['time']<tr['finished']<=sub['time'] and sub['checks']==165 and sub['equivariance']<1.e-5
            for j,q in enumerate(cv,1):
                ii=list(map(int,q['slots'].split('|')))
                assert len(set(ii))==4 and min(ii)>=0 and max(ii)<80 and int(q['step'])==j and int(q['health'])==(2 if a=='Balanced' else 1)
                assert all(math.isfinite(float(q[k])) for k in ('loss','grad','ms'))
            seq=[(q['g'],q['slots']) for q in cv]
            assert all(set(q[0] for q in seq[j:j+25])=={f'{k:02}' for k in range(25)} for j in range(0,len(seq),25))
            if refdraw is not None:
                n=min(len(refdraw),len(seq))
                if a!='Balanced':assert seq[:n]==refdraw[:n]
                else:assert [q[0] for q in seq[:n]]==[q[0] for q in refdraw[:n]]
            if refdraw is None or a!='Balanced' and len(seq)>len(refdraw):refdraw=seq
            for f in range(3):
                best=b['best'][str(f)]
                assert sha(loc/(str(best['step'])+'.pt'))==best['sha']
                data=[q for q in vv if int(q['eval_fold'])==f]
                v=float('inf');stale=0
                for ii,q in enumerate(data,1):
                    assert int(q['step'])==ii*250 and stale<8
                    assert set(q['graphs'].split('|'))=={g for g in folds if int(g)>=25 and folds[g]==(f+2)%3}
                    val=float(q['loss']);assert abs(val-np.mean(list(map(float,q['each'].split('|')))))<1e-12
                    if val<v:v=val;which=ii*250;stale=0
                    else:stale+=1
                    assert int(q['best_step'])==which and int(q['stale'])==stale
                    trace.append(dict(seed=seed,arm=a,**q,training_loss_250=np.mean([float(l['loss']) for l in cv[ii*250-250:ii*250]])))
                assert (stale==8 or ii*250==10000) and which==best['step'] and v==best['metric']
                summary.append(dict(seed=seed,method=a,eval_fold=f,select=(f+2)%3,cal=(f+1)%3,selection=which,loss=v,stop=ii*250,steps=b['steps'],hash=best['sha']))
            steps+=b['steps']
            times=[float(q['ms']) for q in cv]
            prep=read(f'nn/{seed}_{a}_setup.csv')
            cost.append(dict(seed=seed,method=a,updates=b['steps'],parameters=st['params'],prep_ms=st['prep_ms'],train_process_s=tr['seconds'],loop_s=b['seconds'],
                 median_step=np.median(times),p95_step=np.percentile(times,95),peak_bytes=tr['peak_bytes'],submit_process_s=sub['seconds'],
                 submit_includes_controls=int(a=='B'),model_load_ms=sub['setup_ms'],graph_setup_ms=sum(float(q['setup_ms']) for q in prep),submit_peak=sub['peak_bytes']))
            for method in [a]+(['Mask','Shuffle'] if a=='B' else []):
                fn=f'nn/{seed}_{method}.csv';chk(fn)
                assert sub['files'][method]==sha(fn)
                u=read(fn)
                assert [(r['g'],r['row'],r['eval_fold']) for r in u]==expected
                assert all(r['method']==method and int(r['seed'])==seed and len(r['top'].split('|'))<=3 and
                    (not r['rate'] or 0<=float(r['rate'])<=.8) and 0<=float(r['score'])<=1 for r in u)
                rows.extend(u)
        path=f'nn/{seed}.csv';table(path,rows);put(path+'.sha256',sha(path).encode());combined[path]=sha(path)
    for k,v in [('selection',summary),('trace',trace),('cost',cost),('process',proc)]:table(f'release/{k}.csv',v)
    info=dict(seeds=cfg['seeds'],models=len(cost),weights=len(summary),updates=steps,draws=4*steps,logs=len(proc),cases_with_calibration=len(rows)*3,files=combined)
    dump('release/summary.json',info)
    return info
start=stamp()
try:
    import numpy as np,threadpoolctl,psutil
    def th():
        np.eye(2)@np.eye(2)
        h=threadpoolctl.threadpool_info()
        assert all(q['num_threads']==1 for q in h)
        return h
    before=th()
    ans=main()
    after=th()
    print(ans)
finally:
    if not verify:
        moment=datetime.datetime.now().strftime('%H%M%S_%f')
        table('release/events_'+moment+'.csv',ev.copy())
        dump('release/job_'+moment+'.json',dict(ok='ans' in globals(),start=start,end=stamp(),seconds=time.perf_counter()-t,cpu=platform.processor(),
            command=[sys.executable,'-I','-B',*sys.argv],script=sha(__file__),before=before,after=th(),blocked=sum(not r['allowed'] for r in ev),peak=psutil.Process().memory_info().peak_wset))
