"""Read-only replay of the recorded T03-A 1.1 technical checks. No network training or inference."""
import sys,os,ast,csv,json,hashlib,datetime,time,math,zipfile,io,itertools,types
from pathlib import Path
from collections import Counter,defaultdict
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
O=Path(__file__).resolve().parent
S=O.parents[1]
A=S/'T03-A'
R=S/'T03-A_Review'
stamp=lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
start=time.perf_counter()
meta=dict(start=stamp(),python=sys.version,command=[sys.executable,'-I','-B',*sys.argv],completed=False)
events=[]
def hook(ev,a):
    if ev not in ('open','os.listdir','os.scandir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    path=Path(os.path.abspath(os.fsdecode(a[0])))
    if not path.is_relative_to(S.parents[1]):return
    w=ev=='open' and bool(a[2]&(os.O_CREAT|os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_TRUNC))
    ok=not w and (path.is_relative_to(A) or path in (Path(__file__),O/'results.json',
       O/'development/recorded_audit.txt',R/'recomputed_main_table.csv'))
    events.append((stamp(),ev,path.relative_to(S.parents[1]).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(path)
sys.addaudithook(hook)
for k in ('OMP','MKL','OPENBLAS','NUMEXPR','BLIS'):os.environ[k+'_NUM_THREADS']='1'
import numpy as np,threadpoolctl,psutil
def threads():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(r['num_threads']==1 for r in t)
    return dict(pools=t,process_threads=psutil.Process().num_threads())
meta.update(before=threads(),numpy=np.__version__,audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def rows(f):
    with (A/f).open(encoding='utf-8-sig',newline='') as z:yield from csv.DictReader(z)
def js(f):return json.loads((A/f).read_bytes())
def digest(f):return hashlib.sha256((A/f).read_bytes()).hexdigest()
def bundle(f,keys=None):
    with np.load(A/f,allow_pickle=False) as z:return {k:z[k] for k in keys or z.files}
def data(d,g,keys=None):return bundle(d+'/'+g+'.npz',keys)
def need(x,msg):
    if not x:raise ValueError(msg)
def fn(f,name,**env):
    # Only reviewed, side-effect-free checks. No imports, forward pass, or prediction.
    src=(A/f).read_text(encoding='utf-8-sig')
    obj=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name==name)
    ns=dict(np=np,need=need,**env)
    exec(compile(ast.Module([obj],[]),f,'exec'),ns)
    return ns[name]
def index():
    global manifest,old
    m=list(rows('manifest.csv'))
    manifest={r['file']:r['sha256'] for r in m}
    assert len(manifest)==len(m)==640
    for r in m:
        k=r['file']
        assert (A/k).resolve().is_relative_to(A) and (A/k).stat().st_size==int(r['bytes']) and digest(k)==manifest[k],k
    prev=js('revision/prior.json')
    old=prev['files']
    assert prev['sha256']==manifest[prev['archive']]
    with zipfile.ZipFile(A/prev['archive']) as z:
        assert sorted(z.namelist())==sorted(old)
        for k,h in old.items():assert hashlib.sha256(z.read(k)).hexdigest()==h,k
        source=z.read('neural.py').decode('utf-8-sig')
        assert not any(isinstance(k,ast.Subscript) and isinstance(k.slice,ast.Constant) and k.slice.value=='base'
                       for node in ast.parse(source).body if isinstance(node,ast.ClassDef) for k in ast.walk(node))
        for k in ['gradients.py','advanced.py','initial.py','neural.py']:
            import difflib
            diff=list(difflib.unified_diff(z.read(k).decode('utf-8-sig').splitlines(),(A/k).read_text(encoding='utf-8-sig').splitlines(),n=0))
            meta.setdefault("source_diffs",{})[k]=('\n'.join(line for line in diff if line.startswith('@@')))
    pins=js('pins.json')
    dp=js('delta_pins.json')
    sub=js('evaluation/submission.json')
    assert sub['inputs']==dp['raw_pin']==manifest['pins.json']
    assert len(sub['files'])==192 and len(dp['files'])==185
    for k,h in pins.items():
        dest='private/raw/'+k if k.startswith(('fit/','visible/')) else k
        assert h==manifest[dest]==old[k]
    for k,h in dp['files'].items():assert manifest[k]==h
    for k,h in sub['files'].items():assert old[k]==manifest[k]==h
    keep='nn/model.pt nn/train.csv nn/trained.json nn/inference.json nn/precheck.json nn/gradient.csv grad/directions.csv checks/draws.csv private/cases.csv evaluation/anonymous.csv evaluation/submission.json evaluation/thresholds.csv evaluation/calibration_keys.csv evaluation/paired.csv evaluation/paired_keys.csv evaluation/misses.csv evaluation/pair_joint.csv failures.csv'.split()
    for k in keep:assert old[k]==manifest[k],k
    meta['index']=dict(manifest=len(m),archive=len(old),pins=len(pins),delta_pins=len(dp['files']),predictions=len(sub['files']),unchanged=keep)
def input_audit():
    fields={'delta_mm','sigma_mm','valid'}
    check=fn('observations.py','check',FIELDS=fields)
    packet=fn('neural.py','packet',FIELDS=fields,torch=types.SimpleNamespace(float32=np.float32,bool=bool),ft=np.asarray)
    draws=list(rows('checks/draws.csv'))
    samples=[(r['step'],r['graph'],s) for r in rows('nn/train.csv') for s in r['fit_indices'].split('|')]
    assert len(samples)==len(draws)==400 and samples==[(q['step'],q['g'],q['fit_index']) for q in sorted(draws,key=lambda item:int(item['step']))]
    assert max(int(t[2]) for t in samples)==79 and min(int(t[2]) for t in samples)>=0
    by=defaultdict(list)
    for r in rows('private/cases.csv'):
        assert r['loads']=='C06|W+X'
        by[r['g']].append(r)
    tests={(r['g'],r['test']) for r in rows('revision/rejected.csv') if r['rejected']=='1'}
    fits={r['g'] for r in rows('revision/fitcheck.csv') if r['extra_rejected']=='1' and r['clean_index']=='80'}
    stats=defaultdict(Counter)
    rejected=extra=replay=0
    for g,grp in by.items():
        y=data('replay',g)
        raw=data('private/raw/visible',g)
        reg=data('registry',g,['pick','sigma'])
        p=len(reg['pick'])
        check(y,p,reg['sigma'])
        assert set(y)==fields and len(grp)==len(y['valid']) and all(int(r['row'])==i for i,r in enumerate(grp))
        assert np.array_equal(y['delta_mm'],raw['current']-raw['baseline']) and np.array_equal(y['valid'],raw['base_valid']&raw['current_valid'])
        assert np.array_equal(y['sigma_mm'],raw['sigma'])
        replay+=len(grp)
        for col in ['base','baseline','current','baseline_id','D0','i','sigma_mm','delta_mm','valid']:
            z=y.copy()
            if col not in z:z[col]=0
            else:
                z[col]=z[col].copy()
                z[col].flat[0]=dict(sigma_mm=.003,delta_mm=math.nan,valid=False)[col]
            try:check(z,p,reg['sigma'])
            except ValueError:
                tests.remove((g,col))
                rejected+=1
            else:raise AssertionError((g,col))
        for pool,noise in ([('fit','main'),('held','main')] if int(g)<25 else [('dev','main'),('dev','fixed')]):
            s=stats[pool+'_'+noise]
            ix=[i for i,r in enumerate(grp) if r['pool']==pool and r['noise']==noise and r['kind'] in ('single','healthy') and (pool=='fit' or float(r['d']) in [0,.1,.25])]
            ref=[raw['baseline'][i].tobytes() for i in ix]
            freq=Counter(ref)
            d=y['delta_mm'][ix]
            assert len(set(v.tobytes() for v in d))==len(ix)
            fp=Counter(v.tobytes() for v in d.astype('f4'))
            s['fp32_equal']+=sum(n for n in fp.values() if n>1)
            vals=(d/(np.sqrt(2)*y['sigma_mm'][ix,None,:])).reshape(len(ix),-1)
            for j,i in enumerate(ix):
                hurt=grp[i]['kind']=='single'
                s['n']+=1
                s['baseline_correct']+=int((freq[ref[j]]>1)==hurt)
                if hurt:
                    dist=((vals-vals[j])**2).sum(1)
                    dist[j]=np.inf
                    s['damage']+=1
                    s['nearest_same']+=int(grp[i]['group']==grp[ix[dist.argmin()]]['group'])
            if pool!='fit':continue
            t=data('targets',g)
            f=data('private/raw/fit',g)
            assert set(t)==set('ix i d clean_ix clean_i clean_d'.split()) and all(np.array_equal(t[k],f[k]) for k in t)
            assert list(t['ix'])==list(range(80)) and list(t['clean_ix'])==[80]
            clean=[i for i,r in enumerate(grp) if r['kind']=='clean']
            for k in raw:assert np.array_equal(f[k],raw[k][ix+clean])
            for folder,ii in [('fit_delta',ix),('clean_delta',clean)]:
                obs=data(folder,g)
                check(obs,p,reg['sigma'])
                assert set(obs)==fields and all(np.array_equal(obs[k],y[k][ii]) for k in fields)
                if folder=='fit_delta':
                    try:packet(dict(obs,base=0),[0])
                    except ValueError:
                        fits.remove(g)
                        extra+=1
                    else:raise AssertionError(g)
            for q in draws:
                if q['g']==g:
                    i=ix[int(q['fit_index'])]
                    assert q['row']==str(i) and q['kind']==grp[i]['kind'] and i not in clean
    assert not fits and not tests and rejected==495 and extra==25 and replay==6211
    meta['inputs']=dict(probes=stats,draws=len(draws),max_index=79,clean_controls=25,rejected=rejected,extra=extra,replay=replay)
def score():
    hi=math.nextafter(.8,math.inf)
    valid=fn('report.py','valid_estimate',MAX_STORED=np.float64(hi))
    tests=[(True,0.,True),(True,.8,True),(True,hi,True),(False,.8,False),
           (True,math.nextafter(hi,math.inf),False),(True,.800001,False),
           (True,-1e-12,False),(True,math.nan,False),(True,math.inf,False)]
    assert all(bool(valid(a,b))==c for a,b,c in tests)
    assert 'np.clip(c/(1+rho*c),0.,.8)' in (A/'initial.py').read_text()
    cuts={}
    for r in rows('evaluation/thresholds.csv'):
        cuts[tuple(r[k] for k in ('db','noise','method','cal_fold'))]=float(r['cut'])
    assert len(cuts)==66
    cols=['pool','noise','method','scope','reference']
    key=lambda r:tuple(r[k] for k in cols)
    ref={key(r):r for r in rows(R/'recomputed_main_table.csv')}
    assert len(ref)==138
    changed={}
    changes={(r['g'],r['row']):r for r in rows('revision/valid_changes.csv')}
    rods=set()
    counted=defaultdict(Counter)
    misses=iter(rows('evaluation/misses.csv'))
    nmiss=at_hi=0
    diffnoise=Counter()
    assert not list(rows('failures.csv'))
    with zipfile.ZipFile(A/'history/T03-A.1.zip') as z:
        for item in rows('revision/changes.csv'):
            f=item['file']
            case=f=='evaluation/cases.csv'
            prior=csv.DictReader(io.TextIOWrapper(z.open(f),encoding='utf-8-sig',newline=''))
            n=nd=0
            for a,b in itertools.zip_longest(prior,rows(f)):
                n+=1
                assert a.keys()==b.keys()
                dif={k for k in b if a[k]!=b[k]}
                assert dif<=({'valid'} if case else {'valid','valid_rate'})
                nd+=int(bool(dif))
                if not case:
                    assert int(b['err05'])<=int(b['valid'])<=int(b['hit'])
                    assert abs(float(b['valid_rate'])-int(b['valid'])/int(b['n']))<1e-14
                    if f=='results.csv':
                        r=ref.pop(key(b))
                        for k in 'alarm hit top_hit wrong valid err05 refusal failed recovered extra n health_n false_alarm valid_rate'.split():
                            assert float(b[k])==float(r[k.replace('valid','valid_tol_08')]),(k,b)
                    continue
                target=int(b['i'])>=0
                cut=0 if b['noise']=='clean' else cuts[(b['db'],b['noise'],b['method'],str((int(b['fold'])+1)%3))]
                alarm=float(b['score'])>cut and b['tol_ok']=='1'
                unique=alarm and int(b['group_n'])==1
                rate=float(b['rate'] or 'nan')
                at_hi+=int(rate==hi)
                hit=unique and target and int(b['j'])<0 and b['member']==b['first']
                ok=hit and 0<=rate<=hi
                assert hit==(b['hit']=='True') and ok==(b['valid']=='True') and (b['err05']=='True')<=ok and b['failed']=='0'
                if target and b['top_hit']=='0':
                    miss=next(misses)
                    assert all(b[k]==v for k,v in miss.items())
                    nmiss+=1
                if b['pool']=='dev' and b['scope']=='strong' and b['method']=='A0':
                    t=counted[b['noise']]
                    t.update(n=1,alarm=int(alarm),old_valid=int(hit and 0<=rate<=.8),valid=int(ok),top=int(alarm and 0<int(b['group_n'])<=3 and b['member'] in b['top'].split('|')))
                if dif:
                    assert a['valid']=='False' and ok and rate==hi and b['method']=='A0' and b['scope']=='strong' and b['pool']=='dev' and float(b['d'])==.8
                    c=changes.pop((b['g'],b['row']))
                    assert c['member']==b['member'] and float(c['raw_coefficient'])>=float(c['bound']) and c['noise']==b['noise']
                    rods.add((b['g'],b['member']))
                    diffnoise[b['noise']]+=1
            changed[f]=dict(n=n,modified=nd)
            assert (n,nd)==(int(item['rows']),int(item['rows_changed']))
    assert not changes and not ref and next(misses,None) is None and nmiss==36877
    assert len(rods)==13 and diffnoise==dict(main=5,fixed=13)
    assert [v['modified'] for v in changed.values()]==[18,2,4,16,13,6]
    for r in rows('results.csv'):
        if r['pool']=='dev' and r['method']=='A0' and r['scope']=='strong':
            s=counted[r['noise']]
            assert all(int(r[k])==s[k] for k in ['alarm','n','valid']) and int(r['top_hit'])==s['top']
    meta['score']=dict(diff=changed,affected_rods=len(rods),by_noise=diffnoise,at_adjacent=at_hi,
                       recomputed_A0_strong=counted,misses=nmiss,boundary=len(tests),old_review=138,thresholds=len(cuts))
def process():
    records={r['process']:r for r in rows('resources.csv')}
    events_by=Counter()
    incidents={r['process']:r for r in rows('checks/incidents.csv')}
    assert set(incidents)=={k for k,v in records.items() if v['ok']=='0'}
    paths={}
    for f,r in records.items():
        p=js(f)
        job=r['job']
        acc=list(rows(f[:-5]+('_events.csv' if job=='recheck' else '.csv')))
        assert len(acc)==int(r['project_events'])==p['events'] and int(r['blocked'])==p['blocked']==0
        assert all(t['allowed']=='1' for t in acc)
        assert p['ok']==(r['ok']=='1')
        if f=='checks/control_013955_148540.json':
            assert job=='recheck' and p['command']==['recheck.py'] and p['optimizer_updates']==0
        else:assert p['stage']==job
        assert abs(p['seconds']-float(r['wall_s']))<1e-8 and p['peak_bytes']==int(r['peak_bytes'])
        for moment in ('before','after'):
            assert [str(t['num_threads']) for t in p.get(moment,[])]==list(filter(None,r[moment].split('|')))
            if moment=='before' or p['ok']:assert set(r[moment].split('|'))=={'1'}
        if not p['ok']:
            q=records[incidents[f]['resolved_by']]
            assert q['job']==job and q['ok']=='1' and q['started']>r['finished']
        events_by[r['release']]+=len(acc)
        if r['release']=='1.1':
            writes=[t['path'] for t in acc if t['write']=='1']
            if job=='recheck':
                assert writes==[f[:-5]+'_matches.csv']
            else:
                assert all((A.parents[2]/t).resolve().is_relative_to(A) for t in writes)
            if job in ('fitcheck','recheck','physics'):
                keys=[t['path'].removeprefix('Phase_3/stage_1/T03-A/').split('/')[0] for t in acc]
                paths[job]=Counter(keys)
                assert not ({'private','history','fit','visible'}&set(keys))
                if job!='fitcheck':assert not ({'targets','fit_delta','clean_delta'}&set(keys))
                else:assert not ('replay' in keys)
                for k,v in p['sources'].items():
                    assert v==manifest[k] or (k=='run.py' and v==manifest['history/run_before_validation.txt'])
                if job=='physics':
                    for k,v in p['result']['sources'].items():assert manifest[k]==v
                else:
                    assert p.get('optimizer_updates',p.get('result',{}).get('optimizer_updates'))==0
                    assert p['torch_threads']==[dict(intra=1,interop=1)]*2
                    assert p['delta_bindings']==manifest['delta_pins.json']
    assert events_by=={'1.0':6744,'1.1':12591} and len(incidents)==5
    assert 'delta_inputs' not in js('nn/precheck.json') and 'delta_inputs' not in js('nn/trained.json')
    assert all(r['optimizer_steps']=='0' for r in rows('nn/S5.csv'))
    assert sum(r['passed']=='1' for r in rows('grad/directions.csv'))==2700
    assert len(list(rows('nn/gradient.csv')))==8
    meta['process']=dict(n=len(records),events=events_by,blocked=0,incidents=len(incidents),by_path=paths)
    modes=defaultdict(Counter)
    mx=0.
    for r in rows('checks/control_103514_224696_matches.csv'):
        assert int(r['fields'])==5 and float(r['max_after_original_mask_rule'])==0
        raw=float(r['raw_max'])
        assert 0<=raw<1e-5 and (r['method']=='Mask' or raw==0)
        mx=max(mx,raw)
        modes[r['method']].update(rows=int(r['rows']),graphs=1)
    assert len(modes)==5 and all(t==dict(rows=6211,graphs=55) for t in modes.values())
    physical=defaultdict(Counter)
    for r in rows('revision/physics.csv'):
        m=r['method']
        assert r['score_top_group_diff']=='0' and float(r['max_d_difference'])<=math.ulp(.8)
        vec=data('adv' if m=='a1' else m,r['g'],['d'])['d']
        assert np.isfinite(vec).all() and vec.min()>=0 and vec.max()<=math.nextafter(.8,math.inf)
        assert len(vec)==int(r['rows']) and int((vec>.8).sum())==int(r['d_values_rounded'])
        physical[m].update(rows=len(vec),clipped=int((vec>.8).sum()),graphs=1)
    meta['replay_log']=dict(modes=modes,raw_max=mx,post_rule_max=0,physical=physical)
try:
    index()
    input_audit()
    score()
    process()
    saved=json.loads((O/'results.json').read_bytes())
    assert saved['completed'] and saved['blocked']==0 and saved['audit_sha256']==hashlib.sha256((O/'development/recorded_audit.txt').read_bytes()).hexdigest()
    for section in ('source_diffs','index','inputs','score','process','replay_log'):
        assert json.loads(json.dumps(meta[section]))==saved[section],section
    meta['completed']=True
except Exception as exc:
    meta['error']=repr(exc)
    raise
finally:
    meta.update(after=threads(),finished=stamp(),elapsed_s=time.perf_counter()-start,peak_wset_B=psutil.Process().memory_info().peak_wset)
    print('independent',meta['completed'],meta['elapsed_s'],len(events),sum(1-r[-1] for r in events))
    assert all(r[-1] for r in events)



