"""Post-submission scoring. Commands from eval/ with python -I -B score.py test|score|verify."""
import os,sys,csv,json,math,hashlib,time,datetime,platform,traceback,types,io
from pathlib import Path
from collections import Counter,defaultdict
def need(ok,detail):
    if not ok:raise ValueError(detail)
D=Path(__file__).resolve().parent
B=D.parent;A=B.parent/'T03-A';ROOT=A.parents[2]
need(D==Path.cwd() and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize,'eval cwd, -I -B')
mode=sys.argv[1];need(mode in ('score','test','verify'),'mode')
for var in ('OMP','MKL','OPENBLAS','VECLIB_MAXIMUM','NUMEXPR','BLIS'):os.environ[var+'_NUM_THREADS']='1'
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for q in iter(lambda:f.read(1<<20),b''):h.update(q)
    return h.hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def table(data,cols=None):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=cols or list(data[0]));w.writeheader();w.writerows(data)
    return s.getvalue().encode('utf-8-sig')
def jsonb(x):return json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda y:y.tolist()).encode()
seeds=(11,29,47)
nets=('B','BX','Bplus','Mask','Shuffle','Local','NoSigma','MeanPool','Balanced')
branches=('C10','C95','C99','PairP','PairC')
fixed=('A0','A1','Simple','P10')
files={'physical/base.csv':(0,fixed)}
for sd in seeds:
    files[f'nn/{sd}.csv']=(sd,nets)
    files[f'physical/{sd}.csv']=(sd,branches)
ancillary={'split.csv','private/cases.csv','checks/offline_only.csv'}
allow={B/'interface.md',B/'plan.md',A/'manifest.csv'}|{A/k for k in ancillary}|{B/(k+s) for k in files for s in ('','.sha256')}
events=[];bound=False
def hook(event,a):
    if event not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(ROOT):return
    w=event=='os.mkdir' or event=='open' and bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=(p.is_relative_to(D) and (not w or mode!='verify')) or (
        not w and mode!='test' and p in allow and (bound or not p.is_relative_to(A)))
    events.append((now(),event,p.relative_to(ROOT).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
t0=time.perf_counter();outputs={}
meta=dict(job=mode,start=now(),ok=False,command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,cpu=platform.processor())
def pools():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    need(t and all(i['num_threads']==1 for i in t),'thread audit')
    return t
def emit(name,data):
    p=D/name
    if isinstance(data,pd.DataFrame):
        data=data.to_csv(index=False,line_terminator='\n').encode('utf-8-sig')
    if isinstance(data,list):data=table(data)
    if isinstance(data,dict):data=jsonb(data)
    if isinstance(data,str):data=data.encode('utf8')
    need(name not in outputs,'duplicate '+name)
    outputs[name]=sha(data)
    if mode=='test':return
    if mode=='verify' or p.exists():need(digest(p)==outputs[name],'output changed '+name)
    else:
        with p.open('xb') as f:f.write(data)
def check_inputs():
    global bound
    pins={}
    for filename in files:
        p=B/filename;q=B/(filename+'.sha256')
        h=q.read_text(encoding='utf-8-sig').strip()
        need(digest(p)==h,filename+' digest')
        pins[filename]=h
    meta['candidates_verified']=now();bound=True
    need(digest(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7','T03A 1.1')
    old={r['file']:r['sha256'] for r in read(A/'manifest.csv')}
    for k in sorted(ancillary):
        need(digest(A/k)==old[k],k);pins['../T03-A/'+k]=old[k]
    for k in ('plan.md','interface.md'):pins[k]=digest(B/k)
    emit('frozen.json',pins)
    return pins
def meta_cases():
    sp={r['g']:r for r in read(A/'split.csv')}
    need(len(sp)==55 and all(len({s[k] for s in sp.values()})==55 for k in ('parent','project_id','geometry_id')),'parent separation')
    off={(r['g'],int(r['row'])):r for r in read(A/'checks/offline_only.csv')}
    need(len(off)==1440,'offline rows')
    raw={};used=defaultdict(set);pairs=defaultdict(set)
    for v in read(A/'private/cases.csv'):
        g=v['g'];s=sp[g];j=int(v['row']);kind=v['kind'];pool=v['pool'];ns=v['noise']
        need((g,j) not in raw and v['unit']=='mm' and v['loads']=='C06|W+X' and
            all(v[k]==s[k] for k in ('tag','parent','fold')) and (pool=='dev')==(s['role']=='dev'),'metadata')
        d=float(v['d']);d2=float(v['d2'])
        scope='bias_'+v['effect'] if kind=='bias' else kind if kind!='single' else (
             'primary' if d in (.1,.25) else 'strong' if d in (.5,.8) else 'continuous')
        if ns!='clean':
            for z in ('baseline_id','innovation_id','group'):
                used[z,v[z]].add((pool,g,v['fold']))
        if (g,j) in off:
            o=off[g,j]
            need(o['scope']==scope and v['member']==o['member'] and ns==o['noise'] and d==float(o['d']),'offline join')
            pairs[g,v['group'],v['member'],d,v['innovation_id']].add(ns)
        raw[g,j]=dict(g=g,row=j,fold=int(v['fold']),pool=pool,noise=ns,kind=kind,scope=scope,role=v['role'],
            member=v['member'],member2=v['member2'],d=d,d2=d2,family=s['family'],scale=s['scale'],design=int(s['design']),
            stratum='S1-S3' if s['scale'] in ('S1','S2','S3') else 'S4-S5',members=int(s['members']),
            sigma_C06=.01 if ns=='fixed' else float(s['sigma_C06']),D0=float(off[g,j]['true_norm']) if (g,j) in off else None)
    need(len(raw)==6211 and len(pairs)==720 and all(w=={'main','fixed'} for w in pairs.values()),'pair coverage')
    need(all(len(v)==1 for v in used.values()),'cross-group dependence')
    return raw

def bit(x):
    need(x in ('1','0','True','False'),x)
    return int(x in ('1','True'))
def num(x):return float(x) if x!='' else None
def ids(x):return tuple(x.split('|')) if x else ()
def amps(x):
    z=tuple(map(float,ids(x)))
    need(all(0<=v<=.8 for v in z),('unbounded',x))
    return z
def cut(v):
    n=len(v);k=math.ceil(.95*(n+1));need(k<=n,n)
    return k,sorted(v)[k-1]
def case(t,r,level):
    m=r['method'];s=float(r['score']);size=int(r['group_n']);n=int(r['candidates']);ms=float(r['ms'])
    need(math.isfinite(s) and size>=0 and 0<=n<=t['members'] and math.isfinite(ms) and ms>=0,r)
    screen=ids(r['screen']);top=ids(r['top']);rates=amps(r['amplitudes'])
    first=r['first'];rate=num(r['rate']);pf=ids(r.get('pair_first',''));pr=amps(r.get('pair_rates',''))
    ambiguous_pair=(m in ('PairP','PairC') and size>1 and int(r.get('pair_group') or 0)>1 and not rates)
    need(len(top)==len(set(top))<=3 and (len(top)==len(rates) or ambiguous_pair) and len(screen)==len(set(screen)),r)
    need((n==t['members'] and not screen) or (len(screen)==n and set(top)<=set(screen)),r)
    if pf:
        need(m in ('PairC','PairP') and len(set(pf))==len(pf)==len(pr)==2 and set(pf)<=set(top)
             and not first and rate is None and size==1,r)
    elif size==1:
        need(first and top and first==top[0] and rate is not None and 0<=rate<=.8 and abs(rate-rates[0])<1e-6,r)
    else:need(not first and rate is None,r)
    tt={k:v for k,v in [(t['member'],t['d']),(t['member2'],t['d2'])] if k}
    pair=len(tt)==2;target=bool(tt)
    tol=bit(r['tol_ok']);fail=bit(r.get('failed') or '0')
    a=s>level and tol and not fail
    refuse=not fail and (size==0 or (a and (size>3 or not top)))
    one=a and not refuse and size==1 and bool(first)
    two=a and not refuse and size==1 and bool(pf)
    q=set(top) if a and not refuse else set()
    offered={first:rate} if one else dict(zip(pf,pr)) if two else {}
    loc=target and tt.keys()==offered.keys()
    hit=loc and not pair;pair_hit=loc and pair
    err=sum(abs(v-offered[k]) for k,v in tt.items())/len(tt) if loc else None
    l1=sum(abs(tt.get(k,0)-offered.get(k,0)) for k in sorted(tt.keys()|offered.keys()))
    p=num(r['prob']);lo=num(r['lo']);hi=num(r['hi'])
    if p is not None:need(0<=p<=1,r)
    if lo is not None or hi is not None:need(0<=lo<=hi<=.8+1e-6,r)
    has_interval=(m in nets or m in ('A0','P10','C10','C95','C99')) and not pair
    if has_interval and hit:need(lo is not None and hi is not None,r)
    screen_ok=not fail and (n==t['members'] or tt.keys()<=set(screen))
    if m=='B':
        order=ids(r['order50']);k10=int(r['k10'])
        need(k10<=10 and k10<=len(order)<=50,r)
        screen_ok=not fail and tt.keys()<=set(order[:k10])
    nom=ids(r.get('nom_screen',''))
    return dict(**t,seed=int(r['seed']),method=m,score=s,cut=level,group_n=size,tol_ok=tol,
        eval_fold=int(r.get('eval_fold',-1)),cal_fold=(t['fold']+1)%3 if 'fold' in t else -1,
        first=first,rate=rate,pair_first='|'.join(pf),pair_rates=r.get('pair_rates',''),
        top=r['top'],amplitudes=r['amplitudes'],candidates=n,k10=num(r.get('k10','')),
        in_screen=int(screen_ok) if target else None,raw_top=int(target and tt.keys()<=set(top)),
        raw_first=int(first==t['member'] and target and not pair),target=int(target),alarm=int(a),
        issued=int(one),pair_issued=int(two),refusal=int(refuse),failed=fail,hit=int(hit),pair_hit=int(pair_hit),
        wrong=int(target and (one or two) and not loc),top_hit=int(target and tt.keys()<=q),
        recovered=len(tt.keys()&q),extra=len(q-tt.keys()),top_n=len(q),valid=int(loc),error=err,
        err05=int(loc and err<=.05),l1=l1,prob=p,brier=(p-int(target))**2 if p is not None else None,
        lo=lo,hi=hi,covered=int(hit and lo<=t['d']<=hi) if has_interval else None,
        width=hi-lo if hit and has_interval else None,ms=ms,prob_ms=num(r.get('prob_ms','')),
        pair_count=num(r.get('pair_count','')),cap_short=num(r.get('cap_short','')),fallback=num(r.get('fallback','')),
        nom_n=num(r.get('nom_n','')),nom_recall=int(tt.keys()<=set(nom)) if target and m in ('C95','C99') else None)
def scores(raw,pins):
    controls=[];parts=[];members=[];thresholds=[];summaries=[]
    for filename,(sd,methods) in files.items():
        src=B/filename;pool=defaultdict(list);rows=[];seen=set()
        for r in read(src):
            g=r['g'];j=int(r['row']);f=int(r['eval_fold']);m=r['method']
            t=raw[g,j];fold=t['fold'];n=t['noise'];db=t['pool']
            need(m in methods and sd==int(r['seed']) and (m!='A1' or db!='dev'),(m,g,j))
            need(f in ((fold,(fold-1)%3) if t['kind']=='healthy' else (fold,)) if sd else f==-1,(m,g,j,f))
            k=(g,j,f,m)
            need(k not in seen,k);seen.add(k)
            if n=='clean':
                z=case(t,r,math.inf)
                controls.append({k:z[k] for k in ('g','row','method','seed','kind','member','d','score','group_n','tol_ok','top','first','rate','raw_top','raw_first','in_screen')})
                continue
            if db=='fit':continue
            if t['kind']=='healthy' and (not sd or f!=fold):
                need(math.isfinite(float(r['score'])) and not bit(r.get('failed') or '0'),k)
                pool[m,db,n,(fold-1)%3].append((g,j,float(r['score'])))
            if not sd or f==fold:rows.append((t,r))
        need(digest(src)==pins[filename],filename)
        for (g,j),t in raw.items():
            if t['pool']=='fit' and t['noise']!='clean':continue
            for m in methods:
                if m=='A1' and t['pool']=='dev':continue
                need((g,j,t['fold'] if sd else -1,m) in seen,('missing',filename,g,j,m))
                if sd and t['kind']=='healthy':need((g,j,(t['fold']-1)%3,m) in seen,('missing calibration',filename,g,j,m))
        threshold={}
        for (m,db,n,f),vals in sorted(pool.items()):
            groups=sorted({q[0] for q in vals});k,v=cut([x[2] for x in vals])
            need(len(vals)==(120 if db=='dev' else 36 if (f+1)%3==0 else 32),('calibration',m,db,n,f,len(vals)))
            threshold[m,db,n,f]=v
            base=dict(method=m,seed=sd,pool=db,noise=n,eval_fold=f,cal_fold=(f+1)%3)
            thresholds.append(dict(**base,selection_dev_fold=(f+2)%3 if sd else '',n=len(vals),rank=k,cut=v,
                above=sum(x[2]>v for x in vals),graphs='|'.join(groups)))
            for g,j,s in vals:members.append(dict(**base,g=g,row=j,score=s))
        z=pd.DataFrame([case(t,r,threshold[r['method'],t['pool'],t['noise'],t['fold']]) for t,r in rows])
        n_expected=sum(1100 if m=='A1' else 3500 for m in methods)
        need(len(z)==n_expected,(filename,n_expected,len(z)))
        parts.append(z);summaries.append(dict(file=filename,n=len(seen),eval_rows=len(z),cuts=len(pool)))
        del rows,seen
    emit('thresholds.csv',thresholds);emit('calibration_keys.csv',members)
    emit('controls.csv',controls);emit('denominators.csv',summaries)
    need(len(controls)==(3+14*3)*61+25,'controls')
    a=pd.concat(parts,ignore_index=True).sort_values(['seed','method','g','row'],ignore_index=True)
    need(len(a)==158600 and not a.duplicated(['seed','method','g','row']).any(),'score keys')
    need((a.err05<=a.valid).all() and (a.valid==a.hit+a.pair_hit).all(),'valid estimates')
    need(len(thresholds)==45*9+3,'calibrations')
    emit('failures.csv',a.loc[a.failed==1,['g','row','seed','method','pool','noise','scope','failed']])
    emit('cases.csv',a)
    checks=dict(cut_method='strict >',assignment='eval=f, cal=(f+1)%3, select=(f+2)%3',
       eval_methods_dev=a[a.pool=='dev'][['method','seed']].drop_duplicates().shape[0],
       eval_methods_held=a[a.pool=='held'][['method','seed']].drop_duplicates().shape[0],
       base_eval_records=int((a.seed==0).sum()),per_seed_eval_records={str(s):int((a.seed==s).sum()) for s in seeds},
       cuts=len(thresholds),calibration_rows=len(members),controls=len(controls),
       held_healthy_per_cut=sorted(set(q['n'] for q in thresholds if q['pool']=='held')),
       dev_healthy_per_cut=sorted(set(q['n'] for q in thresholds if q['pool']=='dev')))
    need(checks['eval_methods_dev']==45 and checks['eval_methods_held']==46 and len(members)==37000,'threshold population')
    emit('population.json',checks)
    meta['denominators']=dict(cases=len(a),cuts=len(thresholds),failures=int(a.failed.sum()),controls=len(controls))
    return a
def selftest():
    t=dict(g='25',row=6,member='11',member2='',d=.25,d2=0.,members=100)
    r=dict(score='5',method='B',seed='11',group_n='1',tol_ok='1',candidates='100',screen='',
        top='11|10|12',amplitudes='.24|.2|.1',first='11',rate='.24',ms='1',
        prob='.72',lo='.1',hi='.3',order50='11|10|12',k10='3')
    def check(changes,expected,truth=t,cut=4):
        z=case(truth,{**r,**changes},cut)
        for k,v in expected.items():need(z[k]==v if v is None else math.isclose(z[k],v,abs_tol=1e-9),(k,v,z))
    check({},dict(hit=1,top_hit=1,valid=1,err05=1,error=.01,l1=.01,covered=1))
    check({},dict(hit=0,top_hit=0,covered=0,l1=.25),cut=5)
    check(dict(tol_ok='0'),dict(alarm=0,top_hit=0,l1=.25))
    check(dict(failed='1'),dict(failed=1,alarm=0,top_hit=0,l1=.25))
    tied=dict(first='',rate='',group_n=2,lo='',hi='')
    check(tied,dict(hit=0,alarm=1,top_hit=1,covered=0,l1=.25))
    check(dict(tied,group_n=4,top='',amplitudes=''),dict(alarm=1,hit=0,refusal=1,top_hit=0))
    check(dict(tied,group_n=0,top='',amplitudes='',score='0',tol_ok='0'),dict(alarm=0,refusal=1,l1=.25))
    second=dict(t,member2='10',d2=.1)
    check({},dict(recovered=2,extra=1,top_hit=1,pair_hit=0,l1=.11,covered=None),second)
    both=dict(tied,method='PairC',group_n=1,pair_first='10|11',pair_rates='.12|.23',
              top='10|11',amplitudes='.12|.23',prob='')
    check(both,dict(pair_hit=1,hit=0,top_hit=1,pair_issued=1,issued=0,l1=.04,error=.02),second)
    check(dict(tied,method='PairC',amplitudes='',prob='',pair_group=2),dict(top_hit=1,pair_hit=0,l1=.35),second)
    check({},dict(top_hit=0,alarm=1,l1=.24,brier=.72**2),dict(t,member='',d=0.))
    check(dict(method='C10',candidates=3,screen='11|10|12'),dict(in_screen=0,covered=0,l1=.49),dict(t,member='9'))
    need([cut(range(n))[0] for n in (32,36,120)]==[32,36,115],'cut rank')
    for bad in (dict(score='nan'),dict(ms='-1'),dict(amplitudes='.9'),dict(top='11|11|12'),dict(candidates=3,screen='10|12|13')):
        try:case(t,dict(r,**bad),0.)
        except ValueError:continue
        raise AssertionError(bad)
    return dict(success=20,artificial=True)
try:
    import numpy as np,pandas as pd,psutil,threadpoolctl
    meta.update(numpy=np.__version__,pandas=pd.__version__,before=pools(),
        source={k:digest(D/k) for k in ('score.py','metrics.py','protocol.md')})
    exec(compile((D/'metrics.py').read_bytes(),'metrics.py','exec'),globals())
    meta['selftest']=selftest()
    if mode=='test':
        meta['source']['fixture.py']=digest(D/'fixture.py')
        exec(compile((D/'fixture.py').read_bytes(),'fixture.py','exec'),globals())
        meta['integration_test']=exercise()
    if mode!='test':
        inputs=check_inputs()
        a=scores(meta_cases(),inputs)
        print('candidate checks complete',meta['denominators'],flush=True)
        aggregate(a)
        emit('checksums.json',dict(outputs))
    meta.update(after=pools())
    need(all(e[-1] for e in events),'blocked event')
    meta.update(ok=True)
except BaseException:
    meta['exception']=traceback.format_exc()
    raise
finally:
    meta.update(finished=now(),seconds=time.perf_counter()-t0,events=len(events),blocked=sum(1-e[-1] for e in events))
    if 'psutil' in globals():meta['peak_bytes']=psutil.Process().memory_info().peak_wset
    print('evaluation',mode,meta['ok'],meta['seconds'],len(outputs),meta['blocked'])
    if mode!='verify':
        name=D/'logs'/(mode+'_'+datetime.datetime.now().strftime('%H%M%S_%f'))
        name.parent.mkdir(exist_ok=True)
        with name.with_suffix('.csv').open('xb') as f:
            f.write(table([dict(zip(('time','event','file','write','allowed'),e)) for e in events]))
        with name.with_suffix('.json').open('xb') as f:f.write(jsonb(meta))
