"""Regression and algebra checks for the S2-02 handoff. No new fit, simulation or decision."""
import sys,os,hashlib,importlib.util,csv,json,math,time,datetime,io
from pathlib import Path
from collections import defaultdict,Counter
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np,scipy,psutil,threadpoolctl
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
W=Path(__file__).resolve().parent
B=W.parent/'work'
U=W.parent/'work_v1_0_1'
R=W.parents[3]
stamp=lambda:datetime.datetime.now().astimezone().isoformat()
key=lambda p:p.relative_to(R).as_posix()
peak=lambda:psutil.Process().memory_info().peak_wset/2**20
t0,begin=time.perf_counter(),stamp()
np.eye(2)@np.eye(2)
before=threadpoolctl.threadpool_info()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(name,data):
    with (W/name).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def get(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
inputs={}
def pin(p,h=None):
    assert p.resolve()==p
    inputs[p]=sha(p)
    assert h is None or h==inputs[p],p
    return p
def catalog(folder,h):
    return {r['file']:r['sha256'] for r in rows(pin(folder/'manifest.csv',h))}
frozen=catalog(B,'28c3bc4e68018c1032ea3505618fe3907c0116185e284984954c9b120df4b4b8')
addon=catalog(U,'cee9101818c46261656d9236bdcba0cea04e8de6a75410237a2664e4ec51950f')
def src(name):return pin(B/name,frozen[name])
def prev(name):return pin(U/name,addon[name])
pin(W.parent/'key/decision.md','5f72adc9070f03639b69c1525866c90a401922516b69372728c129bd2d143a25')
pin(W/'plan.md')
pin(W/'check.py')
for f in ('plan.md','rules.json','README.md'):src(f)
for f in ('README.md','reproduction.md'):prev(f)
get('threshold',pin(W.parents[1]/'S2-01/work/threshold.py','fad54f4a99dc26d1f28e18fce3f564529a8364bb5cd6fe55c3c91d7a189f01a3'))
core=get('core',src('core.py'))
prior=get('before_patch',prev('baseline_check.py'))
new=get('after_patch',pin(W/'baseline_check.py'))
def malformed(row):
    for k in ('loads','channels'):
        q=row[k]
        for name,entry in [('scalar_array',np.array(q[0])),('singleton',np.array([q[0]])),
                           ('multi',np.array([q[0],q[1]])),('nested_list',[q[0]]),('nested_none',None)]:
            yield k,name,dict(row,**{k:(entry,)+q[1:]})
        yield k,'reverse',dict(row,**{k:q[::-1]})
def regress():
    cases=[]
    invalid=[]
    config_checks=0
    timings=[]
    for g in [35]+[i for i in range(25,55) if i!=35]:
        with np.load(src(f'nominal/g{g}.npz'),allow_pickle=False) as f:
            spec=json.loads(str(f['metadata']))['joint']
            for k in ('channels','ids','loads'):spec[k]=tuple(spec[k])
            for k in ('T','directions','rho','cov'):spec[k]=f['joint'+k]
            sigma=np.sqrt(f['nominalcov'].diagonal()[:2])
        m=core.model(spec,'joint',())
        oldfn=prior.prepare(m,sigma)
        fn=new.prepare(m,sigma)
        q=m['q']
        p=q//2
        meta={k:m[k] for k in ('model_id','support','loads','channels','reference')}
        meta['valid']=np.ones(q,bool)
        with np.load(src(f'observations/g{g}.npz'),allow_pickle=False) as f:
            mu=spec['directions'].sum(axis=1)
            clean=f['z0']-mu
            uniform=f['z0_bias']-mu
        spatial=np.sign(p-1-2*np.arange(p))
        spatial=((spatial/np.sqrt((spatial*spatial).mean()))[:,None]*np.array([2.,-2.])*sigma).ravel()
        for k,name,bad in malformed(dict(meta,baseline=clean[0])):
            try:previous='accepted' if oldfn(bad)['valid'] else 'rejected'
            except (ValueError,TypeError) as exc:previous=type(exc).__name__
            d=fn(bad)
            assert (not d['valid'] and d['flag'] is None and d['stat'] is None and d['error']==k.upper())
            config_check='upstream_channel_binding'
            # A trusted model can declare a different channel order. Only a mismatch
            # in the observation is decidable here without an external registry.
            if (k,name)!=('channels','reverse'):
                try:new.prepare(dict(m,**{k:bad[k]}),sigma)
                except ValueError:
                    config_checks+=1
                    config_check='rejected'
                else:raise AssertionError(('bad binding',g,k,name))
            invalid.append(dict(g=g,field=k,variant=name,old=previous,patched='rejected',error=d['error'],config=config_check))
        for scenario,a in [('clean',clean),('uniform',uniform),('spatial',clean+spatial)]:
            assert a.shape==(174,q)
            for j,x in enumerate(a):
                inp=dict(meta,baseline=x)
                old=oldfn(inp)
                t=time.perf_counter_ns()
                d=fn(inp)
                timings.append((time.perf_counter_ns()-t)/1e6)
                assert old==d and d['valid']
                cases.append((g,j,scenario,d))
        assert peak()<1024 and time.perf_counter()-t0<120
        if g==35:
            print('g35 pilot',len(cases),len(invalid),flush=True)
            assert (time.perf_counter()-t0)*30<120
    # The archived results are opened only after all single-case calls finish.
    target={(int(r['g']),int(r['j'])):r for r in rows(prev('diagnostic.csv'))}
    assert len(target)==5220 and len(cases)==15660 and len(invalid)==360
    counts=Counter()
    for g,j,s,r in cases:
        a=target[g,j]
        assert r['df']==int(a['df']) and r['cut']==float(a['cut']) and r['stat']==float(a[s])
        assert r['flag']==(float(a[s])>float(a['cut']))
        counts[s]+=int(r['flag'])
    emit('metadata_tests.csv',invalid)
    assert config_checks==330
    return dict(cases=len(cases),differences=0,flags=counts,malformed=len(invalid),malformed_config=config_checks,
                original=Counter(a['old'] for a in invalid),new_invalid_accepted=0,median_ms=np.median(timings),p95_ms=np.quantile(timings,.95))
def loss_bounds():
    # Use frozen aggregates, then cross-check by summing the original scored rows.
    grades={(r['method'],float(r['d'])):r for r in rows(src('headline.csv')) if r['branch']=='mix' and r['scope']=='grade'}
    loss={(r['method'],r['scope']):r for r in rows(src('loss_breakdown.csv')) if r['branch']=='mix'}
    cases=defaultdict(list)
    for r in rows(src('scored.csv')):
        if r['branch']=='mix' and r['scope']=='single':
            cases[r['method'],float(r['d'])].append(r)
    answer=[]
    for scope,levels in [('primary',[10,25]),('off_grid',[15,20,35]),('strong',[50,80])]:
        for m,lo,hi in [('A0',0,80),('Class2',10,25),('Class4',10,80)]:
            l=loss[m,scope]
            a=[v for d in levels for v in cases[m,d/100]]
            n=len(a)
            wrong=int(l['wrong_first'])
            good=int(l['correct'])
            assert n==540*len(levels)==int(l['n'])
            assert len({(v['g'],v['j']) for v in a})==n and len({v['g'] for v in a})==30
            assert sum(int(v['unique_hit']) for v in a)==good
            assert sum(int(v['published']) for v in a)==good+wrong
            assert min(levels)>=lo
            counts={d:int(grades[m,d/100]['unique_hit']) for d in levels}
            max_save=sum(min(d,hi)*k for d,k in counts.items())/100
            total_d=sum(d*k for d,k in counts.items())/100
            zero=math.fsum(float(r['zero_l1']) for r in a)/n
            check=math.fsum((lo/100 if not int(r['unique_hit']) else -min(float(r['d']),hi/100))
                            for r in a if int(r['published']))
            delta=wrong*lo/100-max_save
            assert abs(check-delta)<1e-10
            actual=math.fsum(float(r['l1']) for r in a)/n
            penalty=float(l['added_wrong'])
            assert abs(actual-zero-float(l['delta_vs_zero']))<1e-12 and actual>=zero+delta/n-1e-12
            answer.append(dict(scope=scope,method=m,n=n,correct=good,wrong=wrong,unpublished=n-good-wrong,
                               low=lo/100,high=hi/100,max_saved_correct=max_save,min_wrong_cost=wrong*lo/100,
                               best_delta_sum=round(delta,10),floor_l1=zero+delta/n,zero_l1=zero,observed_l1=actual,
                               correct_truth_sum=total_d,current_wrong_cost=penalty,
                               perfect_correct_same_wrong_l1=zero+(penalty-total_d)/n,
                               necessary_mean_wrong_below_for_strict_gain=total_d/wrong))
    emit('loss_bounds.csv',answer)
    return len(answer)
out=regress()
out['bounds_rows']=loss_bounds()
after=threadpoolctl.threadpool_info()
assert all(r['num_threads']==1 for r in before+after)
assert all(sha(p)==h for p,h in inputs.items())
emit('inputs.csv',[dict(path=key(p),sha256=h) for p,h in sorted(inputs.items())])
out.update(start=begin,end=stamp(),seconds=time.perf_counter()-t0,peak_MiB=peak(),python=sys.version,numpy=np.__version__,
           scipy=scipy.__version__,threads_before=before,threads_after=after,version=new.VERSION,
           files={k:sha(W/k) for k in ('inputs.csv','metadata_tests.csv','loss_bounds.csv')})
assert out['seconds']<120 and out['peak_MiB']<1024 and sum(p.stat().st_size for p in W.iterdir())<50*2**20
with (W/'receipt.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(out['original'],out['flags'],out['seconds'],out['peak_MiB'])
