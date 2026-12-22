"""Read only T04-B frozen evidence. Calibrate/submit/score in separate processes."""
import os, sys, io, csv, json, datetime, time, math, hashlib, traceback
from pathlib import Path
from collections import Counter,defaultdict
start=time.perf_counter()
cpu=time.process_time()
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import scipy, psutil, threadpoolctl
from scipy.special import expit, log_expit
D=Path(__file__).resolve().parent
B=D.parent.parent
assert D.name=='scale' and B.name=='T04-B'
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
job=sys.argv[1]
assert job in ['fit0','fit1','fit2','predict','score']
F=int(job[-1]) if job.startswith('fit') else -1
inputs={'split.csv','manifest.csv','model.py','freeze.json','config.json'}
if F>=0:
    inputs.update(['health%d.csv'%F,'thresholds.csv',f'routing/f{F}/health.csv',f'routing/f{(F+1)%3}/health.csv'])
elif job=='predict':
    inputs.add('oof.csv')
else:
    inputs.update(['results.csv','cases.csv'])
events=[]
stamp=datetime.datetime.now().astimezone()
def hook(event,args):
    if event!='open' or isinstance(args[0],int):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(B.parents[2]):return
    mode='w' if args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT) else 'r'
    ok=p.parent==D or (p.is_relative_to(B) and mode=='r' and p.relative_to(B).as_posix() in inputs)
    events.append([mode,os.path.relpath(p,D).replace('\\','/'),int(ok)])
    if not ok:raise PermissionError(str(p))
sys.addaudithook(hook)
sources={}
written={}
stats={}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
    b=p.read_bytes()
    h=sha(b)
    if p.parent!=D and p.name!='manifest.csv':
        assert h==manifest[p.relative_to(B).as_posix()]
    sources[os.path.relpath(p,D).replace('\\','/')]=h
    return b
def rows(p):return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'))))
def put(name,b):
    path=D/name
    if path.exists():assert path.read_bytes()==b,name
    else:
        with path.open('xb') as out:out.write(b)
    written[name]=sha(b)
def dump(name,data):
    put(name,(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def table(name,items):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(items)
    put(name,out.getvalue().encode())
def linked(name):
    d=json.loads(read(D/name))
    for k,v in d['bound'].items():assert sha(read(D/k))==v
    return d
def bind(files):
    return {name:sha(read(D/name)) for name in ['run.py','plan.md']+files}
def key(r):return r['g'],r['row'],r['condition']
def coef(r,c):return float(r['score'])-c*math.log(int(graph[r['g']]['members']))
def fn(r,score,cut,q,limit):
    x=decide(dict(r,score=score),cut,q,limit)
    # The frozen batch has no ties. Require the simpler equivalent decision too.
    assert int(r['group_n'])==1 and len(set(r['top'].split('|')))==3 and r['first']==r['top'].split('|')[0]
    assert int(r['failed'])==0 and int(r['tol_ok'])==1
    assert x['alarm']==int(score>cut) and x['refusal']==int(score>cut and q<limit)
    assert x['issued']==int(score>cut and q>=limit)
    return x
def calibrate():
    f=F
    h=rows(B/f'routing/f{f}/health.csv')
    fit=[r for r in rows(B/f'routing/f{(f+1)%3}/health.csv') if r['condition']=='geo10']
    check={key(r):r for r in rows(B/f'health{f}.csv')}
    assert len(fit)==120 and len(h)==len(check)==720
    assert set(check)==set(map(key,h))
    fit_ids=folds[str(f)]['fit']
    health_ids=folds[str(f)]['health']
    assert Counter(r['g'] for r in fit)=={g:12 for g in fit_ids}
    assert Counter((r['g'],r['condition']) for r in h)=={(g,k):12 for g in health_ids for k in conds}
    assert all(int(r['candidates'])==int(graph[r['g']]['members']) for r in fit+h)
    profile=[]
    for g in fit_ids:
        values=[r for r in fit if r['g']==g]
        profile.append(dict(fold=f,fit=(f+2)%3,g=g,m=int(graph[g]['members']),n=len(values),
                            mean_score=float(np.mean([float(r['score']) for r in values])),rows='|'.join(r['row'] for r in values)))
    x=np.log([r['m'] for r in profile])
    y=np.array([r['mean_score'] for r in profile])
    slope=float((x-x.mean())@(y-y.mean())/((x-x.mean())@(x-x.mean())))
    assert abs(slope-np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),y,rcond=None)[0][0])<1e-12
    betas=dict(base=0.,log15=1.5,fitMean=slope)
    ref={r['condition']:r for r in rows(B/'thresholds.csv') if int(r['fold'])==f}
    cuts=[]
    details=[]
    for method,c in betas.items():
        thresholds={k:sorted(coef(r,c) for r in h if r['condition']==k)[114] for k in conds}
        for k in conds:
            sub=sorted((r for r in h if r['condition']==k),key=lambda r:coef(r,c))
            if method=='base':assert float(ref[k]['cut'])==thresholds[k]==models[f]['cuts'][k]
            for j,r in enumerate(sub):
                q=float(check[key(r)]['cal_in'])
                limit=models[f]['q_cut']
                expected_q=float(expit(models[f]['q']['a']*float(r['logit_in'])+models[f]['q']['b']))
                assert q==expected_q and r['score']==check[key(r)]['score']
                adj=coef(r,c)
                same=fn(r,adj,thresholds[k],q,limit)
                no_bias=fn(r,adj,thresholds['geo10'],q,limit)
                if method=='base':
                    for pre,dec in [('',no_bias),('matched_',same)]:
                        for field,v in dec.items():assert check[key(r)][pre+field]==str(v)
                details.append(dict(fold=f,method=method,c=c,condition=k,g=r['g'],row=r['row'],rank=j+1,
                                    m=r['candidates'],score=r['score'],adjusted=adj,cal_in=q,q_cut=limit,
                                    clean_cut=no_bias['cut'],matched_cut=same['cut'],clean_alarm=no_bias['alarm'],
                                    matched_alarm=same['alarm'],clean_refusal=no_bias['refusal'],matched_refusal=same['refusal']))
            batch=details[-120:]
            assert batch[114]['adjusted']==thresholds[k]
            cuts.append(dict(fold=f,fit=(f+2)%3,health=(f+1)%3,method=method,c=c,condition=k,n=120,rank=115,
                       at_g=sub[114]['g'],at_row=sub[114]['row'],cut=thresholds[k],clean_cut=thresholds['geo10'],
                       ties=sum(r['adjusted']==thresholds[k] for r in batch),
                       **{a:sum(r[a] for r in batch) for a in ('matched_alarm','clean_alarm','matched_refusal','clean_refusal')}))
            assert cuts[-1]['matched_alarm']<=5
    files=[f'profile{f}.csv',f'cuts{f}.csv',f'health{f}.csv']
    for name,body in zip(files,[profile,cuts,details]):table(name,body)
    dump(f'fit{f}.json',dict(fold=f,betas=betas,bound=bind(files),source=dict(sources)))
    stats.update(fit=len(fit),health=len(h),slope=slope,cuts=len(cuts))
def predict():
    cuts={}
    for f in range(3):
        d=linked(f'fit{f}.json')
        assert d['fold']==f
        for r in rows(D/f'cuts{f}.csv'):
            cuts[(f,r['method'],r['condition'])]=(float(r['c']),float(r['cut']))
    assert len(cuts)==54
    raw=rows(B/'oof.csv')
    assert len(raw)==len({key(r) for r in raw})==7200
    assert not {'scope','member','d','raw_top','weak'}&set(raw[0])
    out=[]
    times=[]
    for r in raw:
        f=int(r['fold'])
        g,j,k=key(r)
        assert g in folds[str(f)]['evaluate'] and r['candidates']==graph[g]['members']
        assert r['trigger']==r['extra_reads']==r['actions']==r['failed']=='0'
        limit=float(r['q_cut'])
        assert limit==models[f]['q_cut']
        for method in methods:
            c,cut=cuts[(f,method,k)]
            start_ns=time.perf_counter_ns()
            adjusted=coef(r,c)
            q=float(r['cal_in'])
            clean=fn(r,adjusted,cuts[(f,method,'geo10')][1],q,limit)
            matched=fn(r,adjusted,cut,q,limit)
            times.append((time.perf_counter_ns()-start_ns)/1e6)
            if method=='base':
                for pre,dec in [('',clean),('matched_',matched)]:
                    assert all(r[pre+a]==str(b) for a,b in dec.items())
                continue
            out.append(dict(g=g,row=j,fold=f,condition=k,method=method,c=c,m=r['candidates'],score=r['score'],
                       adjusted=adjusted,cal_in=q,q_cut=limit,**clean,**{'matched_'+a:b for a,b in matched.items()}))
    assert len(out)==14400
    table('predictions.csv',out)
    dump('submission.json',dict(rows=len(out),bound=bind(['fit0.json','fit1.json','fit2.json','predictions.csv']),source=dict(sources)))
    stats.update(original=len(raw),new=len(out),pair_decision_median_ms=float(np.median(times)),pair_decision_p95_ms=float(np.percentile(times,95)))

status='interrupted'
methods=('base','log15','fitMean')
threads=[]
try:
    threads=threadpoolctl.threadpool_info()
    assert all(p['num_threads']==1 for p in threads)
    assert sha(read(D/'plan.md'))=='ae9e7a63533fd7bbdcdc9fb9cfef791a05ced1815ce1bb8b6c7d9f3a789a34ac'
    read(D/'run.py')
    assert sha(read(B/'manifest.csv'))=='ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c'
    manifest={r['path']:r['sha256'] for r in rows(B/'manifest.csv')}
    graph={r['g']:r for r in rows(B/'split.csv')}
    assert set(map(int,graph))==set(range(25,55)) and len({r['parent'] for r in graph.values()})==30
    cfg=json.loads(read(B/'config.json'))
    conds=cfg['conditions']
    folds=cfg['folds']
    models=json.loads(read(B/'freeze.json'))['models']
    for f in range(3):
        for a,t in [('evaluate',f),('fit',(f+2)%3),('health',(f+1)%3)]:
            assert sorted(folds[str(f)][a])==sorted(g for g,r in graph.items() if int(r['fold'])==t)
    ns={}
    exec(compile(read(B/'model.py'),'model.py','exec'),ns)
    decide=ns['decision']
    if F>=0:calibrate()
    elif job=='predict':predict()
    else:exec(compile(read(D/'report.py'),'report.py','exec'))
    status='ok'
    print(job,stats)
except BaseException:
    status=traceback.format_exc()
    raise
finally:
    log=dict(command=[sys.executable,'-I','-B']+sys.argv,started=stamp.isoformat(),status=status,
             wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_bytes=psutil.Process().memory_info().peak_wset,
             python=sys.version,numpy=np.__version__,scipy=scipy.__version__,threads=threads,
             source=sources,output=dict(written),stats=stats,blocked=sum(1-z for _,_,z in events),open_events=list(events))
    dump('log_'+stamp.strftime('%Y%m%d_%H%M%S_%f')+'_'+job+'.json',log)
