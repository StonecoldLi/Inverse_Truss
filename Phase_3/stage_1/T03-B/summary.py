"""Only combine frozen summaries. CPU single process. No program imports from the experiment."""
from pathlib import Path
import sys,os,io,csv,hashlib,datetime,json,time,math,statistics,platform
D=Path(__file__).resolve().parent;A=D.parent/'T03-A'
assert Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sys.argv[1:] in (['create'],['verify'])
verify=sys.argv[1]=='verify';now=lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
start=time.perf_counter();events=[]
allow={'manifest.csv','preparation.csv'}
def guard(ev,a):
    if ev not in ('open','os.listdir','os.scandir','os.mkdir') or not isinstance(a[0],(os.PathLike,bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(D.parents[2]):return
    w=ev=='os.mkdir' or ev=='open' and bool(a[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    ok=(not w and p.parent==A and p.name in allow) or (p.is_relative_to(D) and (not w or (not verify and p.parent in (D,D/'logs'))))
    events.append((now(),ev,p.relative_to(D.parents[2]).as_posix(),int(w),int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(guard)
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,b):
    p=Path(p)
    if verify or p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def table(p,rows,fields=None):
    a=io.StringIO(newline='');w=csv.DictWriter(a,fields or list(rows[0]));w.writeheader();w.writerows(rows)
    put(p,a.getvalue().encode('utf-8-sig'))
def percentiles(t):
    t=sorted(t);j=.95*(len(t)-1);l=int(j)
    return [statistics.median(t),t[l]+(j-l)*(t[min(l+1,len(t)-1)]-t[l]),sum(t)]
def main():
    ev=obj('eval/checksums.json');proxy=obj('proxy/evaluation/receipt.json')
    for k,v in ev.items():assert sha(D/'eval'/k)==v,k
    for k,v in proxy['files'].items():assert sha(D/'proxy/evaluation'/(k+'.csv'))==v,k
    for k,v in obj('third/summary.json')['outputs'].items():assert sha(D/'third'/k)==v
    assert sha(A/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    pins={q['file']:q['sha256'] for q in read(A/'manifest.csv')}
    assert sha(A/'preparation.csv')==pins['preparation.csv']
    timing=read(A/'preparation.csv')
    summary=[]
    for name in ('all','train','dev'):
        for opt in ('nominal','alt_','unseen_'):
            s=[q for q in timing if q['option']==opt and (name=='all' or (int(q['g'])<25)==(name=='train'))]
            if not s:continue
            for k in ('solve_N_ms','template_ms'):
                mid,upper,total=percentiles([float(q[k]) for q in s])
                summary.append(dict(source='T03-A/preparation.csv',role=name,option=opt,part=k,graphs=len(s),median_ms=mid,p95_ms=upper,total_ms=total))
    table('preparation.csv',summary)
    core=read('eval/results.csv');external=read('proxy/evaluation/results.csv')
    keys=list(core[0])+[k for k in external[0] if k not in core[0]]
    out=[dict(branch='delta',**q) for q in core]
    for q in external:
        q.update(pool='dev',reference='nominal',n_graph=q['graphs'],candidate_recall=q['in_screen_rate'])
        out.append(dict(branch='proxy',**q))
    table('results.csv',out,['branch']+keys)
    assert all(not int(q['failed']) for q in out)
    for k in ('eval/failures.csv','proxy/evaluation/failures.csv'):assert not read(k)
    table('failures.csv',[],['branch','g','row','seed','method','pool','noise','scope','failed','reason'])
    main=[q for q in out if q['pool']=='dev' and q['noise']=='main' and q['scope']=='primary']
    assert len(main)==56 and all(int(q['n'])==int(q['health_n'])==360 for q in main)
    assert len({(q['pool'],q['method'],q['noise'],q['scope'],q['seed']) for q in out})==len(out)
    W=['branch','method','seed','n_graph','health_n','false_alarm','n','alarm','top_hit','top_after_alarm','top_hit_rate','hit','mae_hit','l1_mean','candidate_recall','refusal','failed','median_ms','p95_ms','median_prob_ms']
    table('main.csv',[{k:q.get(k,'') for k in W} for q in main])
    a=next(q for q in main if q['method']=='A0')
    for q in main:
        if q['method'] in ('D_A0','C95','C99'):
            assert all(int(q[k])==int(a[k]) for k in ('alarm','false_alarm','hit','top_hit'))
    third=read('third/cross.csv')
    pool={}
    for q in third:
        k=tuple(q[m] for m in ('method','seed','pool','noise','scope'))
        pool[k]=pool.get(k,0)+int(q['n'])
    assert sum(pool.values())==164300
    for q in out:
        if q['scope'].startswith('bias'):continue
        assert pool[tuple(q[m] for m in ('method','seed','pool','noise','scope'))]==int(q['n'])
    def crop(q,cols):return {k:q[k] for k in cols.split()}
    data=dict(summary=[crop(q,'method seed noise scope n false_alarm health_n alarm hit top_hit median_ms') for q in out if
                  q['pool']=='dev' and q['scope'] in ('primary','strong')],headline=read('eval/headline.csv'),
              curve=[crop(q,'seed arm eval_fold loss step training_loss_250 best_step') for q in read('release/trace.csv')],
              graphs=[crop(q,'method seed noise g scale family false_alarm alarm top_hit') for q in read('eval/graphs.csv')
                       if q['pool']=='dev' and q['scope']=='primary' and q['method'] in ('A0','B','Mask','Shuffle','C10','Local','NoSigma','MeanPool','Balanced')])
    template=Path('view.tpl').read_text(encoding='utf8')
    put('report.html',template.replace('__TABLES__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))).encode())
    return dict(rows=len(out),headline=len(main),third=sum(pool.values()),charts=len(data['graphs']),curve=len(data['curve']))
rec=dict(ok=False,started=now(),python=sys.version,command=[sys.executable,'-I','-B',*sys.argv],cpu=platform.processor(),compute='single Python stdlib, no numerical library')
try:
    import psutil
    rec.update(code=sha(__file__),view=sha('view.tpl'))
    res=main();rec.update(ok=True,result=res);print(res)
finally:
    rec.update(done=now(),seconds=time.perf_counter()-start,events=len(events),blocked=sum(1-r[-1] for r in events))
    if 'psutil' in globals():rec['peak']=psutil.Process().memory_info().peak_wset
    if not verify:
        stamp=datetime.datetime.now().strftime('%H%M%S_%f')
        table('logs/summary_'+stamp+'.csv',[dict(zip('time event path write allowed'.split(),r)) for r in events])
        put('logs/summary_'+stamp+'.json',json.dumps(rec,ensure_ascii=False,indent=2).encode())
    assert not rec['blocked']
