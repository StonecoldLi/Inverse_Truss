"""Offline only. Recompute diagnostic statistics, never fit, rescore or export features."""
from pathlib import Path
import sys,os,csv,json,time,datetime,hashlib,io,traceback
from collections import defaultdict
D=Path(__file__).resolve().parent
T=D.parent/'T03-A';ROOT=D.parents[2];R=D/'diagnostics'
assert Path.cwd()==D and sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sys.argv[1:] in (['create'],['verify'])
verify=sys.argv[1]=='verify'
for key in ('OMP','OPENBLAS','MKL','NUMEXPR','BLIS'):os.environ[key+'_NUM_THREADS']='1'
sys.path.insert(0,str(D))
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
refs={'split.csv','private/cases.csv','evaluation/cases.csv','checks/offline_only.csv','results.csv'}
refs|={f'replay/{i:02}.npz' for i in range(55)}
refs|={f'registry/{i}.npz' for i in range(25,55)}
whitelist={T/n for n in refs|{'manifest.csv'}}
events=[]
def hook(ev,a):
    if ev not in ('open','os.scandir','os.listdir','os.mkdir') or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if not p.is_relative_to(ROOT):return
    w=ev=='os.mkdir' or ev=='open' and bool(a[2]&(os.O_CREAT|os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_APPEND))
    ok=(not w and (p in whitelist or p==D or p in (D/'compare.py',D/'sensitivity.py') or p.parent==R)
        or not verify and (p==R or p.parent in (R,D/'logs')))
    events.append(dict(time=now(),event=ev,path=p.relative_to(ROOT).as_posix(),write=int(w),allowed=int(ok)))
    if not ok:raise PermissionError(p)
sys.addaudithook(hook)
start=time.perf_counter()
meta=dict(start=now(),ok=False,command=[sys.executable,'-I','-B',*sys.argv],python=sys.version)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):
    with (T/name).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def output(p,data):
    if verify or p.exists():assert p.read_bytes()==data,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(data)
def table(path,rows):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,list(rows[0]));w.writeheader();w.writerows(rows)
    output(path,b.getvalue().encode('utf-8-sig'))
def dump(path,res):output(path,json.dumps(res,indent=2,allow_nan=False,default=lambda v:v.tolist()).encode('utf-8'))
def threads():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(r['num_threads']==1 for r in t)
    return t
def key(q):return (q['g'],q['row'])
def pair(q):return tuple(q[k] for k in ('g','group','member','d','innovation_id'))
def alarm(q):return int(q['alarm']=='True')
def top(q):return int(q['top_hit'])
def main():
    assert sha(T/'manifest.csv')=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    pins={q['file']:q['sha256'] for q in read('manifest.csv')}
    assert len(pins)==640
    for f in sorted(refs):assert sha(T/f)==pins[f],f
    groups=defaultdict(list)
    for q in read('private/cases.csv'):groups[q['g']].append(q)
    raw={key(q):q for v in groups.values() for q in v};assert len(raw)==6211
    off={key(q):q for q in read('checks/offline_only.csv') if q['scope']=='primary'}
    assert len(off)==720
    methods=('A0','B','C10')
    scores={}
    for q in read('evaluation/cases.csv'):
        if (q['pool']=='dev' and q['scope'] in ('primary','healthy') and q['method'] in methods or
            q['pool']=='held' and q['method'] in ('A0','A1') and q['kind']=='bias'):
            assert all(q[k]==v for k,v in raw[key(q)].items()),key(q)
            kk=key(q)+(q['method'],)
            assert kk not in scores and q['alarm'] in ('True','False') and top(q)<=alarm(q)
            scores[kk]=q
    assert len(scores)==1440*3+450*2,len(scores)
    def sc(q,m):return scores[key(q)+(m,)]
    def signal(q):return float(off[key(q)]['true_norm'])
    pairs=[];quant=[];bias=[];graphs=[]
    for split in read('split.csv'):
        g=split['g'];items=groups[g]
        with np.load(T/f'replay/{g}.npz',allow_pickle=False) as z:
            assert set(z)=={'valid','sigma_mm','delta_mm'} and z['valid'].all()
            delta=z['delta_mm'];sigma=z['sigma_mm']
        def diff(q):return delta[int(q['row'])]
        def sig(q):return sigma[int(q['row'])]
        def eps(q):
            e=np.random.default_rng([11,int(g),int(q['stream'])]).standard_normal((2,*diff(q).shape))
            assert hashlib.sha256(e.tobytes()).hexdigest()==q['innovation_id']
            return e
        if split['role']=='train':
            held=[q for q in items if q['pool']=='held']
            orig={(q['group'],q['member'],q['d']):q for q in held if q['kind'] in ('single','healthy')}
            for q in held:
                if q['kind']!='bias':continue
                base=orig[q['group'],q['member'],q['d']]
                assert all(base[k]==q[k] for k in ('baseline_id','innovation_id','source')) and np.array_equal(sig(q),sig(base))
                err=diff(q)-diff(base)
                e=eps(base);pure=diff(base)-sig(base)*(e[1]-e[0])
                m=norm(pure/(np.sqrt(2)*sig(q)));v=norm(err/(np.sqrt(2)*sig(q)))
                if not q['member']:assert m<1e-8
                bias.append(dict(g=g,row=q['row'],original=base['row'],member=q['member'],d=q['d'],effect=q['effect'],
                    nominal_D0=m,change_norm=v,change_mm=norm(err),larger=int(v>m),**{
                    method+'_'+label:fn(sc(q,method)) for method in ('A0','A1') for label,fn in [('alarm',alarm),('top',top)]}))
            continue
        with np.load(T/f'registry/{g}.npz',allow_pickle=False) as z:
            x={k:z[k] for k in 'xyz_m connectivity length_m area_m2 E_Pa member_ids force free fixed pick'.split()}
            base=z['base']
        pick=x['pick']*3+2
        def solve(m,d):return direct(x,m,d)[0][pick]*1000.
        h=solve('',0.)
        assert np.array_equal(h,base)
        rows=[q for q in items if key(q) in off]
        u={pair(q):q for q in rows if q['noise']=='main'}
        f={pair(q):q for q in rows if q['noise']=='fixed'}
        assert set(u)==set(f) and len(u)==12 and len(rows)==24
        temp=[]
        for k,a in u.items():
            b=f[k];y=solve(a['member'],float(a['d']))
            assert a['loads']==b['loads']=='C06|W+X' and np.all(sig(b)==.01)
            for q in (a,b):
                e=eps(q);s=sig(q)
                assert np.array_equal(diff(q),(y+s*e[1])-(h+s*e[0]))
                assert abs(norm((y-h)/(np.sqrt(2)*s))-signal(q))<1e-5
            same=int(np.array_equal(sig(a),sig(b)))
            if same:assert np.array_equal(diff(a),diff(b))
            r=dict(g=g,tag=a['tag'],member=a['member'],d=a['d'],main_row=a['row'],fixed_row=b['row'],
                same_sigma=same,D0_main=signal(a),D0_fixed=signal(b),**{
                m+'_'+q['noise']+'_'+label:fn(sc(q,m)) for m in methods for q in (a,b) for label,fn in [('alarm',alarm),('top',top)]})
            r['A0_change']=r['A0_fixed_top']-r['A0_main_top'];temp.append(r)
            # Round absolute C06 displacement BEFORE subtraction. No perturbation, no W+X rounding.
            bb=h[:,0];yy=y[:,0];true=yy-bb
            for step in (.1,.01,.001):
                rounded=step*(np.rint(yy/step)-np.rint(bb/step))
                signal_mm=norm(true);error_mm=norm(rounded-true)
                boundary=step*np.min(abs((np.r_[yy,bb]/step)%1-.5))
                quant.append(dict(g=g,row=a['row'],member=a['member'],d=a['d'],step_mm=step,points=len(bb),
                    true_mm=signal_mm,rounded_mm=norm(rounded),error_mm=error_mm,near_zero=int(signal_mm<=1.e-8),
                    zero=int(not rounded.any()),error_gte_signal=int(error_mm>=signal_mm),round_boundary_mm=boundary))
        graphs.append(dict(g=g,tag=a['tag'],n=len(temp),low=sum(t['D0_main']<=1 for t in temp),
            **{k:sum(t[k] for t in temp) for k in r if k.endswith(('_alarm','_top'))}))
        pairs.extend(temp)
    assert (len(pairs),len(graphs),len(bias),len(quant))==(360,30,450,1080)
    by_noise=[];summary={};by_bias=[]
    for m in methods:
        for subset,noise,pp in [('low','main',[t for t in pairs if t['D0_main']<=1]),
            ('above_1','main',[t for t in pairs if t['D0_main']>1]),('all','main',pairs),('all','fixed',pairs)]:
            a,t=[sum(q[m+'_'+noise+'_'+k] for q in pp) for k in ('alarm','top')]
            h=[q for q in scores.values() if q['pool']=='dev' and q['kind']=='healthy' and q['method']==m and q['noise']==noise]
            assert len(h)==360
            by_noise.append(dict(method=m,noise=noise,subset=subset,n=len(pp),alarm=a,top=t,health_n=len(h) if subset=='all' else '',
                                 false_alarm=sum(map(alarm,h)) if subset=='all' else ''))
    for mode in ('load','drift','support'):
        for state in ('healthy','single'):
            w=[q for q in bias if q['effect']==mode and bool(q['member'])==(state=='single')]
            assert len(w)==(50 if state=='healthy' else 100)
            by_bias.append(dict(effect=mode,kind=state,n=len(w),median_change=np.median([q['change_norm'] for q in w]),
               median_D0=np.median([q['nominal_D0'] for q in w]) if state=='single' else '',
               larger=sum(q['larger'] for q in w) if state=='single' else '',
               **{k:sum(q[k] for q in w) for k in w[0] if k.endswith(('_alarm','_top'))}))
    for q in read('results.csv'):
        if q['pool']=='dev' and q['scope']=='primary' and q['method'] in methods:
            t,=[r for r in by_noise if r['method']==q['method'] and r['noise']==q['noise'] and r['subset']=='all']
            assert all(t[k]==int(q[label]) for k,label in [('alarm','alarm'),('top','top_hit'),('false_alarm','false_alarm')])
        if q['pool']=='held' and q['scope'].startswith('bias_') and q['method'] in ('A0','A1'):
            h,d=[r for r in by_bias if q['scope']=='bias_'+r['effect']]
            m=q['method']
            assert h[m+'_alarm']==int(q['false_alarm']) and d[m+'_top']==int(q['top_hit']) and d[m+'_alarm']==int(q['alarm'])
    qr=[]
    for step in (.1,.01,.001):
        w=[q for q in quant if q['step_mm']==step];active=[q for q in w if not q['near_zero']]
        qr.append(dict(step_mm=step,n=len(w),nonzero=len(active),original_near_zero=len(w)-len(active),
            zero_all=sum(q['zero'] for q in w),lost=sum(q['zero'] for q in active),
            error_gte_signal=sum(q['error_gte_signal'] for q in active),median_signal_mm=np.median([q['true_mm'] for q in w]),
            min_round_boundary_mm=min(q['round_boundary_mm'] for q in w)))
    summary=dict(pairs=len(pairs),same_sigma=sum(t['same_sigma'] for t in pairs),low=sum(t['D0_main']<=1 for t in pairs),
        A0_gain=sum(t['A0_change']==1 for t in pairs),A0_lost=sum(t['A0_change']==-1 for t in pairs),
        A0_gain_low=sum(t['D0_main']<=1 and t['A0_change']==1 for t in pairs),A0_gain_same=sum(t['same_sigma'] and t['A0_change']==1 for t in pairs),
        B_alarm_graphs=[t['g'] for t in graphs if t['B_main_alarm']],D0_median=np.median([t['D0_main'] for t in pairs]),
        bias=len(bias),direct_replayed=2*len(pairs),source_count=len(refs))
    for name,v in [('paired',pairs),('per_graph',graphs),('by_noise',by_noise),('bias',bias),('by_bias',by_bias),('quantized',quant),('by_step',qr)]:
        table(R/(name+'.csv'),v)
    dump(R/'summary.json',summary)
    return summary

try:
    import numpy as np,scipy,threadpoolctl,psutil
    from numpy.linalg import norm
    import types
    formulas=types.ModuleType('compare')
    exec(compile((D/'compare.py').read_bytes(),str(D/'compare.py'),'exec'),formulas.__dict__)
    direct=formulas.direct
    meta.update(numpy=np.__version__,scipy=scipy.__version__,code=sha(D/'sensitivity.py'),direct=sha(D/'compare.py'),before=threads())
    meta.update(summary=main(),after=threads())
    assert all(e['allowed'] for e in events)
    meta['ok']=True
except BaseException:
    meta['error']=traceback.format_exc()
    raise
finally:
    meta.update(elapsed=time.perf_counter()-start,end=now(),blocked=sum(not q['allowed'] for q in events),events=len(events))
    if 'psutil' in globals():meta['peak_bytes']=psutil.Process().memory_info().peak_wset
    print(meta['ok'],meta['elapsed'],meta['blocked'],meta.get('summary'))
    if not verify:
        stamp=datetime.datetime.now().strftime('%H%M%S_%f')
        table(D/'logs'/('diagnostic_'+stamp+'.csv'),list(events))
        dump(D/'logs'/('diagnostic_'+stamp+'.json'),meta)
