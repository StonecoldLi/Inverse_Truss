"""Strict single-case replay. Use Python -I -B replay.py replay|compare <newdir>."""
import os, sys, platform, csv, json, time, datetime, hashlib, traceback, re
from pathlib import Path
from collections import Counter
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import psutil, threadpoolctl

if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):
    raise RuntimeError('Use python -I -B with assertions')
job, name = sys.argv[1:]
assert job in ('replay','compare') and re.fullmatch(r'run[0-9]+',name)
here = Path(__file__).resolve().parent
root = here.parents[1]
work = here/name
assert not work.is_symlink() and work.resolve().parent == here
if job=='replay':work.mkdir()
assert work.is_dir() and not (work/(job+'.json')).exists()
clock = time.perf_counter
start = clock()
stamp = lambda:datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
graphs = list(map(str, range(25,55)))
allowed = {here/'plan.md',here/'replay.py',here/'gate.py',root/'manifest.csv'}
if job=='replay':
    allowed |= {here/'tests.py',root/'core.py',root/'joint.py',root/'action/engine.py',
                root/'action/run01/initial.csv',root/'action/run01/revealed.csv'}
    allowed |= {root/k/(g+'.npz') for k in ('cache','modal/data') for g in graphs}
else:
    allowed |= {root/'cases.csv',root/'action/run01/cases.csv',work/'predictions.csv',
                work/'replay.json',work/'replay_access.csv',work/'tests.csv'}
output = {work/(job+'.json'),work/(job+'_access.csv')}
output |= {work/n for n in (['predictions.csv','tests.csv'] if job=='replay' else ['differences.csv','matches.csv'])}
events = Counter()
def guard(event,args):
    if event!='open' or not isinstance(args[0], (str,bytes,os.PathLike)):return
    p = Path(os.path.abspath(os.fsdecode(args[0])))
    write = int(bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
    if not write and root.parents[2] not in p.parents:return
    ok = int(p in output if write else p in allowed|output)
    events[(p.relative_to(root).as_posix() if root in p.parents else str(p),write,ok)] += 1
    if not ok:raise PermissionError(str(p))

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def save(p,records,fields):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        w.writerows(records)
def package(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def load_code(p,env):
    exec(compile(p.read_bytes(),str(p),'exec'),env)
def packet(d,s,loads=('C06','W+X')):
    return dict(delta_mm=d.copy(),sigma_mm=s.copy(),loads=loads,valid=np.ones(d.shape,bool))

def experiments(x,modal):
    """Select one block at a time in the trusted adapter. Never pass x or modal to A0."""
    p=int(x['p']);n=len(x['nodes']);m=len(x['ids']);s=x['sigma']
    T=x['T'];y=x['delta']
    assert T.shape==(m,n,2) and y.shape==(40,n,2)
    def simple(kind,d,t,sd,**kw):
        plan=Gate(kind,m,d.shape[1],Z=t,sigma=sd,**kw)
        return plan,[packet(a,sd,plan.loads) for a in d]
    for layout,perm in [('geo',np.arange(n)),('rand',x['rand'])]:
        for frac in (1,5,10,25,50,100):
            pos=perm[:(frac*n+99)//100]
            yield layout+str(frac).zfill(2),*simple('z',y[:,pos],T[:,pos],s)
    yield 'budget12',*simple('c06',y[:,:12,:1],T[:,:12,:1],s[:1])
    yield 'budget6x2',*simple('z',y[:,:6],T[:,:6],s)
    for kind,field in [('repeat_shared','repeat'),('repeat_ind','repeat_ind')]:
        d=np.stack([y[:,:6,0],x[field][:,:6]],axis=2)
        yield kind,*simple(kind,d,T[:,:6,:1],s[:1])
    for lab in 'fix01 fix05 fix20 prop01 prop05 prop20 loadplus loadminus section support drift nominal unknown'.split():
        sd=x.get(lab+'_sd',s)
        if lab=='prop05' and (s>.01).all():
            assert np.allclose(sd,s,rtol=1.e-12,atol=0.)
            sd=s
        kind={'nominal':'nominal','unknown':'projected'}.get(lab,'z')
        kw=dict(direction=x['base']) if lab=='unknown' else {}
        yield lab,*simple(kind,x[lab],T[:,:p],sd,**kw)
    gate,obs=simple('strain',y[:,:p],T[:,:p],s,strain=x['E'])
    for o,d in zip(obs,x['strain']):
        o.update(delta_microstrain=d.copy(),valid_strain=np.ones_like(d,dtype=bool),sigma_microstrain=np.full(2,5.))
    yield 'strain',gate,obs
    assert set(modal)=={'freq_T','shape_T','freq_y','shape_y','row','valid'}
    seq={int(r):i for i,r in enumerate(modal['row'])}
    assert set(seq)==set(x['row']) and len(seq)==40
    for name in ('freq','shape','joint'):
        kw=dict(Z=T[:,:p],sigma=s) if name=='joint' else {}
        if name!='shape':kw['freq']=modal['freq_T']
        if name!='freq':kw['shape']=modal['shape_T']
        gate=Gate(name,m,p,**kw)
        sample=[]
        for k,row in enumerate(x['row']):
            j=seq[int(row)]
            o=packet(y[k,:p],s) if name=='joint' else {}
            o['valid_modes']=modal['valid'][j].copy()
            for lab in ('freq','shape'):
                if lab in kw:o[lab+'_white']=modal[lab+'_y'][j].copy()
            sample.append(o)
        yield name,gate,sample

def estimate(view,h,ids,exact=False,action=False):
    """A0 sees validated columns only, no row, graph, action or condition key."""
    if view.static:
        y,T=view.static
        a=np.einsum('ij,ij->i',T,T)
        b=T@y
    if action:
        zz=float(y@y)
        if view.extra:
            e,t=view.extra
            a,b,zz=a+t*t,b+t*e,zz+e*e
        return kernels['proj'](dict(rho=h,names=ids),(a,b,zz))[0]
    if view.modal:
        yd,td=view.modal
        u=np.einsum('ij,ij->i',td,td)
        v=td@yd
        zz=yd@yd
        if view.static:
            zz+=y@y
            d,peak=kernels['hybrid'](a,b,h,u,v)
        else:
            d=kernels['coef'](u,v,np.zeros(len(ids)))[1]
            peak=d*(v-.5*u*d)
        z=np.sqrt(zz)
        res=np.sqrt(np.maximum(0,zz-2*peak))
    else:
        z=np.linalg.norm(y)
        c,d=kernels['coef'](a,b,h)
        res=np.linalg.norm(y-T*c[:,None],axis=1) if exact else np.sqrt(np.maximum(0,z*z+c*(a*c-2*b)))
    return kernels['rank'](res,d,z,np.arange(len(ids)),ids)[0]

cols='score group_n tol_ok top amplitudes first rate candidates failed'.split()
def emit(g,row,label,v):
    if label=='unknown':v.update(rate='',amplitudes='')
    return dict(g=g,row=row,arm=label,**{k:v[k] for k in cols})

def actions(g,x,initial,revealed,tally):
    # Read only previously revealed extras. Selection itself is unchanged.
    p=int(x['p']);n=len(x['nodes']);ids=x['ids'];s=x['sigma']
    gate=Gate('z',len(ids),p,Z=x['T'][:,:p],sigma=s)
    observations={};base={}
    for r in initial:
        if r['g']!=g:continue
        row=int(r['row'])
        d=np.asarray(json.loads(r['delta']))
        assert set(r['valid'])=={'1'} and len(r['valid'])==2*p
        o=packet(d,np.array([float(r['sigma_C06']),float(r['sigma_WX'])]))
        o['valid']=np.asarray(list(r['valid'])).reshape(p,2)=='1'
        observations[row]=o
        base[row]=estimate(gate(o),x['rho'],ids,action=True)
        yield emit(g,row,'base',base[row])
    assert len(base)==40
    for r in revealed:
        if r['g']!=g:continue
        row=int(r['row']);k=int(r['index'])
        ref=base[row];trig=ref['score']>4 and ref['tol_ok']
        assert int(trig)==int(r['trigger'])
        if trig:
            isrep=r['strategy']=='repeat'
            limit=(n+4)//5 if r['permission']=='restricted' else n
            assert (0<=k<p if isrep else p<=k<limit)
            assert x['nodes'][k]==r['node']
            shared=isrep and r['permission']!='independent'
            assert int(shared)==int(r['shared'])
            o=dict(observations[row],extra_C06_mm=np.array([float(r['extra_delta'])]),valid_extra=np.array([True]))
            view=gate(o,extension=(k,x['T'][:,k,0],shared))
            pred=estimate(view,x['rho'],ids,action=True)
            tally['extra']+=1
            tally['shared']+=int(shared)
        else:
            assert k==-1 and r['extra_delta']==r['node']==''
            pred=ref
        yield emit(g,row,r['permission']+'_'+r['strategy'],pred)

def regenerate():
    global Gate,kernels
    adapter={}
    load_code(here/'gate.py',adapter)
    Gate=adapter['ObservationGate']
    tests=dict(Gate=Gate,np=np,packet=packet)
    load_code(here/'tests.py',tests)
    checks=tests['controls']()
    save(work/'tests.csv',checks,['case','type','passed'])
    kernels=dict(np=np,time=time)
    for file in ['core.py','joint.py','action/engine.py']:load_code(root/file,kernels)
    # Reuse the verified numeric kernels only, never the legacy data loaders.
    initial=list(rows(root/'action/run01/initial.csv'))
    revealed=list(rows(root/'action/run01/revealed.csv'))
    assert len(initial)==1200 and len(revealed)==10800
    tally=Counter()
    def output_rows():
        for g in graphs:
            x=package(root/f'cache/{g}.npz')
            modes=package(root/f'modal/data/{g}.npz')
            assert len(set(x['ids']))==len(x['rho']) and np.isfinite(x['rho']).all()
            assert (x['rho']>0).all() and (x['rho']<=1.0000001).all() and len(set(x['row']))==40
            for label,gate,obs in experiments(x,modes):
                assert len(obs)==40
                for row,o in zip(x['row'],obs):
                    r=estimate(gate(o),x['rho'],x['ids'],exact=label in ('geo10','fix01','prop05'))
                    yield emit(g,row,label,r)
                    tally['ordinary']+=1
            for r in actions(g,x,initial,revealed,tally):
                yield r
                tally['actions']+=1
    save(work/'predictions.csv',output_rows(),['g','row','arm']+cols)
    assert tally['ordinary']==39600 and tally['actions']==12000 and tally['extra']==8739
    return dict(controls=len(checks),**tally)

def compare():
    prev=json.loads((work/'replay.json').read_text(encoding='utf-8'))
    assert prev['ok'] and not prev['blocked']
    for p,v in prev['outputs'].items():assert digest(work/p)==v
    for p in [here/'plan.md',here/'gate.py',here/'replay.py']:
        assert prev['inputs'][p.relative_to(root).as_posix()]==digest(p)
    frozen={(r['g'],r['row'],r['arm']):r for r in rows(work/'predictions.csv')}
    assert len(frozen)==51600
    summary={};diff=[]
    for label,path in [('main','cases.csv'),('action','action/run01/cases.csv')]:
        for q in rows(root/path):
            if label=='main' and q['method']!='A0':continue
            arm=q.get('condition',q.get('arm'))
            key=q['g'],q['row'],arm
            r=frozen.pop(key)
            c=summary.setdefault(arm,dict(source=label,arm=arm,n=0,order=0,score_error=0.,amplitude_error=0.,changed=0))
            c['n']+=1
            def rates(v):
                a=v['amplitudes'].split('|') if v['amplitudes'] else []
                names=v['top'].split('|') if v['top'] else []
                assert (not a if arm=='unknown' else len(names)==len(a))
                return dict(zip(names,map(float,a)))
            u,v=rates(r),rates(q)
            delta=abs(float(r['score'])-float(q['score']))
            de=max([abs(u[k]-v[k]) for k in u.keys() & v.keys()]+[0.])
            if r['rate'] and q['rate']:de=max(de,abs(float(r['rate'])-float(q['rate'])))
            c['score_error']=max(c['score_error'],delta)
            c['amplitude_error']=max(c['amplitude_error'],de)
            c['order']+=int(r['top']!=q['top'])
            T=set(r['top'].split('|'))-{''}
            truth={q['member'],q['member2']}-{''}
            above=float(r['score'])>float(q['cut'])
            alarm=above and int(r['tol_ok']) and not int(r['failed'])
            top_hit=alarm and bool(truth) and truth<=T
            mismatch=[k for k in ['group_n','first','tol_ok','candidates','failed'] if r[k]!=q[k]]
            if T!=set(q['top'].split('|'))-{''}:mismatch.append('top')
            if delta>1.e-7+1.e-10*abs(float(q['score'])):mismatch.append('score')
            if abs(de)>1.e-8 or bool(r['rate'])!=bool(q['rate']):mismatch.append('rate')
            if tuple(map(int,(above,alarm,top_hit)))!=tuple(int(q[k]) for k in ['above','alarm','top_hit']):mismatch.append('alarm')
            if mismatch or r['top']!=q['top']:
                diff.append(dict(g=key[0],row=key[1],arm=arm,original=q['top'],new=r['top'],error='|'.join(mismatch)))
            c['changed']+=int(bool(mismatch))
    assert not frozen and len(summary)==43 and all(c['n']==1200 for c in summary.values())
    save(work/'matches.csv',summary.values(),next(iter(summary.values())).keys())
    save(work/'differences.csv',diff,['g','row','arm','original','new','error'])
    stats={k:sum(c[k] for c in summary.values()) for k in ['n','order','changed']}
    stats.update({k:max(c[k] for c in summary.values()) for k in ('score_error','amplitude_error')})
    assert not stats['changed'] and not stats['order'],stats
    return stats

def bypath(files):
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(files)}
receipt=dict(start=stamp(),command=[sys.executable,'-I','-B',*sys.argv],python=sys.version,
             cpu=platform.processor(),numpy=np.__version__,ok=False,threads_start=threadpoolctl.threadpool_info())
sys.addaudithook(guard)
try:
    assert all(i['num_threads']==1 for i in receipt['threads_start'])
    assert digest(root/'manifest.csv')=='ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf'
    pins={r['file']:r['sha256'] for r in rows(root/'manifest.csv')}
    receipt['inputs']=bypath(allowed)
    for k,v in receipt['inputs'].items():
        if not k.startswith('revision/interface/') and k!='manifest.csv':assert pins[k]==v
    receipt['result']=regenerate() if job=='replay' else compare()
    assert bypath(allowed)==receipt['inputs']
    receipt['threads_end']=threadpoolctl.threadpool_info()
    assert all(i['num_threads']==1 for i in receipt['threads_end'])
    receipt['ok']=True
except BaseException:
    receipt['error']=traceback.format_exc();raise
finally:
    eventpath=work/(job+'_access.csv')
    receiptpath=work/(job+'.json')
    receipt.update(seconds=clock()-start,peak_bytes=psutil.Process().memory_info().peak_wset,end=stamp())
    with receiptpath.open('x',encoding='utf-8') as f:
        with eventpath.open('x',encoding='utf-8-sig',newline='') as l:
            w=csv.writer(l,lineterminator='\n')
            w.writerow(['file','write','allowed','opens'])
            for k,n in sorted(events.items()):w.writerow([*k,n])
        receipt.update(blocked=sum(n for (_,_,ok),n in events.items() if not ok),
                       outputs={p.name:digest(p) for p in sorted(output) if p!=receiptpath and p.exists()})
        json.dump(receipt,f,indent=2,ensure_ascii=False)
    print(job,receipt.get('result'),round(receipt['seconds'],3),flush=True)
