"""Regression examples for the unchanged, separately versioned empty-set compatibility entry.
The certified replay never imports this program or the compatibility entry.
"""
import os,sys,time,csv,io,json,datetime,traceback,hashlib,importlib.util
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np,scipy,threadpoolctl,psutil
from scipy.special import log_expit,expit
R=Path(__file__).resolve().parent
B=R.parent
S=B.parent
P=S.parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and R.name=='K4b' and B.name=='T04-B'
tag=datetime.datetime.now().astimezone()
log=R/'logs'/tag.strftime('%Y%m%d_%H%M%S_%f_boundary')
log.mkdir(parents=True,exist_ok=False)
start=time.perf_counter()
events=[]
allow={R/'boundary.py',R/'fold_binding.csv',R/'pins.json',B/'manifest.csv'}
old=['raw/physics.py','raw/physics_compat.py','raw/submitted.json','model.py','freeze.json','oof.csv','split.csv']
allow.update(B/n for n in old)
targets={R/'boundary.csv',R/'compatibility.json'}
def rel(p):return os.path.relpath(p,R).replace('\\','/')
def watch(e,a):
    if e!='open' or not isinstance(a[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if P.parent not in p.parents:return
    w=bool(a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=log in p.parents or p in targets or (not w and p in allow)
    events.append(dict(file=rel(p),mode='w' if w else 'r',allowed=ok))
    if not ok:raise PermissionError(rel(p))
sys.addaudithook(watch)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def obj(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,b):
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as h:h.write(b)
def save(p,x):put(p,(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
def table(p,a):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(a[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(a)
    put(p,s.getvalue().encode())
def load(p):
    spec=importlib.util.spec_from_file_location(p.stem,p)
    z=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(z)
    return z
def route(r,split,models):
    # Internal verification of historical graph assignments only.
    if r['g'] not in split:raise ValueError('unregistered graph')
    s=split[r['g']]
    if r['eval_fold']!=s['fold'] or r['inputs_sha']!=s['inputs_sha'] or r['parent']!=s['parent']:raise ValueError('identity or fold')
    i=int(s['fold'])
    m=models[i]
    if m['fold']!=i or m['q_cut']!=float(r['q_cut']) or m['cuts']['geo10']!=float(r['score_cut']):raise ValueError('threshold')
    if r['model_sha256']!=fr['sha256'][f'fold{i}.json']:raise ValueError('model')
    return m
def run(model,W,h,ids,sig,loc,y):
    solver=model.Fitted(env,W,h,ids,sig,loc,True)
    packet=dict(delta_mm=y,valid=np.ones(y.shape,bool),loads=('C06','W+X'),sigma_mm=sig.copy())
    r=solver(packet,coordinates=loc,units='mm',axis='Z')
    return {k:str(v) for k,v in r.items() if k not in ('ms','prob_ms')}
def decide(r,m):
    return api['predict_one'](api['features'](r),m,m['cuts']['geo10'])
def record(name,r,z,old):
    records.append(dict(case=name,n=r['candidates'],first_group=r['group_n'],top=r['top'],first=r['first'],
         predicted_q=z['cal_in'],low=z['low'],alarm=z['alarm'],refusal=z['refusal'],
         emit=z['emit'],issued=z['issued'],original=old))
def real():
    pred=[r for r in read(B/'oof.csv') if r['condition']=='geo10']
    assert len(pred)==1200
    for g in sorted(split):
        # One deterministic historical input per graph. No outcome labels read.
        r=min((a for a in pred if a['g']==g),key=lambda a:int(a['row']))
        m=route(bind[g],split,fr['models'])
        j=int(r['row'])
        with np.load(S/f'T03-A/registry/{g}.npz',allow_pickle=False) as x,np.load(S/f'T03-A/replay/{g}.npz',allow_pickle=False) as o:
            assert set(o.files)=={'valid','sigma_mm','delta_mm'} and o['valid'][j].all() and np.array_equal(x['sigma'],o['sigma_mm'][j])
            v=(x['T'],x['rho'],x['member_ids'],x['sigma'],x['xyz_m'][x['pick']],o['delta_mm'][j].copy())
        a=run(frozen,*v)
        b=run(compat,*v)
        assert a==b and all(r[k]==vv for k,vv in a.items()),(g,j)
        z=decide(b,m)
        assert all(str(v)==r[k] for k,v in z.items())
        record('geo10/'+g+'/'+str(j),b,z,'identical')
def synthetic():
    # Deliberately synthetic whitened vectors. No physical prevalence or performance inference.
    sigma=np.ones(2)
    loc=np.array([[0.,0.,0.]])
    examples=[
        ('four_way_tie',[(10,0)]*4+[(8,2)],(6,0),4,0,(1,1,0,0)),
        ('three_way_full',[(10,0)]*3,(6,0),3,3,(1,0,1,0)),
        ('two_way_top',[(10,0)]*2+[(8,1),(5,2),(5,3)],(6,0),2,3,(1,0,1,0)),
        ('tie_at_third',[(10,0),(10,1),(10,2),(10,-2),(5,4)],(6,0),1,2,(1,0,1,1)),
        ('zero_difference',[(10,0),(10,1),(10,2),(10,-2),(5,4)],(0,0),5,0,(0,0,0,0)),
        ('narrow_leaders',[(1.e6,0),(1.e6,1.e4),(1.e6,2.e4),(10,1),(9,2),(8,3)],(6,0),1,3,(1,1,0,0))]
    for name,tpl,data,n_first,n_list,expected in examples:
        n=len(tpl)
        ids=np.array([str(i+1) for i in range(n)])
        W=np.sqrt(2.)*np.array(tpl,dtype=float)[:,None,:]
        y=np.sqrt(2.)*np.array([data],dtype=float)
        v=(W,np.full(n,.15),ids,sigma,loc,y)
        b=run(compat,*v)
        try:a=run(frozen,*v)
        except ValueError as exc:
            assert n_list in (0,n) and 'zero-size array' in str(exc)
            old='empty_partition_ValueError'
        else:
            assert a==b
            old='identical'
        assert int(b['group_n'])==n_first and (len(b['top'].split('|')) if b['top'] else 0)==n_list
        for f,m in enumerate(fr['models']):
            z=decide(b,m)
            assert tuple(z[k] for k in ('alarm','refusal','emit','issued'))==expected,(name,f,z)
            if n_list==0:assert z['raw_in']==z['cal_in']==0
            if n_list==n:assert z['raw_in']==z['cal_in']==1
            if name=='narrow_leaders':assert z['low'] and not z['structural']
            record(name+'/f'+str(f),b,z,old)
def checks():
    traps=[]
    for g,r in bind.items():
        m=route(r,split,fr['models'])
        for k,new in [('g','unregistered'),('parent','changed'),('inputs_sha','changed'),('eval_fold',str((int(r['eval_fold'])+1)%3)),
                      ('model_sha256','changed'),('q_cut',str(round(m['q_cut'],8))),('score_cut',str(round(m['cuts']['geo10'],8)))]:
            try:route(dict(r,**{k:new}),split,fr['models'])
            except ValueError:traps.append((g,k))
            else:raise AssertionError((g,k))
    assert len(traps)==210
    equality=0
    for m in fr['models']:
        cut=m['cuts']['geo10']
        lim=m['q_cut']
        t=dict(score=cut,failed=0,group_n=1,top='1|2|3',first='1',tol_ok=1)
        for score,q,expect in [(cut,lim,(0,0,0)),(np.nextafter(cut,np.inf),lim,(1,0,1)),
                (np.nextafter(cut,np.inf),np.nextafter(lim,0.),(1,1,0))]:
            z=api['decision'](dict(t,score=score),cut,q,lim)
            assert (z['alarm'],z['refusal'],z['issued'])==expect
            equality+=1
    return len(traps),equality
records=[]
error=None
try:
    assert sha(B/'manifest.csv')=='ff32ab5105fcecef46ac28d8ab1aa9e7d27865bb1658693d9a3556147b99cc8c'
    files={r['path']:r['sha256'] for r in read(B/'manifest.csv')}
    for p in old:assert sha(B/p)==files[p]
    assert sha(R/'fold_binding.csv')==obj(R/'pins.json')['binding_sha']
    keys=obj(B/'raw/submitted.json')['inputs']
    for p in [S/'T04-A/core.py',S/'T04-A/inference.py']+[S/f'T03-A/{k}/{g}.npz' for k in ('registry','replay') for g in range(25,55)]:
        allow.add(p)
        assert sha(p)==keys[p.relative_to(P).as_posix()]
    frozen=load(B/'raw/physics.py')
    compat=load(B/'raw/physics_compat.py')
    env=frozen.original([(S/'T04-A'/p).read_bytes() for p in ('core.py','inference.py')])
    api=dict(np=np,expit=expit,log_expit=log_expit)
    exec(compile((B/'model.py').read_bytes(),'model.py','exec'),api)
    fr=obj(B/'freeze.json')
    split={r['g']:r for r in read(B/'split.csv')}
    bind={r['g']:r for r in read(R/'fold_binding.csv')}
    assert set(split)==set(bind) and len(bind)==30
    traps,equality=checks()
    real()
    synthetic()
    assert len(records)==48 and all(t['num_threads']==1 for t in threadpoolctl.threadpool_info())
    # Source-only check. -B suppresses cache writes, not attempted reads.
    denied=[(e['file'],e['mode']) for e in events if not e['allowed']]
    caches={rel(Path(importlib.util.cache_from_source(str(B/n)))) for n in old[:2]}
    assert all(f in caches and mode=='r' for f,mode in denied),denied
    assert all(sum(e['file']==rel(B/n) and e['allowed'] and e['mode']=='r' for e in events)>=2 for n in old[:2])
    print('denied bytecode cache probes only:',len(denied))
    table(R/'boundary.csv',records)
    stats=dict(version='T04-B/K4b boundary audit 1',inputs={n:files[n] for n in old},wrapper_frozen=False,
       historical_rows=30,synthetic_6_by_3=18,original_empty_errors=sum(r['original']!='identical' for r in records),
       wrong_binding_rejections=traps,one_step_and_equality=equality,boundary_sha=sha(R/'boundary.csv'))
    save(R/'compatibility.json',stats)
    print('verified',len(records),'case/fold checks, rejected',traps,'misbindings,',equality,'boundary probes')
except BaseException:
    error=traceback.format_exc()
    raise
finally:
    d=dict(command=[sys.executable,'-I','-B']+sys.argv,started=tag.isoformat(),wall_seconds=time.perf_counter()-start,
        code=sha(R/'boundary.py'),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        threads=threadpoolctl.threadpool_info(),peak_bytes=psutil.Process().memory_info().peak_wset,error=error,
        blocked=sum(not e['allowed'] for e in events))
    table(log/'opens.csv',events[:])
    d['events_sha']=sha(log/'opens.csv')
    save(log/'session.json',d)
