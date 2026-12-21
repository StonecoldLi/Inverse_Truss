"""04.2 Train M only after passing the 04.1 checks. Same FP64 updates and validation as 03/fit03."""
from base04 import *
from gate04 import check_gate
from view04 import View
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(S/'03'))
import engine03 as e
from time import perf_counter as now
def safeguards():
    assert js(R/'gate04.json')['passed']
    check_gate()
    plan=js(S/'03/budget.json')
    assert (plan['steps'],plan['lr'],plan['batch'],plan['optimizer'],plan['device'])==(20000,.001,16,'Adam','CPU FP64')
    assert plan['model']==e.sha('model03.py') and plan['engine']==e.sha('engine03.py') and list(e.seeds)==plan['seeds']
    assert set(e.sel)=={t for t in old.dev if old.records[t]['role']=='select18'} and len(e.sel)==18
    assert all(list(e.select.keys(t))==e.templates+e.inner for t in e.sel)
    config=dict(gate=sha(R/'gate04.json'),arm='M',model='B11',library='H+',steps=20000,batch=16,lr=.001,optimizer='Adam',
        seeds=e.seeds,dtype='float64',workers=3,threads=1,model_sha=plan['model'],engine_sha=plan['engine'],source_budget=sha(S/'03/budget.json'),
        order=sha(R/'order_pass.json'),roster=sha(R/'scale_split.csv'),validation=e.sel,selection_keys=e.templates+e.inner,
        weights=[.5,.5],period=100,primary='fixed 20000',bootstrap=3104,resamples=2000)
    dump('train_plan.json',config)

def job(seed):
    assert seed in e.seeds
    name=str(R/'runs'/f'M_{seed}')
    if Path(name+'.json').exists():
        assert js(name+'.json')['weights_sha']==sha(name+'.npz')
        return seed
    v=View('train');roster=read(R/'slot_checks.csv')
    assert list(v.tags)==[a['tag'] for a in roster]
    checked=next(a for a in js(R/'order_pass.json')['seeds'] if a['seed']==seed)
    assert sha(R/f'orders/{seed}.npz')==checked['order_sha']
    order=load(f'orders/{seed}.npz')['Hplus_index']
    assert np.array_equal(order,e.load(f'orders/{seed}.npz')['Hplus_index'])
    base=e.read(f'runs/B11_{seed}.json')
    assert base['order_sha']==checked['source_sha']
    # Concatenate graph and per-slot arrays in the exact positional order from the gate.
    parts=defaultdict(list)
    for t,a in zip(v.tags,roster):
        file=R/'stats'/(t+'.npz')
        assert sha(file)==a['cache_sha']
        for k,arr in load(file).items():parts[k].append(arr)
    Z={k:np.concatenate(vec) for k,vec in parts.items()};del parts
    V=e.assemble(e.sel)
    assert all(len(val)==(130 if k=='g' or k.endswith('m') else 6500) and val.dtype==np.float64 for k,val in Z.items())
    opt=e.legacy.Adam(e.init(seed,e.graph(v.inputs(v.tags[0])),True))
    assert sum(w.size for w in opt.W)==12352 and len(opt.W)==9
    start_sha=e.digest(np.concatenate([a.ravel() for a in opt.W[:5]]))
    local_sha=e.digest(np.concatenate([a.ravel() for a in opt.W[5:]]))
    assert (start_sha,local_sha)==(base['init_global'],base['init_local'])
    start=now();train_s=valid_s=0;hist=[];log=[];best=np.inf;last=0;would=None
    for h in range(100,20001,100):
        st=now()
        obj=np.mean([e.step(opt,Z,i) for i in order[h-100:h]])
        train_s+=now()-st
        W=[w.copy() for w in opt.W];hist.append(W)
        st=now();scores=e.validate(W,V);valid_s+=now()-st
        assert opt.i==h and scores['valid']==612 and all(np.isfinite(v) for v in scores.values())
        if scores['selection']<best:best=scores['selection'];last=h
        elif not would and h-last>=1000:would=h
        log.append(dict(arm='M',seed=seed,step=h,loss=obj,**scores,source='fit'))
        if h%5000==0:print(seed,h,round(scores['selection'],6),round(now()-start,1),flush=True)
    elapsed=now()-start
    e.pack_weights(name+'.npz',hist,opt)
    table(name+'.csv',log)
    dump(name+'.json',dict(arm='M',seed=seed,steps=opt.i,best=last,template_best=min(log,key=lambda r:r['template'])['step'],
        fixed=opt.i,first_would_stop=would or '',budget_truncated=int(last==opt.i or log[-1]['selection']<log[-2]['selection']),
        fixed_selection=log[-1]['selection'],best_selection=best,source='fit',measured_steps=opt.i,
        train_or_replay_s=train_s,validation_s=valid_s,wall_s=elapsed,peak_host_MiB=e.psutil.Process().memory_info().peak_wset/2**20,
        init_global=start_sha,init_local=local_sha,order_sha=checked['order_sha'],source_order_sha=base['order_sha'],weights_sha=sha(name+'.npz')))
    return seed

def collect():
    summaries=[];curves=[]
    for seed in e.seeds:
        for label,source in [('S',S/f'03/runs/B11_{seed}'),('M',R/f'runs/M_{seed}')]:
            a=js(source.with_suffix('.json'));rs=read(source.with_suffix('.csv'))
            assert a['weights_sha']==sha(source.with_suffix('.npz')) and a['fixed']==a['steps']==20000
            assert [int(r['step']) for r in rs]==list(range(100,20001,100))
            assert all(int(r['valid'])==612 and abs(float(r['selection'])-.5*(float(r['template'])+float(r['primary'])))<=1e-14 for r in rs)
            assert a['best']==int(min(rs,key=lambda r:float(r['selection']))['step'])
            summaries.append(dict(distribution=label,reused=int(label=='S'),**a))
            curves.extend(dict(distribution=label,**r) for r in rs)
    table('runs.csv',summaries);table('learning.csv',curves)
if __name__=='__main__':
    safeguards()
    fresh=not any((R/'runs').glob('M_*'))
    start=now()
    with ProcessPoolExecutor(max_workers=3) as pool:assert list(pool.map(job,e.seeds))==list(e.seeds)
    if fresh:dump('pool_time.json',dict(workers=3,wall_s=now()-start,scope='M only, includes loading, validation and saving'))
    collect()
