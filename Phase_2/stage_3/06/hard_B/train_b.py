"""Fixed budget fit only. One single-threaded CPU worker per seed, 200 validations, no early stop."""
from hard06 import *
from audit_b import validate_cache
from concurrent.futures import ProcessPoolExecutor
import time

def guard():
    gate=js(B/'gate_b.json')
    assert gate['passed'] and gate['updates']==0 and gate['valid']==612
    for k,h in gate['sha256'].items():assert sha(B/k)==h
    plan=js(B/'plan_b.json')
    assert plan['lambda_']==0 and plan['steps']==20000 and plan['batch']==16 and plan['lr']==.001
    assert plan['A_manifest']==sha(ROOT/'manifest_A.csv') and js('audit_A.json')['eligible_B']
    for path,digest in js('plan.json')['input_sha'].items():assert sha(ROOT/path)==digest
    validate_cache()

def step(opt,Z,I):
    # Same Adam arithmetic as 03/engine03.step with the displacement-only loss.
    val,grad=loss(opt.W,Z,I)
    opt.i+=1
    alpha=.001/(1-.9**opt.i)
    beta=1/np.sqrt(1-.999**opt.i)
    for w,m,v,d in zip(opt.W,opt.m,opt.v,grad):
        m*=.9;m+=.1*d;v*=.999;v+=.001*d*d
        w-=alpha*m/(np.sqrt(v)*beta+1e-8)
    return val

def job(seed):
    stem=B/'runs'/f'hard_{seed}'
    result=stem.with_suffix('.json')
    if result.exists():
        r=js(result)
        assert r['weights_sha']==sha(stem.with_suffix('.npz')) and r['log_sha']==sha(stem.with_suffix('.csv'))
        return r
    W=start(seed)
    order0=order(seed)
    init=next(r for r in read(B/'initial.csv') if int(r['seed'])==seed)
    assert init['Hplus_index']==b.digest(order0)
    assert all(init[f'w{j}']==b.digest(w) for j,w in zip(WIDS,W))
    Z=assemble(b.tr)
    V=assemble(b.sel)
    opt=b.legacy.Adam(W)
    assert opt.i==0 and all(not v.any() for v in opt.m+opt.v)
    losses=[];hist=[];log=[];validations=[]
    best=np.inf;last=0;would=None;train_s=0.;valid_s=0.
    start_time=time.perf_counter()
    for h in range(100,20001,100):
        before=time.perf_counter()
        block=[step(opt,Z,i) for i in order0[h-100:h]]
        losses.extend(block)
        train_s+=time.perf_counter()-before
        assert opt.i==h and all(np.isfinite(w).all() for w in W)
        hist.append([w.copy() for w in W])
        before=time.perf_counter()
        e=errors(W,V).reshape(18,34,3)
        assert np.isfinite(e).all()
        validations.append(e)
        t=e[:,:30].mean();p=e[:,30:].mean()
        val=.5*(t+p)
        valid_s+=time.perf_counter()-before
        if val<best:best=val;last=h
        elif not would and h-last>=1000:would=h
        log.append(dict(seed=seed,step=h,loss=np.mean(block),template=t,primary=p,
                        selection=val,valid=612,failures=0,slots=h*16,lambda_=0))
        if h%5000==0:print('lambda=0',seed,h,'selection',round(val,6),flush=True)
    wall=time.perf_counter()-start_time
    pack={f'w{j}':np.stack(seq) for j,seq in zip(WIDS,zip(*hist))}
    for j,m,v in zip(WIDS,opt.m,opt.v):
        pack[f'm{j}']=m;pack[f'v{j}']=v
    b.pack(stem.with_suffix('.npz'),step=opt.i,**pack)
    scores=stem.with_name(stem.name+'_validation.npz')
    b.pack(scores,errors=np.stack(validations),tags=np.array(b.sel),keys=np.array(templates+inner),
           steps=np.arange(100,20001,100),channels=np.array(list(Q)),train_objective=np.array(losses))
    table(stem.with_suffix('.csv'),log)
    r=dict(seed=seed,arm='B11-S-hard',state='H',slots='H+',lambda_=0,steps=opt.i,fixed=20000,index0=199,
           best=last,first_would_stop=would or '',budget_truncated=int(last==20000 or log[-1]['selection']<log[-2]['selection']),
           best_selection=best,fixed_selection=val,order_sha=sha(A/f'orders/{seed}.npz'),positions=order0.size,
           weights_sha=sha(stem.with_suffix('.npz')),log_sha=sha(stem.with_suffix('.csv')),validation_sha=sha(scores),
           gate_sha=sha(B/'gate_b.json'),fit_sha=sha(B/'train_b.py'),training_s=train_s,validation_s=valid_s,
           fit_wall_s=wall,peak_host_MiB=b.psutil.Process().memory_info().peak_wset/2**20)
    dump(result,r)
    return r

def main():
    guard()
    (B/'runs').mkdir(exist_ok=True)
    fresh=not list((B/'runs').glob('hard_*.json'))
    start_time=time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(job,seeds))
    if fresh:
        dump(B/'pool_b.json',dict(wall_s=time.perf_counter()-start_time,workers=3,threads=1,
             device='CPU FP64',scope='pool start, load caches, train, validation, save, pool shutdown'))
    table(B/'runs.csv',rows)
    table(B/'learning.csv',[r for s in seeds for r in read(B/f'runs/hard_{s}.csv')])
    for r in rows:print(r['seed'],r['steps'],r['best'],r['fixed_selection'],r['budget_truncated'])

if __name__=='__main__': main()

