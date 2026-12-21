"""Screen on 25 graphs then fit just one nonzero coefficient. Never update the archived control."""
from balance import *


FIELDS=('L0','raw_N2','balance_scaled','total','grad_L0','grad_balance','grad_total')
def verify(stage):
    old_guard()
    gate=js(P/'gate.json')
    assert gate['updates']==0 and gate['passed']
    for f,v in gate['sha256'].items():assert sha(P/f)==v
    plan=js(P/'plan.json')
    assert sha(P/'balance.py')==plan['source'] and plan['potential_weight']==0
    assert sha(P/'trigger.csv')==plan['trigger_sha']
    assert all(sha(ROOT/p)==v for p,v in plan['manifests'].items())
    assert sha(E/'pilot_order.npz')==js(E/'plan.json')['pilot_order_sha']
    assert sha(P/f'cache_{stage}.csv')==js(P/f'cache_{stage}.json')['digest']
    rows=read(P/f'cache_{stage}.csv')
    assert [r['tag'] for r in rows]==(roster()[1] if stage=='pilot' else b.tr)
    for r in rows:
        assert sha(path(r['tag']))==r['balance_sha'] and sha(h.cache_path(r['tag']))==r['supervised_sha']
        assert r['floor_hits']=='0'
    if stage=='formal':
        selected=js(P/'selection.json')
        assert selected['selected'] in GRID[1:] and sha(P/'screen.csv')==selected['screen_sha']
        assert sha(P/'fit_balance.py')==selected['fit_sha']

def optimize(opt,Z,T,I,lam):
    adj,info=combined(opt.W,Z,T,I,lam)
    opt.i+=1
    alpha=.001/(1-.9**opt.i)
    beta=1/np.sqrt(1-.999**opt.i)
    for w,m,v,d in zip(opt.W,opt.m,opt.v,adj):
        m*=.9;m+=.1*d;v*=.999;v+=.001*d*d
        w-=alpha*m/(np.sqrt(v)*beta+1e-8)
    return info

def fit(stem,seed,lam,I,Z,T,V):
    assert lam in GRID[1:]
    receipt=stem.with_suffix('.json')
    if receipt.exists():
        r=js(receipt)
        assert r['fit_sha']==sha(P/'fit_balance.py') and r['lambda_value']==lam and r['seed']==seed
        assert r['order_sha']==b.digest(I) and r['gate_sha']==sha(P/'gate.json')
        if r['status']=='ok':
            assert sha(stem.with_suffix('.npz'))==r['weights_sha'] and sha(stem.with_suffix('.csv'))==r['log_sha']
        return r
    w=h.start(seed)
    init=next(x for x in read(B/'initial.csv') if int(x['seed'])==seed)
    assert all(b.digest(a)==init[f'w{j}'] for j,a in zip(WIDS,w))
    opt=b.legacy.Adam(w)
    assert opt.i==0 and not any(v.any() for v in opt.m+opt.v)
    total=len(I)
    assert I.shape==(total,16) and total in (1000,20000)
    if total==1000:
        assert seed==11 and b.digest(I)==js(P/'plan.json')['Hplus_sha']
    else:
        assert b.digest(I)==init['Hplus_index'] and lam==js(P/'selection.json')['selected']>0
    rec=dict(seed=seed,lambda_value=lam,planned=total,order_sha=b.digest(I),learning_rate=.001,
             init_sha=b.digest(np.concatenate([a.ravel() for a in w])),adam_start=opt.i,
             fit_sha=sha(P/'fit_balance.py'),gate_sha=sha(P/'gate.json'))
    log=[];steps=[];validation=[];weights=[]
    train_s=0.;valid_s=0.;best=np.inf;last=0;would=None
    tic=time.perf_counter()
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            for stop in range(100,total+1,100):
                tm=time.perf_counter()
                block=np.array([optimize(opt,Z,T,i,lam) for i in I[stop-100:stop]])
                train_s+=time.perf_counter()-tm
                assert opt.i==stop
                if not all(np.isfinite(a).all() for a in opt.W):raise FloatingPointError('invalid weights')
                steps.append(block)
                weights.append([a.copy() for a in opt.W])
                tm=time.perf_counter()
                # Only the unpenalized three supervised channels enter this square root.
                err=h.errors(opt.W,V).reshape(18,34,3)
                if not np.isfinite(err).all():raise FloatingPointError('incomplete validation')
                validation.append(err)
                t=err[:,:30].mean();p=err[:,30:].mean()
                value=.5*(t+p)
                valid_s+=time.perf_counter()-tm
                if value<best:best=value;last=stop
                elif not would and stop-last>=1000:would=stop
                log.append(dict(seed=seed,lambda_value=lam,step=stop,positions=stop*16,
                            **dict(zip(FIELDS,block.mean(0))),valid=612,failures=0,
                            template=t,primary=p,selection=value))
                if stop%5000==0:print(seed,lam,stop,round(value,7),flush=True)
    except FloatingPointError as exc:
        rec.update(status='failed',steps=opt.i,reason=str(exc),completed_validations=len(log))
        if log:table(stem.with_suffix('.csv'),log)
        dump(receipt,rec)
        return rec
    wall=time.perf_counter()-tic
    pars={f'w{j}':np.stack(a) for j,a in zip(WIDS,zip(*weights))}
    for j,m,v in zip(WIDS,opt.m,opt.v):
        pars[f'm{j}']=m;pars[f'v{j}']=v
    b.pack(stem.with_suffix('.npz'),step=total,**pars)
    trace=stem.with_name(stem.name+'_trace.npz')
    b.pack(trace,errors=np.stack(validation),steps=np.arange(100,total+1,100),channels=np.array(list(Q)),
           tags=np.array(b.sel),keys=np.array(templates+inner),train=np.vstack(steps),fields=np.array(FIELDS))
    table(stem.with_suffix('.csv'),log)
    rec.update(status='ok',steps=opt.i,positions=opt.i*16,valid=612,validations=len(log),index0=len(log)-1,
               best=last,best_selection=best,first_would_stop=would or '',fixed_selection=value,
               budget_truncated=int(last==total or log[-1]['selection']<log[-2]['selection']),
               template=t,primary=p,training_s=train_s,validation_s=valid_s,fit_wall_s=wall,
               weights_sha=sha(stem.with_suffix('.npz')),log_sha=sha(stem.with_suffix('.csv')),
               trace_sha=sha(trace),peak_host_MiB=b.psutil.Process().memory_info().peak_wset/2**20)
    dump(receipt,rec)
    return rec

def pilot():
    verify('pilot')
    if (P/'selection.json').exists():
        assert js(P/'selection.json')['screen_sha']==sha(P/'screen.csv')
        return
    tic=time.perf_counter()
    tags=roster()[1]
    Z,T,V=h.assemble(tags),assemble(tags),h.assemble(b.sel)
    I=b.load(E/'pilot_order.npz')['Hplus_index']
    assert np.array_equal(I,engine03.order(25,11,1000,tags)[1])
    rows=[]
    for j,lam in enumerate(GRID):
        if j:
            rec=fit(P/'pilot'/f'arm_{j}',11,lam,I,Z,T,V)
        else:
            zero=E/'pilot/arm_0'
            rec=js(zero.with_suffix('.json'))
            assert rec['lambda_value']==0 and rec['order_sha']==b.digest(I) and rec['adam_start']==0
            assert sha(zero.with_suffix('.npz'))==rec['weights_sha']
            assert sha(zero.with_suffix('.csv'))==rec['log_sha']
            assert sha(E/'pilot/arm_0_trace.npz')==rec['trace_sha']
            # This archived run multiplied the potential gradient by zero. Never use its potential diagnostics.
            rec={k:v for k,v in rec.items() if not k.startswith('negative_')}
        rows.append(dict(**rec,source='new' if j else 'energy_062/pilot/arm_0'))
        print(j,lam,rec['status'],rec.get('fixed_selection'),flush=True)
    assert len({r['init_sha'] for r in rows})==len({r['order_sha'] for r in rows})==1
    assert rows[0]['status']=='ok','missing zero control'
    eligible=[r for r in rows[1:] if r['status']=='ok' and r['valid']==612 and r['steps']==1000]
    winner=min(eligible,key=lambda v:(v['fixed_selection'],v['lambda_value'])) if eligible else None
    table(P/'screen.csv',rows)
    dump(P/'selection.json',dict(selected=winner['lambda_value'] if winner else None,
        score=winner['fixed_selection'] if winner else None,eligible=len(eligible),rule=js(P/'plan.json')['selection'],
        zero=rows[0]['fixed_selection'],screen_sha=sha(P/'screen.csv'),fit_sha=sha(P/'fit_balance.py'),
        wall_s=time.perf_counter()-tic,scope='load through three new sequential nonzero runs; archived zero reused'))
    print('selected',js(P/'selection.json')['selected'])

def job(s):
    lam=js(P/'selection.json')['selected']
    return fit(P/'runs'/f'balance_{s}',s,lam,h.order(s),h.assemble(b.tr),assemble(b.tr),h.assemble(b.sel))
def formal():
    verify('pilot')
    choice=js(P/'selection.json')
    assert choice['selected'] in GRID[1:] and choice['screen_sha']==sha(P/'screen.csv')
    assert choice['fit_sha']==sha(P/'fit_balance.py')
    cache('formal')
    verify('formal')
    fresh=not list((P/'runs').glob('balance_*.json'))
    tic=time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(job,seeds))
    if fresh:
        dump(P/'pool.json',dict(workers=3,threads=1,wall_s=time.perf_counter()-tic,
                 scope='start pool, load supervised and balance caches, fit, validate, save, close pool'))
    table(P/'runs.csv',runs)
    assert all(r['status']=='ok' and r['steps']==20000 for r in runs)
    table(P/'learning.csv',[r for s in seeds for r in read(P/f'runs/balance_{s}.csv')])

if __name__=='__main__':
    assert sys.argv[1:] in (['pilot'],['formal'])
    (pilot if sys.argv[1]=='pilot' else formal)()



