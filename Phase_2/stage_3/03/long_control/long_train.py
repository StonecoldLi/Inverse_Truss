"""Train only the locked B11L architecture. Original H+ orders, engine and validation views."""
from long_model import *
from long_prepare import assemble_long
from concurrent.futures import ProcessPoolExecutor
def run_seed(s):
    cfg=read(P/'plan.json')
    stem=str(P/f'runs/{name}_{s}')
    if (R/(stem+'.json')).is_file():
        assert read(stem+'.json')['weights_sha']==sha(stem+'.npz')
        return s
    assert cfg['orders'][str(s)]==sha(f'orders/{s}.npz')
    z=assemble_long(tr);validation=assemble_long(sel)
    indices=load(f'orders/{s}.npz')['Hplus_index']
    w,initial=long_init(s,graph(train.inputs(tr[0])))
    saved=next(v for v in rows(P/'initialization.csv') if int(v['seed'])==s)
    assert all(saved[k]==v for k,v in initial.items())
    opt=legacy.Adam(w)
    start=now();fit=valid=0.;hist=[];curve=[];best=np.inf;last=0;would=None
    for h in range(100,cfg['steps']+1,100):
        tic=now()
        obj=np.mean([step(opt,z,i) for i in indices[h-100:h]])
        fit+=now()-tic
        W=[v.copy() for v in opt.W];hist.append(W)
        tic=now();scores=validate(W,validation);valid+=now()-tic
        assert scores['valid']==612 and np.isfinite(scores['selection'])
        if scores['selection']<best:best=scores['selection'];last=h
        elif not would and h-last>=1000:would=h
        curve.append(dict(arm=name,seed=s,step=h,loss=obj,**scores,source='fit'))
        if h%5000==0:print(name,s,h,scores['selection'],flush=True)
    wall=now()-start
    assert opt.i==cfg['steps']==20000
    pack_weights(stem+'.npz',hist,opt)
    table(stem+'.csv',curve)
    dump(stem+'.json',dict(arm=name,seed=s,steps=opt.i,best=last,template_best=min(curve,key=lambda v:v['template'])['step'],
        fixed=opt.i,first_would_stop=would or '',budget_truncated=int(last==opt.i or curve[-1]['selection']<curve[-2]['selection']),
        fixed_selection=curve[-1]['selection'],best_selection=best,source='fit',measured_steps=opt.i,device='CPU FP64',
        train_or_replay_s=fit,validation_s=valid,wall_s=wall,peak_host_MiB=psutil.Process().memory_info().peak_wset/2**20,
        **initial,order_sha=sha(f'orders/{s}.npz'),weights_sha=sha(stem+'.npz'),plan_sha=sha(P/'plan.json')))
    return s

def train_long():
    cfg=read(P/'plan.json')
    assert cfg['arm']==name and cfg['steps']==guard() and cfg['slots']==sha('healthy_slots.csv')
    assert cfg['seeds']==list(seeds) and cfg['lr']==.001 and cfg['batch']==16 and cfg['round']==1
    for k,h in cfg['locked'].items():assert h==sha(P/k)
    for k,h in cfg['evidence'].items():assert h==sha(k)
    ready=read(P/'ready.json')
    assert ready['passed'] and ready['plan']==sha(P/'plan.json')
    assert all(sha(P/'cache'/(t+'.npz'))==v for t,v in ready['cache'].items())
    jobs=[];curve=[]
    seen=list((R/P/'runs').glob('*.json'))
    if len(seen)<3:
        tic=now()
        with ProcessPoolExecutor(max_workers=3) as pool:assert list(pool.map(run_seed,seeds))==list(seeds)
        if not seen:dump(P/'pool_time.json',dict(workers=3,threads_each=1,wall_s=now()-tic,device='CPU FP64',
            scope='fresh pool including startup, loading, training, validation, saving and shutdown'))
    for s in seeds:
        stem=str(P/f'runs/{name}_{s}')
        r=read(stem+'.json');log=rows(stem+'.csv')
        assert r['plan_sha']==sha(P/'plan.json') and r['weights_sha']==sha(stem+'.npz')
        assert [int(v['step']) for v in log]==list(range(100,20001,100)) and all(int(v['valid'])==612 for v in log)
        assert r['best']==int(min(log,key=lambda v:float(v['selection']))['step'])
        jobs.append(r);curve.extend(log)
    table(P/'runs.csv',jobs);table(P/'learning.csv',curve)
    costs=[]
    for v in rows('runs.csv')+rows(P/'runs.csv'):
        if v['arm'] not in ('B11',name):continue
        costs.append({k:v[k] for k in ['arm','seed','measured_steps','train_or_replay_s','validation_s','wall_s','peak_host_MiB']}|
            dict(source='current' if v['arm']==name else 'prior',device='CPU FP64'))
    table(P/'time.csv',costs)
if __name__=='__main__':train_long()

