"""Paired H-only formal runs. One CPU thread per seed. Fixed budget locked by probes."""
from engine03 import *
from concurrent.futures import ProcessPoolExecutor
def guard():
    plan=read('budget.json');b=read('bounds_gate.json')
    assert plan['steps']==20000 and plan['affordable'] and plan['model']==sha('model03.py') and plan['engine']==sha('engine03.py')
    assert b['applicable'] and b['bounds']==sha('far_bounds.csv') and plan['cost_sha']==sha('cost_probe.csv')
    assert len(rows('single_fit.csv'))==4 and len(rows('cost_probe.csv'))==28
    return plan['steps']
def pairs(steps):
    tags=tr
    slots=[r for t in tags for r in rows('slots/'+t+'.csv')]
    assert len(slots)==6500 and len(set(r['parent'] for r in slots))==130
    for j,r in enumerate(slots):assert r['tag']==tr[j//50] and r['key']==keys[j%50] and r['state']=='H'
    table('healthy_slots.csv',slots)
    out=[]
    for s in seeds:
        I=order(130,s,steps,tags)
        assert np.all(I[0]//50==I[1]//50)
        # Within each independent 10k segment every complete cycle has all 6500 slots.
        for part in np.split(I,2,axis=1):
            J=part[1].ravel()
            for j in range(0,len(J),6500):assert len(set(J[j:j+6500]))==len(J[j:j+6500])
        pack(f'orders/{s}.npz',H_index=I[0],Hplus_index=I[1],slot=I[1]%50,parent=I[1]//50)
        cnt=np.bincount(I[1].ravel(),minlength=6500)
        counts=np.zeros((6500,50),np.int32)
        np.add.at(counts,(I[1].ravel(),(I[0]%50).ravel()),1)
        for k,r in enumerate(slots):
            assert cnt[k] and counts[k].sum()==cnt[k]
            for j in np.flatnonzero(counts[k]):
                prev=slots[k//50*50+j]
                assert prev['parent']==r['parent'] and prev['stiffness_sha']==r['stiffness_sha']
                assert j<38 and (k%50>=38 or (k%50==j and r['force_sha']==prev['force_sha']))
                out.append(dict(seed=s,tag=r['tag'],slot=k%50,H=keys[j],Hplus=r['key'],changed=int(k%50>=38),
                    count=counts[k,j],state='H',H_index=k//50*50+j,Hplus_index=k))
        print('paired',s,steps,len(out),flush=True)
    table('batch_pairs.csv',out)
def archived(s):
    p=OLD/f'runs/0aH_130_{s}/weights.npz'
    assert sha(p)==next(r['weights_sha'] for r in rows(OLD/'training.csv') if r['id']==f'0aH_130_{s}')
    a=load(p);c=load(S/f'01/continuation/{s}.npz')
    return [np.concatenate([a[f'w{j}'],c[f'w{j}']]) for j in range(5)],c
def job(seed):
    steps=guard();Z=assemble(tr);V=assemble(sel)
    G=graph(train.inputs(tr[0]));O=load(f'orders/{seed}.npz')
    old={int(r['step']):r for r in rows(S/'01/continuation.csv') if int(r['seed'])==seed}
    for arm in A:
        name=f'runs/{arm}_{seed}'
        if (R/(name+'.json')).exists():
            assert read(name+'.json')['weights_sha']==sha(name+'.npz')
            continue
        replay=arm=='B00'
        order0=O['H_index' if arm[2]=='0' else 'Hplus_index']
        opt=legacy.Adam(init(seed,G,arm[1]=='1'))
        start_sha=digest(np.concatenate([a.ravel() for a in opt.W[:5]]))
        local_sha=digest(np.concatenate([a.ravel() for a in opt.W[5:]])) if len(opt.W)>5 else ''
        start=now();train_s=valid_s=0;hist=[];log=[];best=np.inf;last=0;would=None
        if replay:
            orig,continuation=archived(seed)
            for j in (0,100):
                if j:
                    for i in order0[:100]:step(opt,Z,i)
                    assert all(np.array_equal(w,a[0]) for w,a in zip(opt.W,orig))
            train_s=now()-start
        for ck in range(steps//100):
            h=(ck+1)*100
            if replay:
                W=[w[ck] for w in orig];obj=float(old[h]['objective'])
            else:
                st=now()
                obj=np.mean([step(opt,Z,i) for i in order0[h-100:h]])
                train_s+=now()-st
                W=[w.copy() for w in opt.W]
            hist.append(W)
            st=now();scores=validate(W,V);valid_s+=now()-st
            if replay:assert abs(scores['template']-float(old[h]['E']))<1e-10,(seed,h,scores,old[h])
            if scores['selection']<best:best=scores['selection'];last=h
            elif not would and h-last>=1000:would=h
            log.append(dict(arm=arm,seed=seed,step=h,loss=obj,**scores,source='verified 01.3 + original' if replay else 'fit'))
            if h%5000==0:print(arm,seed,h,round(scores['selection'],6),round(now()-start,1),flush=True)
        elapsed=now()-start
        if replay:
            opt.i=steps
            for j in range(5):
                opt.m[j]=continuation[f'm{j}'];opt.v[j]=continuation[f'v{j}']
        pack_weights(name+'.npz',hist,opt)
        table(name+'.csv',log)
        dump(name+'.json',dict(arm=arm,seed=seed,steps=steps,best=last,template_best=min(log,key=lambda r:r['template'])['step'],
            fixed=steps,first_would_stop=would or '',budget_truncated=int(last==steps or log[-1]['selection']<log[-2]['selection']),
            fixed_selection=log[-1]['selection'],best_selection=best,source=log[0]['source'],measured_steps=100 if replay else steps,
            train_or_replay_s=train_s,validation_s=valid_s,wall_s=elapsed,peak_host_MiB=psutil.Process().memory_info().peak_wset/2**20,
            init_global=start_sha,init_local=local_sha,order_sha=sha(f'orders/{seed}.npz'),weights_sha=sha(name+'.npz')))
    return seed

def collect():
    out=[];runs=[]
    for seed in seeds:
        cur=[]
        for arm in A:
            n=f'runs/{arm}_{seed}';r=read(n+'.json')
            assert r['weights_sha']==sha(n+'.npz')
            rs=rows(n+'.csv')
            assert [int(v['step']) for v in rs]==list(range(100,20001,100)) and all(int(v['valid'])==612 for v in rs)
            cur.append(r);out.extend(rs)
        assert len(set(r['init_global'] for r in cur))==1 and cur[2]['init_local']==cur[3]['init_local']
        runs+=cur
    table('learning.csv',out);table('runs.csv',runs)

if __name__=='__main__':
    steps=guard()
    pairs(steps)
    # Only a fresh pool is comparable. A resumed job is not a full wall-time probe.
    fresh=not any((R/'runs').glob('*.json'))
    start=now()
    with ProcessPoolExecutor(max_workers=3) as pool:print(list(pool.map(job,seeds)))
    elapsed=now()-start
    if fresh:
        dump('pool_time.json',dict(workers=3,wall_s=elapsed,device=read('budget.json')['device'],
                                   scope='pool startup through shutdown including replay and validation'))
    collect()

