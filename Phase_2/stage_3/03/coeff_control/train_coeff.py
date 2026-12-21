"""Prepare only 12 new slots and fit only B1C. The original four arms are read only."""
from design import *
from concurrent.futures import ProcessPoolExecutor
def prefit():
    prior()
    gate=read(P/'force_gate.json')
    assert gate['n']==1560 and gate['duplicate']==0 and gate['trigger']==sha(P/'trigger.json')
    assert gate['slots']==sha(P/'slots.csv') and gate['audit']==sha(P/'duplicates.csv')
    assert not any(int(r['duplicate']) for r in rows(P/'duplicates.csv'))
    # The original B10 repeat key is a fresh draw, not a static slot attribute.
    pairs=[];baseline=rows('batch_totals.csv')
    for s in seeds:
        order0=load(f'orders/{s}.npz');i=order0['Hplus_index'];h=order0['H_index']
        assert i.shape==h.shape==(20000,16) and np.array_equal(i//50,h//50)
        assert np.array_equal(i%50,order0['slot']) and np.array_equal(i//50,order0['parent'])
        mask=i%50<38
        assert np.array_equal(i[mask],h[mask]) and (h%50<38).all()
        prev=next(r for r in baseline if int(r['seed'])==s)
        assert mask.sum()==int(prev['common']) and (~mask).sum()==int(prev['replaced'])
        for arm in ['B10','B11']:
            r=read(f'runs/{arm}_{s}.json')
            assert r['order_sha']==sha(f'orders/{s}.npz') and r['steps']==20000
        ct=np.zeros((6500,38),np.int32)
        np.add.at(ct,(i.ravel(),(h%50).ravel()),1)
        assert (ct.sum(1)>0).all()
        for k,c in enumerate(ct):
            pairs.append(dict(seed=s,tag=tr[k//50],slot=k%50,HC_index=k,count=c.sum(),B1C=hc[k%50],B11=keys[k%50],
                 B10_counts='|'.join(f'{keys[q]}={c[q]}' for q in np.flatnonzero(c)),changed=int(k%50>=38)))
    table(P/'batch_pairs.csv',pairs)
    new=defaultdict(list);audit=[];receipts=rows(P/'slots.csv')
    for it,t in enumerate(tr):
        x=train.inputs(t);y=train.targets(t,basic+templates)
        G=graph(x);k=x['E_Pa']*x['area_m2']/x['length_m']
        F=mix(x['F']);Y={q:mix(y[q]) for q in Q}
        (_,n,r),res=o.recover(x,k,F,Y['u'])
        D=norm(res,axis=1)/norm(F[:,x['free']],axis=1)
        N=norm(Y['N']-n,axis=1)/norm(Y['N'],axis=1)
        Rr=norm(Y['R']-r,axis=1)/norm(Y['R'],axis=1)
        # Independent reference via interpolation of the two pre-existing 0.50 and 0.60 cases.
        for j,(label,w,a) in enumerate(spec):
            v=winds.index(w);l=keys.index(f'C{25+v}');u=keys.index(f'C{5+5*v:02d}')
            z=(a-.5)/.1
            vals={}
            for q,b,c in [('F',x['F'],F)]+[(q,y[q],Y[q]) for q in Q]:
                alt=(1-z)*b[l]+z*b[u]
                vals['check_'+q]=norm(alt-c[j])/norm(c[j])
            assert max(D[j],N[j],Rr[j],*vals.values())<1e-9,(t,label,D[j],N[j],Rr[j],vals)
            rec=receipts[it*50+38+j]
            assert rec['force_sha']==digest(F[j]) and rec['key']==label and rec['state']=='H'
            audit.append(dict(tag=t,key=label,eq=D[j],N_recovery=N[j],R_recovery=Rr[j],**vals,
                    **{q+'_sha':digest(Y[q][j]) for q in Q}))
        B=stats(x,F,Y)
        ref=load('stats/'+t+'.npz')
        for name,m in B.items():
            if len(m)==1:check(m,ref[name],name,1e-12)
            else:
                assert len(m)==12 and len(ref[name])==50
                new[name].append(m)
        if it%25==0:print('checked',it+1,t,flush=True)
    table(P/'label_checks.csv',audit)
    pack(P/'tail.npz',**{k:np.concatenate(v) for k,v in new.items()})
    z=dataset();test=[]
    for t in [next(t for t in tr if t.split('_')[1:3]==[f,s]) for f,s in product(['F1','C1','C2'],['S1','S2','S3'])]:
        x=train.inputs(t);G=graph(x);F=mix(x['F']);y=train.targets(t,basic)
        I=50*tr.index(t)+np.arange(38,50)
        w=init(11,G,True);pred=prediction(x,G,F,w,explicit=True)
        err=np.column_stack([norm(a-mix(y[q]),axis=1)/np.maximum(norm(mix(y[q]),axis=1),d) for a,q,d in zip(pred,Q,o.FLOOR)])
        delta=abs(err-loss(w,z,I,False)).max()
        assert delta<1e-10
        test.append(dict(tag=t,n=12,max_abs_channel_delta=delta))
    table(P/'cache_checks.csv',test)
    dump(P/'fit_gate.json',dict(parent=gate,tail=sha(P/'tail.npz'),labels=sha(P/'label_checks.csv'),
        pairs=sha(P/'batch_pairs.csv'),training_keys=6500,train_only=True,selection_tags=sel))
    print('checks passed',len(audit),max(max(r['eq'],r['N_recovery'],r['R_recovery']) for r in audit),flush=True)

def dataset():
    Z=assemble(tr)
    tail=load(P/'tail.npz')
    assert set(tail)=={k for k,v in Z.items() if len(v)==6500}
    for k,w in tail.items():
        a=Z[k].reshape(130,50,*w.shape[1:])
        a[:,38:]=w.reshape(130,12,*w.shape[1:])
        assert np.array_equal(Z[k].reshape(a.shape)[:,38:],a[:,38:])
    return Z

def job(s):
    name=str(P/f'runs/B1C_{s}')
    if (R/(name+'.json')).exists():
        assert read(name+'.json')['weights_sha']==sha(name+'.npz')
        return s
    steps=guard()
    Z=dataset();V=assemble(sel);G=graph(train.inputs(tr[0]))
    O=load(f'orders/{s}.npz')['Hplus_index']
    opt=legacy.Adam(init(s,G,True))
    dig=[digest(np.concatenate([a.ravel() for a in ws])) for ws in (opt.W[:5],opt.W[5:])]
    for a in ['B10','B11']:
        ref=read(f'runs/{a}_{s}.json')
        assert [ref['init_global'],ref['init_local']]==dig
    start=now();train_s=valid_s=0;hist=[];log=[];best=np.inf;last=0;would=None
    for h in range(100,steps+1,100):
        st=now()
        obj=np.mean([step(opt,Z,i) for i in O[h-100:h]])
        train_s+=now()-st
        W=[w.copy() for w in opt.W];hist.append(W)
        st=now();scores=validate(W,V);valid_s+=now()-st
        assert scores['valid']==612 and np.isfinite(scores['selection'])
        if scores['selection']<best:best=scores['selection'];last=h
        elif not would and h-last>=1000:would=h
        log.append(dict(arm='B1C',seed=s,step=h,loss=obj,**scores,source='fit'))
        if h%5000==0:print('B1C',s,h,scores['selection'],flush=True)
    elapsed=now()-start
    assert opt.i==20000
    pack_weights(name+'.npz',hist,opt)
    table(name+'.csv',log)
    dump(name+'.json',dict(arm='B1C',seed=s,steps=steps,best=last,template_best=min(log,key=lambda r:r['template'])['step'],
        fixed=steps,first_would_stop=would or '',budget_truncated=int(last==steps or log[-1]['selection']<log[-2]['selection']),
        fixed_selection=log[-1]['selection'],best_selection=best,source='fit',measured_steps=steps,device='CPU FP64',
        train_or_replay_s=train_s,validation_s=valid_s,wall_s=elapsed,peak_host_MiB=psutil.Process().memory_info().peak_wset/2**20,
        init_global=dig[0],init_local=dig[1],order_sha=sha(f'orders/{s}.npz'),weights_sha=sha(name+'.npz')))
    return s

def run():
    prior()
    gate=read(P/'fit_gate.json')
    assert gate['tail']==sha(P/'tail.npz') and gate['parent']==read(P/'force_gate.json')
    assert gate['labels']==sha(P/'label_checks.csv') and gate['pairs']==sha(P/'batch_pairs.csv') and gate['selection_tags']==sel
    fresh=not any((R/P/'runs').glob('*.json'))
    if any(not (R/P/f'runs/B1C_{s}.json').exists() for s in seeds):
        st=now()
        with ProcessPoolExecutor(max_workers=3) as pool:assert list(pool.map(job,seeds))==list(seeds)
        if fresh:dump(P/'pool_time.json',dict(workers=3,threads_each=1,device='CPU FP64',wall_s=now()-st,scope='fresh pool through shutdown, includes load, validation and saving'))
    jobs=[];hist=[]
    for s in seeds:
        n=str(P/f'runs/B1C_{s}');r=read(n+'.json');rr=rows(n+'.csv')
        assert r['weights_sha']==sha(n+'.npz') and r['order_sha']==sha(f'orders/{s}.npz')
        assert [int(v['step']) for v in rr]==list(range(100,20001,100)) and all(int(v['valid'])==612 for v in rr)
        assert r['best']==int(min(rr,key=lambda v:float(v['selection']))['step'])
        jobs.append(r);hist.extend(rr)
    table(P/'runs.csv',jobs);table(P/'learning.csv',hist)

if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prefit()
    elif sys.argv[1:]==['fit']:run()
    else:raise SystemExit('choose prepare or fit')

