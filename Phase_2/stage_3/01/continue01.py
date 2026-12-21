"""A3. Append one fixed 10k H segment. Existing suffixes are verified and reused."""
from shared import *

def preflight(s,A):
    rid=f'0aH_130_{s}'
    row=log[rid]
    base='runs/'+rid+'/'
    h=rows(file03(base+'history.csv'))
    done=json.loads(file03(base+'done.json').read_bytes())
    assert [int(r['step']) for r in h]==list(range(100,10001,100))
    assert done['step']==10000 and done['seed']==s and done['beststep']==int(row['beststep'])
    assert done['weights_sha']==row['weights_sha'] and done['order']==row['order']
    wp=saved('0a',s)
    opt=tr.Adam([v[-1].copy() for v in wp])
    p=file03(base+'optimizer.npz')
    with np.load(p) as z:
        opt.i=int(z['step'])
        assert opt.i==int(row['step'])==10000 and len(z.files)==11
        for j,w in enumerate(opt.W):
            m,v=z[f'm{j}'],z[f'v{j}']
            assert w.shape==m.shape==v.shape and np.isfinite([w,m,v]).all() and v.min()>=0
            assert w.dtype==m.dtype==v.dtype==np.float64 and norm(m)>0 and norm(v)>0
            opt.m[j][:]=m
            opt.v[j][:]=v
    seq=file03(row['order'])
    assert sha(seq)==plan['orders'][row['order']]
    old=np.load(seq)[0]
    assert np.array_equal(old,tr.order(s,view['130'],10000)[0])
    tail=tr.order(np.random.SeedSequence([3103,s,10001]),view['130'],10000)[0]
    for segment in [old,tail]:
        assert segment.shape==(10000,16) and np.max(segment%50)<38
        assert set(np.unique(segment//50))==set(view['130']) and len(np.unique(segment))==4940
    last=tr.validate(opt.W,A,view['select18'])
    close(last.mean(),float(h[-1]['E']),1e-13)
    close(last.mean(0),[float(h[-1][q]) for q in o.Q],1e-13)
    print('verified',s,opt.i,last.mean(),flush=True)
    return h,wp,opt,old,tail,dict(seed=s,weights_sha=row['weights_sha'],optimizer_sha=sha(p),order_file_sha=sha(seq),
        prefix_sha=hashlib.sha256(old.tobytes()).hexdigest(),suffix_sha=hashlib.sha256(tail.tobytes()).hexdigest(),
        last_E=last.mean(),best10k=int(row['beststep']),adam_i=opt.i,
        moment1_norm=norm(np.concatenate([m.ravel() for m in opt.m])),moment2_norm=norm(np.concatenate([v.ravel() for v in opt.v])))

def suffix(s,A,opt,old,tail,audit):
    dest=OUT/f'continuation/{s}.npz'
    if not dest.exists():
        history=[]
        snapshots=[]
        batch=[]
        for I in tail:
            batch.append(opt.step(A,I,'0a'))
            if opt.i%100:continue
            perf=tr.validate(opt.W,A,view['select18'])
            history.append([opt.i,*np.mean(batch,0),perf.mean()])
            snapshots.append([w.copy() for w in opt.W])
            batch=[]
        assert opt.i==20000 and np.isfinite(history).all()
        store(dest,step=opt.i,orders=np.vstack([old,tail]),history=np.array(history),
              provenance=json.dumps(audit,sort_keys=True),
              **{f'w{j}':np.stack(a) for j,a in enumerate(zip(*snapshots))},
              **{f'm{j}':a for j,a in enumerate(opt.m)},**{f'v{j}':a for j,a in enumerate(opt.v)})
    with np.load(dest) as z:
        assert np.array_equal(z['orders'],np.vstack([old,tail])) and int(z['step'])==20000
        assert json.loads(str(z['provenance']))==audit
        assert np.array_equal(z['history'][:,0],np.arange(10100,20001,100))
        for j,w in enumerate(opt.W):
            for k in 'wmv':
                a=z[k+str(j)]
                assert a.shape[-2:]==w.shape and np.isfinite(a).all()
        return z['history'],[z[f'w{j}'] for j in range(5)]

def run():
    assert plan['views']==tr.views() and (tr.BATCH,tr.LR,tr.PATIENCE,tr.STEP)==(16,.001,10,100)
    keys=['g','z']+[q+k for q in 'UNT' for k in 'mbcd']
    A={}
    for key in keys:
        p=file03('cache/'+key+'.npy')
        assert sha(p)==plan['inputs'][p.name]
        A[key]=np.load(p,mmap_mode='r')
    jobs={s:preflight(s,A) for s in seeds}
    curves=[];checks=[];endpoints=[];summ=[];mat={}
    for s in seeds:
        history,wp,opt,old,tail,audit=jobs[s]
        hs,ws=suffix(s,A,opt,old,tail,audit)
        checks.append(dict(audit,extended_sha=sha(OUT/f'continuation/{s}.npz')))
        best=np.inf;stop=None;vals=[]
        for i in range(200):
            step=(i+1)*100
            weights=[a[i%100] for a in (wp if i<100 else ws)]
            val=tr.validate(weights,A,view['select18'])
            fit=tr.validate(weights,A,view['130'])
            assert np.isfinite(val).all() and np.isfinite(fit).all()
            vals.append((val,fit))
            E=val.mean()
            if E<best:best,beststep=E,step
            if stop is None and step-beststep>=tr.PATIENCE*100:stop=step
            if i<100:
                r=history[i]
                close(E,float(r['E']),1e-13)
                assert beststep==int(r['beststep']) and stop is None
                objective,grad=float(r['objective']),float(r['grad_norm'])
            else:
                _,objective,pen,grad,expected=hs[i-100]
                assert pen==0
                close(E,expected,1e-13)
            curves.append(dict(seed=s,step=step,segment='archived' if step<=10000 else 'continued',
                validation_parents=18,training_parents=130,combos=30,E=E,train_E=fit.mean(),gap=E-fit.mean(),
                **dict(zip(o.Q,val.mean(0))),**{'train_'+q:x for q,x in zip(o.Q,fit.mean(0))},
                beststep=beststep,best_E=best,first_stop=stop,objective=objective,grad_norm=grad))
        for mode in ('fixed','best'):
            for cap in (10000,20000):
                t=cap if mode=='fixed' else curves[-200+cap//100-1]['beststep']
                v,f=vals[t//100-1]
                mat[mode,cap,s]=np.column_stack((v,v.mean(1)))
                for names,data,role in [(train,f,'train'),(select,v,'select18')]:
                    for tag,arr in zip(names,data):
                        endpoints.append(dict(seed=s,mode=mode,cap=cap,step=t,role=role,**info(tag),**dict(zip(o.Q,arr)),E=arr.mean()))
                cut=curves[-200+cap//100-1]
                limited=cut['beststep']==cap or cut['E']<curves[-200+cap//100-2]['E']
                summ.append(dict(mode=mode,seed=s,cap=cap,step=t,E=v.mean(),train_E=f.mean(),gap=v.mean()-f.mean(),
                     first_would_stop=stop if stop and stop<=cap else None,cap_truncated=int(limited),**dict(zip(o.Q,v.mean(0)))))
        print('done',s,beststep,stop,flush=True)
    differences=[];b=boot(select)
    for mode in ('fixed','best'):
        for s in seeds+['mean']:
            a,c=[mat[mode,cap,s] if s!='mean' else np.mean([mat[mode,cap,i] for i in seeds],axis=0) for cap in (10000,20000)]
            for j,q in enumerate('uNRE'):
                lo,hi=interval(100*(a-c)[:,j],b)
                differences.append(dict(mode=mode,seed=s,channel=q,n=18,E10=a[:,j].mean(),E20=c[:,j].mean(),
                    gain=(a-c)[:,j].mean()/a[:,j].mean(),delta_pp=100*(a-c)[:,j].mean(),lo_pp=lo,hi_pp=hi))
    table('continuation.csv',curves)
    table('restart.csv',checks)
    table('endpoints.csv',endpoints)
    table('budget_steps.csv',summ)
    table('step_pairs.csv',differences)
    for r in differences:
        if r['channel']=='E':print(r)
if __name__=='__main__':run()
