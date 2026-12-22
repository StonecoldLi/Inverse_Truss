"""Score-only sensitivity to unequal realized false alarms. See risk_plan.md."""
from driver import *
import numpy as np
from core import graph, prior, signal, roles
from learner import weights
from source import bind,forward,methods,labels,identity
from stress import write_array
import pandas as pd
P=Path('risk')
def source():
    return dict(**identity(),**code('risk_plan.md diagnostic.py report.py stress.py sensitivity/repeat.json'))
def frozen():
    cuts={}
    for p in (pin_b('eval/thresholds.csv'),'evaluation/thresholds.csv'):
        for q in read(p):
            k=q['method'],int(q['seed'])
            if q['pool']=='dev' and k in methods:
                cuts[q['noise'],int(q['eval_fold']),k]=float(q['cut'])
    assert len(cuts)==54
    return cuts
def health(f):
    assert 0<=f<=2
    bind()
    ref=source()
    weights0,_=weights();W=[weights0[k,f] for k in cfg['seeds']]
    data=obj(f'sensitivity/fold{f}.json')
    validate(data['pins']);assert sha(f'sensitivity/fold{f}.csv')==data['hash']
    keep=[labels.index(k) for k in data['methods']];cuts=frozen();rows=[]
    for q in read(f'sensitivity/fold{f}.csv'):
        g=q['g'];s=split[g]
        assert int(s['fold'])==f and s['role']=='dev'
        x=graph(g);p=len(x['pick']);lp=prior(x)
        a0=f'sensitivity/{g}.npy'
        assert sha(a0)==q['results_sha']
        ref0=np.load(a0,allow_pickle=False)
        z=np.random.default_rng(np.random.SeedSequence([636302,int(g)])).standard_normal((64,18,2,2*p))
        assert hashlib.sha256(z.tobytes()).hexdigest()==q['noise_sha256']
        diff=((z[:,:12,1]-z[:,:12,0])/np.sqrt(2.)).reshape(768,2*p)
        start=time.perf_counter()
        scores=np.zeros((2,768,len(methods)),dtype='float64')
        for n,noise in enumerate(('main','fixed')):
            t,a=signal(x,np.sqrt(2.)*(x['sigma'] if n==0 else np.full(2,.01)))
            th=np.array([cuts[noise,f,k] for k in methods])
            for j,y in enumerate(diff):
                v=forward(y,t,a,x['rho'],lp,W)
                scores[n,j]=np.where(v[:,1]>0,v[:,0],-np.inf)
            alarms=scores[n]>th[None,:]
            assert np.array_equal(alarms[:,keep],ref0[:,n,:12,:,0].reshape(768,7))
            for k,name in enumerate(labels):
                rows.append(dict(g=g,fold=f,method=name,noise=noise,n=768,cut=th[k],fp=int(alarms[:,k].sum()),replayed=int(k in keep)))
        write_array(P/f'{g}.npy',scores)
        print(g,round(time.perf_counter()-start,2),flush=True)
    assert len(rows)==180 and source()==ref
    table(P/f'h{f}.csv',rows)
    files=[str((P/f'h{f}.csv').as_posix())]+['risk/'+g+'.npy' for g in sorted(set(r['g'] for r in rows))]
    result=dict(g=10,noise_all=15360,matching=15360*7,total=15360*9,labels=labels,source=ref,outputs=code(' '.join(files)))
    dump(P/f'h{f}.json',result)
    return {k:result[k] for k in ('g','matching','total')}
def assess():
    bind();ref=source()
    receipt=obj('census/receipt.json')
    validate(receipt['outputs']);assert receipt['inputs']==identity()
    exposure={r['g']:r for r in read('census/exposure.csv')}
    tables=[];cells=[];checks=[]
    for f in range(3):
        q=obj(P/f'h{f}.json')
        assert q['source']==ref
        validate(q['outputs'])
        t=list(read(P/f'h{f}.csv'));tables+=t
        graphs=sorted(set(r['g'] for r in t))
        assert len(graphs)==10
        allh=np.concatenate([np.load(P/f'{g}.npy',allow_pickle=False) for g in graphs],axis=1)
        tail=np.sort(allh,axis=1)[:,-384:]
        assert np.isfinite(tail).all()
        for g in graphs:
            x=graph(g);m=len(x['rho'])
            v=np.load(f'census/{g}.npy',allow_pickle=False)
            assert sha(f'census/{g}.npy')==obj(f'census/{g}.json')['predictions']
            other=~np.isin(x['member_ids'],exposure[g]['excluded_ids'].split('|'))
            for n,noise in enumerate(('main','fixed')):
                for j,name in enumerate(labels):
                    h=tail[n,:,j]
                    for k,d in enumerate((.10,.25)):
                        a=v[n,k,:,j]
                        valid=np.any(a[:,2:5]==np.arange(m)[:,None],axis=1)&(a[:,1]>0)
                        lt=np.searchsorted(h,a[:,0],'left');le=np.searchsorted(h,a[:,0],'right')
                        probability=(lt+le)*.5/384
                        for ii in np.linspace(0,m-1,5).astype(int):
                            assert abs(probability[ii]-((a[ii,0]>h).mean()+.5*(a[ii,0]==h).mean()))<1e-13
                        checks.append(5)
                        for level,keep in [('all',np.ones(m,bool)),('other',other)]:
                            for role in roles:
                                mask=keep&(x['member_role']==role)
                                cells.append(dict(g=g,fold=f,noise=noise,method=name,role=role,d=d,exposure=level,n=int(mask.sum()),
                                    listed=float(valid[mask].mean()),cross=float((probability[mask]*valid[mask]).mean())))
    frame=pd.DataFrame(cells)
    assert len(frame)==6480 and len(tables)==540 and sum(checks)==5400
    df=pd.DataFrame(tables)
    df['fp']=df.fp.astype(int)
    raw=[];stats=[];comparisons=[]
    for level in ['all','other']:
        for noise in ['main','fixed']:
            s=frame[(frame.exposure==level)&(frame.noise==noise)]
            by=s.groupby(['g','method'])[['listed','cross']].mean().reset_index()
            mat=by.pivot(index='g',columns='method',values='cross')
            assert mat.shape==(30,9)
            mat['R3_mean']=mat[['R3_11','R3_29','R3_47']].mean(axis=1)
            for l,r in [('M3','A0'),('M3','P10'),('Role3','M3'),('R3_mean','M3'),('R3_mean','P10'),('R3_mean','Role3')]:
                delta=(mat[l]-mat[r])*100
                comparisons.append(dict(exposure=level,noise=noise,a=l,b=r,delta_pp=delta.mean(),gain=int((delta>0).sum()),loss=int((delta<0).sum())))
            for name in labels:
                ns=int(s.loc[s.method==name,'n'].sum())
                fp=df[(df.noise==noise)&(df.method==name)].fp.sum()
                stats.append(dict(exposure=level,noise=noise,method=name,n=ns,graphs=30,healthy=23040,false=int(fp),
                    fp_frozen=fp/23040,listed=by.loc[by.method==name,'listed'].mean(),partial_joint=mat[name].mean()))
            raw.extend(dict(**r,noise=noise,exposure=level) for r in by.to_dict('records'))
    table(P/'summary.csv',stats);table(P/'graphs.csv',raw);table(P/'paired.csv',comparisons);table(P/'cells.csv',cells)
    result=dict(same_health_replays=3*15360*7,extra_arms=3*15360*2,rank_check=sum(checks),healthy_per_fold_noise=7680,
                source=ref,outputs=code('risk/summary.csv risk/graphs.csv risk/paired.csv risk/cells.csv'))
    dump(P/'receipt.json',result)
    return result
