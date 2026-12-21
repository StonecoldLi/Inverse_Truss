"""Read-only replay of receipts, objective signs, selection, paired denominators and D.
'index' writes separate weight and cost indices. 'seal' records the final archive."""
from potential import *
from fit062 import FIELDS,verify
import re,hashlib
from collections import Counter
OUT=P/'evaluation'

def eq(a,c,tol=1e-10):
    assert np.allclose(a,c,atol=tol,rtol=tol),(a,c)

def training():
    verify('pilot');verify('formal')
    reg,tags=roster()
    pilot=b.load(P/'pilot_order.npz')
    assert list(pilot['tags'])==tags and np.array_equal(pilot['Hplus_index'],engine03.order(25,11,1000,tags)[1])
    assert sum(int(r['pilot25']) for r in reg)==12
    V=h.assemble(b.sel)
    candidates=[]
    formal={}
    final={}
    heads=[]
    costs=[]
    initial=[]
    trace=[]
    choice=js(P/'selection.json')
    for label,stage in [('screen','pilot'),('runs','formal')]:
        rows=read(P/(label+'.csv'))
        assert len(rows)==(4 if stage=='pilot' else 3)
        for j,row in enumerate(rows):
            full=stage=='formal'
            seed=seeds[j] if full else 11
            root=P/'runs'/f'energy_{seed}' if full else P/'pilot'/f'arm_{j}'
            cfg=js(root.with_suffix('.json'))
            assert row=={k:str(v) for k,v in cfg.items()}
            I=h.order(seed) if full else pilot['Hplus_index']
            assert cfg['order_sha']==b.digest(I)
            assert cfg['init_sha']==b.digest(np.concatenate([a.ravel() for a in h.start(seed)]))
            assert cfg['adam_start']==0 and cfg['gate_sha']==sha(P/'gate.json')
            assert cfg['fit_sha']==sha(P/'fit062.py')==choice['fit_sha']
            lam=choice['selected'] if full else GRID[j]
            assert cfg['lambda_value']==lam and cfg['seed']==seed
            if not full:initial.append(cfg['init_sha'])
            assert cfg['status']=='ok' and cfg['steps']==len(I)==cfg['planned']
            assert cfg['positions']==I.size and cfg['validations']==len(I)//100
            fp=root.with_suffix('.npz');score=root.with_name(root.name+'_trace.npz')
            assert sha(fp)==cfg['weights_sha'] and sha(score)==cfg['trace_sha']
            assert sha(root.with_suffix('.csv'))==cfg['log_sha']
            log=read(root.with_suffix('.csv'))
            pars=b.load(fp);meta=b.load(score)
            assert int(pars['step'])==len(I) and all(np.isfinite(x).all() for x in pars.values())
            assert sorted(pars)==sorted(['step']+[f'{a}{i}' for i in WIDS for a in 'wmv'])
            assert len(log)==len(I)//100 and meta['errors'].shape==(len(log),18,34,3)
            assert list(meta['tags'])==b.sel and list(meta['keys'])==templates+inner and ''.join(meta['channels'])==Q
            tr=meta['train']
            assert tr.shape==(len(I),8) and np.isfinite(tr).all() and tuple(meta['fields'])==FIELDS
            assert np.array_equal(tr[:,3],tr[:,0]+lam*tr[:,2])
            assert (tr[:,0]>=0).all() and (tr[:,4]>=-1e-9).all()
            assert cfg['negative_total']==(tr[:,3]<0).sum() and cfg['negative_pi']==(tr[:,2]<0).sum()
            best=np.inf;last=0;would=None
            for ck,r in enumerate(log):
                stop=(ck+1)*100
                assert int(r['step'])==stop==meta['steps'][ck] and int(r['valid'])==612
                assert int(r['failures'])==0 and float(r['lambda_value'])==lam
                eq([float(r[k]) for k in FIELDS],tr[stop-100:stop].mean(0))
                W=[pars[f'w{i}'][ck] for i in WIDS]
                a=h.errors(W,V).reshape(18,34,3)
                eq(a,meta['errors'][ck],1.e-12)
                t,m=a[:,:30].mean(),a[:,30:].mean()
                val=(t+m)*.5
                eq([t,m,val],[float(r[k]) for k in ('template','primary','selection')],1.e-12)
                if val<best:best=val;last=stop
                elif not would and stop-last>=1000:would=stop
            assert (last,would or '')==(cfg['best'],cfg['first_would_stop'])
            assert int(last==stop or val<float(log[-2]['selection']))==cfg['budget_truncated']
            eq(val,cfg['fixed_selection'])
            if full:
                trace.extend(log)
                final[seed]=a;formal[seed]=cfg
                heads.append(dict(method='potential',seed=seed,lambda_value=lam,step=20000,index0=199,
                    weights=fp.relative_to(ROOT).as_posix(),sha256=cfg['weights_sha'],
                    parameters='w0 w1 w2 w5 w6',trained_here=1,slots='H+',distribution='S'))
            elif lam>0:candidates.append((val,lam))
            costs.append(dict(stage=stage,method='potential' if lam else 'hard',seed=seed,lambda_value=lam,
                steps=len(I),provenance='06.2',train_s=cfg['training_s'],validation_s=cfg['validation_s'],
                fit_job_s=cfg['fit_wall_s'],peak_MiB=cfg['peak_host_MiB']))
    assert trace==read(P/'learning.csv') and len(set(initial))==1
    assert min(candidates)[1]==choice['selected'] and abs(min(candidates)[0]-choice['score'])<1e-13
    for r in read('weights.csv'):
        method=r['method'];s=int(r['seed'])
        if method not in ('direct','hard'):continue
        assert sha(ROOT/r['weights'])==r['sha256']
        heads.append(dict(method=method,seed=s,lambda_value=0 if method=='hard' else '',step=20000,index0=199,
            weights=r['weights'],sha256=r['sha256'],parameters=r['parameters'],trained_here=0,
            slots='H+',distribution='S'))
        direct=method=='direct'
        v=js(A/f'runs/B11_{s}.json') if direct else js(B/f'runs/hard_{s}.json')
        assert v['weights_sha']==r['sha256']
        assert v['order_sha']==sha(A/f'orders/{s}.npz')
        costs.append(dict(stage='formal',method=method,seed=s,lambda_value='' if direct else 0,steps=20000,
            provenance='03' if direct else '06.1B',train_s=v['train_or_replay_s' if direct else 'training_s'],
            validation_s=v['validation_s'],fit_job_s=v['wall_s' if direct else 'fit_wall_s'],peak_MiB=v['peak_host_MiB']))
    assert len(heads)==9
    print('4 screens + 3 formal runs. Verified 64,000 signed objectives and 640 x 612 selections.')
    return final,heads,costs

def evaluate(final):
    rows=read(OUT/'physics_pairs.csv')
    ref={(r['tag'],r['key'],r['seed']):r for r in read('physics_pairs.csv')}
    receipt=js(OUT/'checked.json')
    assert receipt['scores_sha']==sha(OUT/'physics_pairs.csv') and receipt['previous']==sha(ROOT/'physics_pairs.csv')
    assert Counter(r['group'] for r in rows)==dict(ID_inner=216,dev_template=1620,large_inner=144)
    assert len(set(r['parent'] for r in rows))==30 and len(ref)==1980
    assert len(read(OUT/'envelopes.csv'))==324 and len(list((OUT/'fields').rglob('*.gz')))==198
    maxdiff=0.
    for r in rows:
        t,k,s=r['tag'],r['key'],r['seed']
        z=ref.pop((t,k,s))
        assert all(r[a]==z[a] for a in ('parent','group','force_sha','step','index0'))
        assert r['common']=='1' and r['new_fail']=='0'
        assert float(r['lambda_potential'])==js_selected
        den=float(r['Pi_den_J'])
        exact=float(r['Pi_FE_J'])
        assert den>FLOOR_J and exact<0
        for method in ['direct','hard','potential']:
            assert int(r['valid_'+method])
            p=method+'_'
            if method!='potential':
                assert all(r[p+v]==z[p+v] for v in ('u','N','R','E','MS','equil','critical_MAE'))
            gap=float(r[p+'Pi_J'])-exact
            assert gap>=0
            eq([gap,gap/den,gap/abs(exact)],[float(r[p+v]) for v in ('dPi_J','dPi_scaled','dPi_ratio_FE')])
            ratios=np.array([float(r[p+q+'_abs'])/max(float(r[q+'_norm']),f) for q,f in zip(Q,floors)])
            eq(ratios,[float(r[p+q]) for q in Q])
            eq([ratios.mean(),np.mean(ratios**2)],[float(r[p+q]) for q in ['E','MS']])
            for q,u,f in zip(Q,ratios,floors):
                assert int(r[p+q+'_hit2'])==int(u<=.02 and float(r[q+'_norm'])>f)
            if method=='potential':
                assert float(r[p+'MS'])>=float(r['J_max_all'])-1e-9
                if t in b.sel:
                    val=final[int(s)][b.sel.index(t),(templates+inner).index(k)]
                    maxdiff=max(maxdiff,max(abs(val-ratios)))
    assert not ref and maxdiff<1e-10
    decisions=js(OUT/'D.json')
    def metric(arm,q,g='ID_inner',tail=False):
        a=[]
        for s in seeds:
            means={}
            for r in rows:
                if int(r['seed'])==s and r['group']==g:
                    means.setdefault(r['parent'],[]).append(float(r[arm+'_'+q]))
            v=[np.mean(x) for x in means.values()]
            a.append(np.quantile(v,.95) if tail else np.mean(v))
        return np.array(a)
    for before,after in [('direct','hard'),('hard','potential'),('direct','potential')]:
        d=decisions[after+'_vs_'+before]
        x=metric(before,'E');y=metric(after,'E')
        gain=1-y/x
        eq(d['gain'],gain);eq(d['delta_pp'],100*np.mean(x-y));eq(d['median_gain'],np.median(gain))
        eligible=[np.median(gain)>=.05,(gain>0).sum()>=2]
        for key,q,g,tail in [('template_E','E','dev_template',False),('template_N','N','dev_template',False),
                             ('parent_P95','E','ID_inner',True)]:
            ratio=metric(after,q,g,tail).mean()/metric(before,q,g,tail).mean()-1
            eq(ratio,d['degradation'][key])
            eligible.append(ratio<=.05)
        assert d['D']==all(eligible)
    print('All 1980 paired scores and 3 D decisions verified. Selection replay max error',maxdiff)

def seal(record):
    files=[ROOT/'RESULTS.md']+sorted(p for p in P.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert all(p.suffix not in ('.tmp','.part') for p in files)
    mf=ROOT/'manifest_062.csv'
    text=(ROOT/'RESULTS.md').read_text(encoding='utf-8-sig')
    assert '## 06.2' in text
    for p in re.findall(r'\]\(([^)]+)\)',text):assert (ROOT/p.split('#')[0]).exists(),p
    if record:table(mf,[dict(path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in files])
    old=read(mf)
    assert [r['path'] for r in old]==[f.relative_to(ROOT).as_posix() for f in files]
    for r,f in zip(old,files):
        buf=f.read_bytes()
        if f==ROOT/'RESULTS.md':buf=buf[:int(r['bytes'])]
        assert int(r['bytes'])==len(buf) and hashlib.sha256(buf).hexdigest()==r['sha256']
    print('06.2 manifest verified',len(files),sha(mf))

if __name__=='__main__':
    assert sys.argv[1:] in ([],['index'],['seal'])
    js_selected=js(P/'selection.json')['selected']
    final,heads,costs=training()
    evaluate(final)
    for k,v in [('weights.csv',heads),('training_costs.csv',costs)]:
        if sys.argv[1:]==['index']:table(P/k,v)
        assert read(P/k)==[{key:str(value) for key,value in r.items()} for r in v]
    if sys.argv[1:]!=['index']:seal(sys.argv[1:]==['seal'])
