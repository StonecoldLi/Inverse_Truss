"""04.1. Read-only fixed-B11 replay against 03. No fitting, no held-out loads."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '03'))
from model03 import (R, S, Q, seeds, dv, sel, dev, evalkeys, graph, features, prediction,
                     o, np, rows, read, sha, table, dump, meta, defaultdict, product)

STEP = 20000
TOL = 1e-10
FLOORS = [1e-12, 1e-6, 1.]
GROUPS = {'inner':[34,35,38,39], 'inner_S':[34,35], 'inner_W':[38,39],
          'outer':[36,37,40,41], 'outer_low':[36,40], 'outer_high':[37,41],
          'outer_S':[36,37], 'outer_W':[40,41], 'outer_S_low':[36], 'outer_S_high':[37],
          'outer_W_low':[40], 'outer_W_high':[41], 'template':range(30), 'local':range(42,46),
          'patch':[42,43], 'point':[44,45], 'Y':range(46,50), 'Y_S':[46,47], 'Y_W':[48,49],
          'Cprime':range(30,34), 'aux':range(50,54)}
COUNTS = ('_near','_hit2','_hit99','_joint','_undefined_R2')
gaps = defaultdict(float)


def verify(field, actual, reference):
    if isinstance(actual, (int, np.integer, str, np.str_)):
        assert str(actual) == reference, (field, actual, reference)
    else:
        gap = abs(actual - float(reference))
        assert gap <= TOL * max(1., abs(float(reference))), (field, actual, reference, gap)
        gaps[field] = max(gaps[field], float(gap))


def fixed_index(path, keys):
    data = [r for r in rows(path) if r['arm']=='B11' and r['mode']=='fixed']
    idx = {tuple(r[k] for k in keys.split()):r for r in data}
    assert len(idx)==len(data)>0, path
    return idx


def checkpoints():
    info, weights = {}, {}
    for seed in seeds:
        stem = f'runs/B11_{seed}'
        rec = read(stem+'.json')
        def exact(r):
            return r['arm']=='B11' and int(r['seed'])==seed
        run, = filter(exact, rows('runs.csv'))
        assert exact(rec) and all(str(v)==run[k] for k,v in rec.items())
        assert rec['fixed']==rec['measured_steps']==rec['steps']==STEP and rec['source']=='fit'
        assert rec['weights_sha']==sha(stem+'.npz') and rec['order_sha']==sha(f'orders/{seed}.npz')
        curve = rows(stem+'.csv')
        assert curve==list(filter(exact, rows('learning.csv')))
        assert all(r['valid']=='612' and r['source']=='fit' for r in curve)
        steps = [int(r['step']) for r in curve]
        assert steps==list(range(100, STEP+1, 100))
        j = steps.index(STEP)
        with np.load(R/(stem+'.npz'), allow_pickle=False) as data:
            assert int(data['step'])==steps[j]
            arrays = [data[f'w{i}'] for i in range(9)]
            assert all(len(a)==len(curve) and np.isfinite(a[j]).all() for a in arrays)
            weights[seed] = [a[j].copy() for a in arrays]
        info[seed] = dict(seed=seed, step=STEP, index0=j, weights_sha=rec['weights_sha'],
                          order_sha=rec['order_sha'], fixed_selection=rec['fixed_selection'],
                          template=float(curve[j]['template']), primary=float(curve[j]['primary']),
                          selection=float(curve[j]['selection']))
    return info, weights


def norm(a):
    return np.linalg.norm(a, axis=1)


def scores(x, ids, Y, P, crit):
    data = {}
    for q,y,p,floor in zip(Q,Y,P,FLOORS):
        d,err = norm(y),norm(y-p)
        data[q] = err/np.maximum(d,floor)
        data[q+'_norm'], data[q+'_abs'] = d, err
        data[q+'_RMSE'] = err/np.sqrt(y.shape[1])
        centered = norm(y-y.mean(axis=1,keepdims=True))
        ok = (centered>0) & (np.ptp(y,axis=1)>0)
        r2 = np.full(len(y),np.nan)
        r2[ok] = 1 - (err[ok]/centered[ok])**2
        data[q+'_R2'] = r2
        hit = (d>floor) & (data[q]<=.02)
        data[q+'_near'] = (d<=floor).astype(int)
        data[q+'_hit2'] = hit.astype(int)
        data[q+'_hit99'] = (r2>=.99).astype(int)
        data[q+'_joint'] = (hit & (r2>=.99)).astype(int)
    data['E'] = (data['u']+data['N']+data['R'])/3
    F = x['F']
    for prefix, (u,n,_) in [('FE_',Y),('pred_',P)]:
        U = np.zeros_like(F)
        U[:,x['free']] = u
        z = U[:,2::3]
        for name, a, idx in [('z',z,abs(z).argmax(1)),('tension',n,n.argmax(1)),('compression',n,n.argmin(1))]:
            data[prefix+name] = a[np.arange(len(F)),idx]
            data[prefix+name+'_id'] = ids['node_ids' if name=='z' else 'member_ids'][idx]
    # Separate stiffness assembly (03 used endpoint recovery). Never solve.
    k = x['area_m2']*x['E_Pa']/x['length_m']
    B, K, _ = o.matrix(x,k=k)
    force = (K@U.T).T-F
    N = (B@U.T).T*k
    T = force[:,x['fixed']]
    data['equil'] = norm(force[:,x['free']])/np.maximum(norm(F[:,x['free']]),1e-12)
    data['constitutive'] = norm(P[1]-N)/np.maximum(norm(N),1e-6)
    data['reaction'] = norm(P[2]-T)/np.maximum(norm(T),1.)
    signed = np.take_along_axis(P[1]-Y[1],crit,axis=1)
    data['critical_mean_signed'] = signed.mean(1)
    data['critical_max_abs'] = abs(signed).max(1)
    data['critical_MAE'] = abs(signed).mean(1)
    return data, signed


def replay(spec, weights):
    audit, env = {}, []
    expected = fixed_index('envelopes.csv','tag seed sign')
    ncrit = nbar = 0
    for t in dv:
        prior = fixed_index(f'scores/{t}.csv','seed key')
        assert list(dev.keys(t))==evalkeys
        ids, x, truth = dev.ids(t), dev.inputs(t), dev.targets(t)
        F, G = x['F'], graph(x)
        Y = [truth[q] for q in Q]
        assert len(F)==54 and all(np.isfinite(y).all() for y in Y)
        L = features(x,F)
        crit = np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
        with np.load(R/f'fields/{t}.npz',allow_pickle=False) as saved:
            assert list(saved['keys'])==evalkeys and np.array_equal(ids['member_ids'],saved['member_ids'])
            assert np.array_equal(crit,saved['critical_row0'])
            for seed,W in weights.items():
                P = prediction(x,G,F,W,features0=L)
                assert all(np.isfinite(p).all() and p.shape==y.shape for p,y in zip(P,Y))
                data, signed = scores(x,ids,Y,P,crit)
                a = saved[f'critical_fixed_B11_{seed}']
                np.testing.assert_allclose(signed,a,atol=TOL,rtol=TOL)
                ncrit += signed.size
                info = dict(**meta(t),arm='B11',seed=seed,mode='fixed',step=STEP)
                for j,key in enumerate(evalkeys):
                    r = dict(**info,key=key,**{k:spec[key][k] for k in ('group','kind','side')},valid=1)
                    for k,col in data.items():
                        r[k] = '' if k.endswith('_R2') and not np.isfinite(col[j]) else col[j]
                    ref = prior.pop((str(seed),key))
                    assert r.keys()==ref.keys()
                    for k,v in r.items():
                        verify(k,v,ref[k])
                    audit[t,seed,j] = r
                for sign,name in [(1,'tension'),(-1,'compression')]:
                    y,p = sign*Y[1][:30],sign*P[1][:30]
                    best, pred = y.max(0),p.max(0)
                    active, ctrl = best>0,p.argmax(0)
                    tied = y>=best-np.maximum(1e-6,1e-8*abs(best))
                    hit = active & (pred>0) & tied[ctrl,np.arange(len(ctrl))]
                    raw = saved[f'{name}_fixed_B11_{seed}']
                    np.testing.assert_allclose(raw[:,:2],np.column_stack([sign*best,sign*pred]),atol=TOL,rtol=TOL)
                    assert np.array_equal(raw[:,2:],np.column_stack([y.argmax(0)+1,ctrl+1,active,hit,tied.sum(0)]))
                    nbar += len(ctrl)
                    item = dict(**info,sign=name,eligible=active.sum(),control_hits=hit.sum(),
                                ties=(active & (tied.sum(0)>1)).sum(),
                                MAE=abs(pred[active]-best[active]).mean() if active.any() else '',bars=len(ctrl))
                    ref = expected.pop((t,str(seed),name))
                    for k,v in item.items():
                        verify(k,v,ref[k])
                    env.append(item)
        assert not prior
    assert not expected and len(audit)==4860 and len(env)==180
    return audit, env, ncrit, nbar


def summarize(audit, env, info):
    perf = fixed_index('performance.csv','scope group seed')
    summary = fixed_index('summary.csv','scope group')
    envelope = fixed_index('envelope_summary.csv','scope sign')
    cohorts = dict(ID=sel,large=[t for t in dv if t not in sel],all=dv)
    results, env_results = [], []
    for scope,tags in cohorts.items():
        if scope!='all':
            for sign in ('tension','compression'):
                z = [r for r in env if r['tag'] in tags and r['sign']==sign and r['eligible']]
                d = dict(mode='fixed',scope=scope,arm='B11',sign=sign,parent_seed=len(z),
                         hit=np.mean([r['control_hits']/r['eligible'] for r in z]),
                         MAE_N=np.mean([r['MAE'] for r in z]),
                         eligible=sum(r['eligible'] for r in z),ties=sum(r['ties'] for r in z))
                ref = envelope.pop((scope,sign))
                for k,v in d.items():
                    verify('env_'+k,v,ref[k])
                env_results.append(d)
        for group,indices in GROUPS.items():
            n = len(tags)*len(indices)
            common = dict(mode='fixed',scope=scope,group=group,arm='B11',graphs=len(tags),new_fail=0)
            per_seed = []
            for seed in seeds:
                block = [audit[t,seed,j] for t in tags for j in indices]
                def col(k):
                    return np.array([r[k] if r[k]!='' else np.nan for r in block])
                d = {}
                for q in 'EuNR':
                    z = col(q)
                    d[q] = z.mean()
                    d[q+'_median'] = np.median(z)
                    d[q+'_P95'] = np.quantile(z,.95)
                    d[q+'_parent95'] = np.quantile(z.reshape(len(tags),-1).mean(1),.95)
                    if q in Q:
                        d[q+'_RMSE'] = col(q+'_RMSE').mean()
                        for suffix in COUNTS[:-1]:
                            d[q+suffix] = col(q+suffix).sum()
                        d[q+'_undefined_R2'] = np.isnan(col(q+'_R2')).sum()
                for k in ('critical_MAE','equil','constitutive','reaction','critical_mean_signed'):
                    d[k] = col(k).mean()
                for k in ('z','tension','compression'):
                    d[k+'_peak_MAE'] = abs(col('FE_'+k)-col('pred_'+k)).mean()
                ref = perf.pop((scope,group,str(seed)))
                computed = dict(**common,seed=seed,planned=n,valid=n,intersection=n,**d)
                assert computed.keys()==ref.keys()
                for k,v in computed.items():
                    verify('per_seed_'+k,v,ref[k])
                per_seed.append(d)
                if scope=='ID' and group in ('inner','template'):
                    k = 'primary' if group=='inner' else 'template'
                    verify(k,d['E'],info[seed][k])
                    info[seed]['replay_'+k] = d['E']
            ref = summary.pop((scope,group))
            merged = dict(**common,per_seed=n,valid=n*3)
            for k in per_seed[0]:
                z = [r[k] for r in per_seed]
                merged[k] = sum(z) if k.endswith(COUNTS) else np.mean(z)
            assert merged.keys()==ref.keys()
            for k,v in merged.items():
                verify('summary_'+k,v,ref[k])
            results.append(merged)
    assert not perf and not summary and not envelope
    for r in info.values():
        value = (r['replay_template']+r['replay_primary'])/2
        verify('selection',value,r['selection'])
        verify('fixed_selection',value,r['fixed_selection'])
        r['replay_selection'] = value
    return results,env_results


def main():
    assert __debug__ and seeds==(11,29,47) and Q=='uNR' and np.array_equal(FLOORS,o.FLOOR)
    assert len(set(dv))==len(dv)==30 and len(set(sel))==len(sel)==18
    assert set(sel)=={t for t in dv if t.split('_')[2] in ('S1','S2','S3')}
    spec = {s['key']:s for s in rows(S/'02/load_plan.csv') if s['part']=='dev'}
    assert list(spec)==evalkeys and len(spec)==54
    assert evalkeys[:30]==[f'C{j:02d}' for j in range(1,31)]
    assert [evalkeys[i] for i in GROUPS['inner']]==['S350','S650','W200','W400']
    files = ['model03.py','score03.py','effects03.py','checks03.py','learning.csv','runs.csv',
             'performance.csv','summary.csv','envelopes.csv','envelope_summary.csv']
    files += [f'orders/{seed}.npz' for seed in seeds]
    files += [f'runs/B11_{seed}.{ext}' for seed,ext in product(seeds,['json','npz','csv'])]
    files += [f'scores/{t}.csv' for t in dv] + [f'fields/{t}.npz' for t in dv]
    expected = {r['path']:r for r in rows('manifest.csv')}
    for path in files:
        assert (R/path).stat().st_size==int(expected[path]['bytes']) and sha(path)==expected[path]['sha256'], path
    info, weights = checkpoints()
    audit, env, ncrit, nbar = replay(spec, weights)
    case_diffs = dict(gaps)
    gaps.clear()
    summary, env_summary = summarize(audit,env,info)
    primary = []
    for name in ('ID','large','S4','S5'):
        z = [r for (_,_,j),r in audit.items() if j in GROUPS['inner'] and name in (r['cohort'],r['scale'])]
        primary.append(dict(scope=name,count=len(z),**{k:np.mean([r[k] for r in z]) for k in ('E','u','N','R','equil')}))
    table(HERE/'s_replay.csv',audit.values())
    table(HERE/'s_replay_summary.csv',summary)
    table(HERE/'s_replay_envelopes.csv',env)
    dump(HERE/'s_replay.json',dict(passed=True,arm='B11',mode='fixed',training_steps=0,checkpoints=list(info.values()),
         manifest_03_sha256=sha('manifest.csv'),verified_source_files=len(files),dev_graphs=len(dv),keys_per_graph=len(spec),
         rows=len(audit),failed=0,selection_per_seed=612,thresholds=dict(floor_uNR=FLOORS,hit2='norm>floor & e<=0.02',
         hit99='defined R2>=0.99',joint='hit2 and hit99'),tolerance='1e-10 * max(1, abs(original)), IDs/counts exact',
         critical_signed_entries=ncrit,envelope_bar_sign_entries=nbar,envelopes=len(env),envelope_summary=env_summary,
         per_seed_aggregates=3*len(summary),aggregates=len(summary),primary=primary,
         max_abs_key_diffs=case_diffs,max_abs_aggregate_diffs=dict(gaps)))
    print('PASS',len(files),len(audit),len(summary),ncrit,nbar)
    for row in primary:
        print(row)


if __name__=='__main__':
    main()
