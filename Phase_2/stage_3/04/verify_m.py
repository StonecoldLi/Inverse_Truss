"""Independent 04.2 fixed-step check, explicit local gates and full K assembly.
Only the 30 template and four inner keys enter this audit. No fitting or CI here.
"""
from replay_s import HERE, R, Q, sha, read, rows, dv, sel, dev, np, seeds, prediction, graph, scores, dump
from model03 import select

TEMPLATE = [f'C{i:02d}' for i in range(1,31)]
INNER = ['S350','S650','W200','W400']
KEYS = TEMPLATE+INNER
METRICS = ['E','u','N','R','equil']


def fixed_weights():
    plan = read(HERE/'train_plan.json')
    assert plan['model']=='B11' and plan['library']=='H+' and plan['seeds']==list(seeds)
    assert plan['model_sha']==sha('model03.py') and plan['steps']==20000
    assert plan['selection_keys']==KEYS and plan['validation']==sel and plan['weights']==[.5,.5]
    assert read(HERE/'s_replay.json')['passed'] and read(HERE/'gate04.json')['passed']
    assert plan['gate']==sha(HERE/'gate04.json')
    weights, verify = {}, {}
    for s in seeds:
        stem = HERE/'runs'/f'M_{s}'
        rec = read(stem.with_suffix('.json'))
        hist = rows(stem.with_suffix('.csv'))
        old = read(f'runs/B11_{s}.json')
        log, = [r for r in rows(HERE/'runs.csv') if r['distribution']=='M' and int(r['seed'])==s]
        assert rec['arm']=='M' and rec['seed']==s and rec['fixed']==rec['steps']==rec['measured_steps']==20000
        assert all(log[k]==str(v) for k,v in rec.items())
        assert rec['weights_sha']==sha(stem.with_suffix('.npz'))
        assert rec['init_global']==old['init_global'] and rec['init_local']==old['init_local']
        assert rec['source_order_sha']==old['order_sha']
        assert [int(r['step']) for r in hist]==list(range(100,20001,100))
        assert all(r['valid']=='612' and r['arm']=='M' and int(r['seed'])==s for r in hist)
        assert float(hist[-1]['selection'])==rec['fixed_selection']
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            assert int(z['step'])==20000
            arr = [z[f'w{i}'] for i in range(9)]
            assert all(len(a)==200 and np.isfinite(a[199]).all() for a in arr)
            weights[s] = [a[199].copy() for a in arr]
        verify[s] = dict(seed=s, weights_sha=rec['weights_sha'], step=20000, index0=199,
                         template=float(hist[-1]['template']), inner=float(hist[-1]['primary']),
                         selection=rec['fixed_selection'])
    return weights,verify


def evaluate(weights):
    z = [r for r in rows(HERE/'s_replay.csv') if r['key'] in KEYS]
    ref = {(r['tag'],int(r['seed']),r['key']):r for r in z}
    assert len(z)==len(ref)==3060 and all(r['arm']=='B11' and r['valid']=='1' and
           r['mode']=='fixed' and r['step']=='20000' for r in z)
    X = {}
    for t in dv:
        v = select if t in sel else dev
        x = v.inputs(t,KEYS)
        truth = v.targets(t,KEYS)
        ids = v.ids(t)
        y = [truth[q] for q in Q]
        crit = np.argsort(-abs(y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*y[1].shape[1]))]
        G = graph(x)
        for s in seeds:
            p = prediction(x,G,x['F'],weights[s],explicit=True)
            assert all(a.shape==b.shape and np.isfinite(a).all() for a,b in zip(p,y))
            calc,_ = scores(x,ids,y,p,crit)
            base = [ref.pop((t,s,k)) for k in KEYS]
            for q in Q:
                assert all(int(r[q+'_near'])==b for r,b in zip(base,calc[q+'_near']))
                np.testing.assert_allclose([float(r[q+'_norm']) for r in base],calc[q+'_norm'],rtol=1e-12)
            X[t,s,'S'] = np.array([[float(r[k]) for k in METRICS] for r in base])
            X[t,s,'M'] = np.column_stack([calc[k] for k in METRICS])
            assert all(np.isfinite(X[t,s,b]).all() for b in ('S','M'))
    assert not ref
    return X


def summarize(X,verify):
    out = {}
    for scope,tags in [('large',[t for t in dv if t not in sel]),('ID',sel)]:
        assert len(tags)==(12 if scope=='large' else 18)
        out[scope] = {}
        for group,idx in [('inner',slice(30,34)),('template',slice(0,30))]:
            per_seed = []
            for s in seeds:
                r = dict(seed=s)
                for arm in ('S','M'):
                    data = np.stack([X[t,s,arm][idx] for t in tags])
                    parents = data.mean(1)
                    r[arm] = dict(zip(METRICS,parents.mean(0)))
                    for k in ('E','N'):
                        r[arm][k+'_parent95'] = np.quantile(parents[:,METRICS.index(k)],.95)
                r['g'] = (r['S']['E']-r['M']['E'])/r['S']['E']
                per_seed.append(r)
                if scope=='ID':
                    verify[s][group+'_diff'] = r['M']['E']-verify[s][group]
                    assert abs(verify[s][group+'_diff'])<1e-10
            mean = {a:{k:np.mean([r[a][k] for r in per_seed]) for k in per_seed[0][a]} for a in ('S','M')}
            out[scope][group] = dict(planned=3*len(tags)*data.shape[1],common=3*len(tags)*data.shape[1],
                                     seeds=per_seed,mean=mean)
    for s in seeds:
        v = verify[s]
        v['selection_diff'] = .5*(v['template']+v['template_diff']+v['inner']+v['inner_diff'])-v['selection']
        assert abs(v['selection_diff'])<1e-10
    return out


def main():
    weights,verify = fixed_weights()
    out = summarize(evaluate(weights),verify)
    g = [r['g'] for r in out['large']['inner']['seeds']]
    losses = {}
    for scope,grp,key in [('large','template','E'),('large','template','N'),('large','inner','E_parent95'),
                          ('ID','template','E'),('ID','inner','E')]:
        means = out[scope][grp]['mean']
        losses[scope+'_'+grp+'_'+key] = means['M'][key]/means['S'][key]-1
    core = dict(g=g,median_g=np.median(g),improved=int(sum(v>0 for v in g)),
                deterioration=losses,guard_pass=all(v<=.05 for v in losses.values()))
    core['passes_before_CI'] = bool(core['median_g']>=.05 and core['improved']>=2 and core['guard_pass'])
    dump(HERE/'m_check.json',dict(verified=True,fixed=20000,planned=3060,common=3060,new_failures=0,
         mode='explicit gates, assembled K, 34 open keys, no CI',checkpoints=list(verify.values()),
         D_core=core,results=out))
    print(core)
    for scope in out:
        for group in out[scope]:
            print(scope,group,out[scope][group]['mean'])
    print('max selection diff',max(abs(r['selection_diff']) for r in verify.values()))


if __name__=='__main__':
    main()
