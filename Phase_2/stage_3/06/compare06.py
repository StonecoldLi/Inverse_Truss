"""06.1A paired diagnostic. Only consumes the roster and recorded predictions' scores."""
from base06 import *

ARMS = ('direct', 'recovered')
CORE = ('E', 'MS', 'u', 'N', 'R')
METRICS = CORE + ('u_RMSE', 'N_RMSE', 'R_RMSE', 'equil', 'constitutive', 'reaction',
                  'critical_MAE', 'z_peak_MAE', 'tension_peak_MAE', 'compression_peak_MAE')
AVERAGES = METRICS + ('u_sq', 'N_sq', 'R_sq')
COUNTS = tuple(q+'_'+suffix for q in Q for suffix in ('near','hit2','hit99','joint','undefined_R2'))
EFFECTS = AVERAGES + tuple(q+'_parent95' for q in CORE)
PERCENT = ('E','u','N','R')
BOOT_SEED, DRAWS = 6101, 2000


def _flag(v):
    n = int(v)
    assert n in (0,1)
    return n


def _block(data, parents, group, keys):
    # Axes: graph, seed, key, method, metric. Keep explicit failures on the roster.
    shape = (len(parents),len(seeds),len(keys),len(ARMS))
    ok = np.zeros(shape,bool)
    values = np.full((*shape,len(AVERAGES)),np.nan)
    counts = np.zeros((*shape,len(COUNTS)),int)
    for i,j,k in np.ndindex(shape[:3]):
        p = parents[i]
        loc = group,p['tag'],str(seeds[j]),keys[k]
        assert loc in data, ('missing key',loc)
        row = data.pop(loc)
        assert all(row[c] == p[c] for c in ('parent','family','scale')), loc
        if 'step' in row:
            assert int(row['step']) == 20000, loc
        for m,arm in enumerate(ARMS):
            ok[i,j,k,m] = _flag(row['valid_'+arm])
            if not ok[i,j,k,m]:
                continue
            v = np.array([float(row[arm+'_'+c]) for c in METRICS])
            assert np.isfinite(v).all() and (v>=0).all(), loc
            sq = v[2:5]**2
            assert np.allclose(v[:2], [v[2:5].mean(),sq.mean()], rtol=1e-12,atol=1e-15), loc
            values[i,j,k,m] = np.r_[v,sq]
            counts[i,j,k,m] = [_flag(row[arm+'_'+c]) for c in COUNTS]
            for err,(near,h2,h99,joint,undefined) in zip(v[2:5],counts[i,j,k,m].reshape(3,5)):
                assert h2 == int(not near and err<=.02) and joint == h2*h99 and not (undefined and h99), loc
        assert _flag(row['common']) == ok[i,j,k].all(), loc
        if 'new_fail' in row:
            assert _flag(row['new_fail']) == (ok[i,j,k,0] and not ok[i,j,k,1]), loc
    return values, counts, ok


def _draws(parents):
    # Sorted parent order and repeatable draws across arms, subgroups and seeds.
    strata = {}
    for i,p in enumerate(parents):
        strata.setdefault((p['family'],p['scale']),[]).append(i)
    if min(map(len,strata.values())) < 2:
        return None
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    return np.column_stack([rng.choice(ids,size=(DRAWS,len(ids))) for ids in strata.values()])


def _summary(values, counts, ok, draws, group, subset, classes):
    common = ok.all(axis=3)
    # Keep the snow/wind split equally weighted, even if an explicit failure occurs.
    # Suppress estimates when a required graph, class or seed has no common key.
    class_means = []
    for label in sorted(set(classes)):
        mask = common & (np.asarray(classes)==label)
        n = mask.sum(axis=2)[...,None,None]
        total = np.where(mask[...,None,None],values,0.).sum(axis=2)
        class_means.append(np.divide(total,n,out=np.full_like(total,np.nan),where=n>0))
    parent = np.mean(class_means,axis=0)
    av = parent.mean(axis=0)
    p95 = np.quantile(parent[...,:len(CORE)],.95,axis=0)
    scores = np.concatenate([av,p95],axis=-1)
    estimable = np.isfinite(scores).all(axis=(1,2))
    quantiles = np.full((len(seeds),2,2,len(CORE)),np.nan)
    for j in range(len(seeds)):
        if estimable[j]:
            keys = values[:,j][common[:,j]]
            quantiles[j] = np.quantile(keys[...,:len(CORE)],[.5,.95],axis=0)
    if draws is not None:
        # Paired parent deltas for means. For the P95, recompute both arm
        # quantiles on the same resample, then subtract. Seed means come last.
        avg_delta = (parent[:,:,0]-parent[:,:,1])[draws].mean(axis=1)
        tail = np.quantile(parent[...,:len(CORE)][draws],.95,axis=1)
        diff = np.concatenate([avg_delta,tail[:,:,0]-tail[:,:,1]],axis=-1)
        diff = np.concatenate([diff,diff.mean(axis=1,keepdims=True)],axis=1)
        ci = np.quantile(diff,[.025,.975],axis=0)
    summary, pairs = [], []
    for j,seed in enumerate((*seeds,'mean')):
        take = slice(None) if seed=='mean' else slice(j,j+1)
        mask = common[:,take]
        a,b0 = ok[:,take].transpose(3,0,1,2)
        ready = bool(estimable[take].all())
        base = dict(group=group,subset=subset,seed=seed,graphs=len(parent),planned=mask.size,
                    direct_valid=int(a.sum()),recovered_valid=int(b0.sum()),common=int(mask.sum()),
                    new_fail=int((a & ~b0).sum()),direct_fail_only=int((~a & b0).sum()),
                    both_failed=int((~a & ~b0).sum()),estimable=int(ready))
        pair = dict(**base,draws=DRAWS if ready and draws is not None else 0)
        arms = scores[take].mean(axis=0)
        pct = quantiles[take].mean(axis=0)
        for m,method in enumerate(ARMS):
            row = dict(**base,method=method,valid=base[method+'_valid'])
            row.update({c:float(arms[m,i]) if ready else '' for i,c in enumerate(EFFECTS)})
            for h,suffix in enumerate(('_median','_P95')):
                row.update({q+suffix:float(pct[h,m,i]) if ready else '' for i,q in enumerate(CORE)})
            flags = counts[:,take,:,m]
            # Own-set counts use planned denominators, with invalid keys non-hits.
            # Report intersection counts separately to allow matched comparisons.
            for i,c in enumerate(COUNTS):
                row[c] = int(flags[...,i].sum())
                row['common_'+c] = int(flags[...,i][mask].sum())
            summary.append(row)
        for i,c in enumerate(EFFECTS):
            before,after = map(float,arms[:,i])
            delta = before-after
            pair['direct_'+c] = before if ready else ''
            pair['recovered_'+c] = after if ready else ''
            pair['delta_'+c] = delta if ready else ''
            pair['gain_'+c] = delta/before if ready and before>1e-12 else ''
            if c in PERCENT or (c.endswith('_parent95') and c.split('_')[0] in PERCENT):
                pair['delta_'+c+'_pp'] = 100*delta if ready else ''
            pair['lo_'+c],pair['hi_'+c] = ci[:,j,i] if ready and draws is not None else ('','')
        pairs.append(pair)
    return summary, pairs


def _decision(pairs):
    main, template = 'ID_inner','dev_template'
    lookup = {(x['group'],x['seed']):x for x in pairs if x['subset']=='all'}
    primary = lookup[main,'mean']
    guards = dict(template_E=(template,'E'),template_N=(template,'N'),parent_P95=(main,'E_parent95'))
    coverage = {name:{k:lookup[name,'mean'][k] for k in
                      ('planned','direct_valid','recovered_valid','common','new_fail','estimable')}
                for name in (main,template)}
    result = dict(diagnostic_only=True,endpoint='ID_inner arithmetic E, direct minus same-weight recovery',
                  seeds=seeds,coverage=coverage,
                  bootstrap=dict(draws=DRAWS,seed=BOOT_SEED,unit='paired parent within family x scale',
                                 uncertainty='fixed models, parent variation only'))
    gains = [lookup[main,s]['gain_E'] for s in seeds]
    ratios = {k:lookup[g,'mean']['gain_'+q] for k,(g,q) in guards.items()}
    conditions = dict(no_new_failures=all(not r['new_fail'] for r in coverage.values()),
                      all_required_classes=all(r['estimable'] for r in coverage.values()),
                      relative_defined='' not in gains+list(ratios.values()))
    if conditions['all_required_classes'] and conditions['relative_defined']:
        med = float(np.median(gains))
        improved = sum(g>0 for g in gains)
        degradation = {k:-v for k,v in ratios.items()}
        conditions.update(median_gain=med>=.05,improved=improved>=2,
                          **{k:v<=.05 for k,v in degradation.items()})
        lo,hi = primary['lo_E'],primary['hi_E']
        result.update(gain=gains,median_gain=med,improved=improved,degradation=degradation,
                      delta_pp=primary['delta_E_pp'],ci_low_pp=100*lo,ci_high_pp=100*hi,
                      D=all(conditions.values()),interval_supports_improvement=bool(lo>0))
    else:
        result.update(D=None if conditions['no_new_failures'] else False,interval_supports_improvement=None)
    result.update(conditions=conditions,failed=[k for k,v in conditions.items() if not v])
    return result


def summarize(rows, roster):
    data = keyed(rows,'group','tag','seed','key')
    assert len(data)==sum(groups.values())*len(seeds)
    assert {r['group'] for r in roster}==set(groups)
    keyed(roster,'group','tag')
    keyed(roster,'group','parent')
    summary, pairs = [], []
    for g,target in groups.items():
        parents = sorted((p for p in roster if p['group']==g),key=lambda p:(p['family'],p['scale'],p['tag']))
        keys = inner if g.endswith('_inner') else templates
        assert len(keys)*len(parents)==target and all(int(p['count'])==len(keys) for p in parents)
        draws = _draws(parents)
        assert (draws is None)==(g=='train_template')
        values,counts,ok = _block(data,parents,g,keys)
        for subset in (('all','S','W') if g.endswith('_inner') else ('all',)):
            idx = [k for k,v in enumerate(keys) if subset=='all' or v.startswith(subset)]
            s,p = _summary(values[:,:,idx],counts[:,:,idx],ok[:,:,idx],draws,g,subset,[keys[k][0] for k in idx])
            summary.extend(s)
            pairs.extend(p)
    assert not data
    return summary,pairs,_decision(pairs)


def main():
    plan = js('plan.json')
    assert plan['boot_seed']==BOOT_SEED and plan['groups']==groups and plan['roster_sha']==sha(ROOT/'roster.csv')
    summary,pairs,d = summarize(read('recovery_checks.csv'),read('roster.csv'))
    table('compare_summary.csv',summary)
    table('paired_changes.csv',pairs)
    dump('diagnostic_D.json',d)
    print('06.1A only. Descriptive D',d['D'],d['failed'])


if __name__=='__main__':
    main()
