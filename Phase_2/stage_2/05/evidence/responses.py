"""Rebuild response and increment summaries from 04's public scalar scores."""
from collections import defaultdict
from itertools import product
from sources import group, mean, records, require, same, table, unique

SEEDS = ('11', '29', '47')
MAIN = {'LU', 'Classic_T20_0', 'Classic_eps6_0'} | {
    f'{m}_{s}' for m in ('0aH_130','0aP_130','0bH_130','0bP_130','1aP_130','1bP_130',
                         'recover','Arm2_T20','Arm2_eps6') for s in SEEDS}
EXTRA = {f'0aP_{d}87_{s}' for s in SEEDS for d in ('mixed', 'small')}
TANGENTS = {m for m in MAIN if 'eps6' not in m}
FAMILIES = ('C1','C2','F1')
SCALES = ('S1','S2','S3','S4','S5')
COMBOS = {f'H__reconstructed_combo__C{i:02d}' for i in range(1,31)}
BASIS = {'H__basis__'+c for c in ('D','Lr','S_full','S_half','W+X','W-X','W+Y','W-Y')}
ANCHORS = BASIS | {'H__direct_combo__C06'}
POINT = 'H__ood_direct__point_Z'


def method(model):
    return 'LU' if model == 'LU' else model.rsplit('_',1)[0]


def arm(config):
    if config == 'LU':
        return 'Exact-FE'
    if config.startswith('Arm2'):
        return 'Arm-2'
    if config.startswith('Classic'):
        return 'Classic-PCG'
    if config == 'recover':
        return 'Arm-0a (recovery control)'
    return 'Arm-'+config[:2]


def strata(r):
    sc = r['scale']
    return ('all', sc, 'ID' if sc in SCALES[:3] else 'OOD', r['family'])


def expectation(tag, lock):
    if tag in lock['C']:
        keys = {POINT, 'support__direct_combo__C06'}
        if '_F1_' not in tag:
            keys |= {a+'__'+b for a,b in product(('rise095','rise105'), ('direct_combo__C06','probe__fixed_C06'))}
        return {('C',m,k) for m,k in product(MAIN,keys)}, set()
    states = {a+b for a,b in product('MAG','123')}
    if tag in lock['E']:
        states |= {'region_M','region_G'}
    damage = {a+'__'+b for a,b in product(states, ('direct_combo__C06','basis__W+X'))}
    healthy = MAIN | EXTRA if tag.split('_')[2] in SCALES[2:] else MAIN
    jobs = {(g,m,k) for g,keys in [('A',COMBOS),('D',{POINT}),('anchor',ANCHORS)] for m,k in product(healthy,keys)}
    return jobs | {('E',m,k) for m,k in product(MAIN,damage)}, set(product(MAIN,damage,'uNR'))


def panels(r):
    g, m, key, state = (r[k] for k in ('group','model','key','state'))
    if g == 'A':
        if m in MAIN:
            yield 'A'
            yield 'A24' if int(key[-2:]) <= 24 else 'A6'
        if r['scale'] in SCALES[2:] and m.startswith('0aP_'):
            yield 'B'
    if g == 'D' and m in MAIN:
        yield 'D'
    if g == 'C':
        if state in ('support','H'):
            yield 'C_support' if state == 'support' else 'C_new'
        else:
            yield 'C_'+state+('_fixed' if 'fixed' in key else '_follow')
    if g == 'E':
        yield 'E_'+('region' if state.startswith('region') else 'single')+'_'+state.split('_')[-1][0]


def case_pass(tag, lock):
    cases = records(f'04/cases/{tag}.csv')
    pairs = records(f'04/pairs/{tag}.csv') if tag in lock['test'] else []
    c, p = expectation(tag,lock)
    require(unique(cases,'group','model','key').keys() == c, ('response keys', tag))
    require(unique(pairs,'model','key','q').keys() == p, ('increment keys', tag))
    by = unique(cases,'model','key')
    for r in cases+pairs:
        require([r['tag'],r['family'],r['scale']] == [tag,*tag.split('_')[1:3]], tag)
    for r in cases:
        require(r['state'] == r['key'].split('__')[0] and r['method'] == method(r['model'])
                and r['seed'] == ('0' if r['model'] == 'LU' else r['model'].split('_')[-1]), 'case metadata')
        # Existing batch has no failed total. A new failure must stop an old all-complete summary.
        require(r['valid'] == '1', ('incomplete',tag,r['model'],r['key']))
        if 'eps6' in r['method']:
            require(max(float(r[k]) for k in ('residual','equil')) <= 1e-6
                    and abs(float(r['residual'])-float(r['equil'])) < 1e-9, 'convergence')
        for q, floor in zip('uNR',lock['floors']):
            same(float(r['abs_'+q])/max(float(r['truth_'+q]), floor),r[q], 'response norm')
        same(mean(r[q] for q in 'uNR'),r['E'],'channel mean')
    for r in pairs:
        q, m, key = r['q'], r['model'], r['key']
        h = by[m, 'H__'+key.split('__',1)[1]]
        d = by[m,key]
        state, _, case = key.split('__')
        require(r['mechanism'] == state.split('_')[-1][0] and r['case'] == case and
                (r['role']=='region') == state.startswith('region'), 'pair label')
        require(r['eligible'] == h['valid'] == d['valid'] == '1','pair eligibility')
        same(max(lock['signal']['uNR'.index(q)],.001*float(h['truth_'+q])),r['tau'],'signal floor')
        den, err = float(r['norm_true']), float(r['absolute'])
        strong = den > float(r['tau'])
        require(int(r['strong']) == strong and int(r['win']) == (strong and err < den), 'pair result')
        same(err/den if strong else None,r['relative'],'pair ratio')
        r['method'] = method(m)
        r['scope'] = 'region' if r['role'] == 'region' else 'single'
    for v in group(pairs,'key','q').values():
        require(len(group(v,'members','d','role','strong','norm_true','tau')) == 1, 'mismatched target')
    return cases, pairs


def totals(bins):
    source = unique(records('04/tables/ABCD.csv'),'panel','subset','method')
    out = []
    default = {'A':'C01-C30','A24':'C01-C24','A6':'C25-C30','B':'C01-C30','D':'point_Z','C_new':'point_Z'}
    for (panel,load,subset,m), v in sorted(bins.items()):
        by = group(v,'tag')
        seed_count = len(group(v,'model'))
        require(all(len(group(a,'model')) == seed_count for a in by.values()),'missing seed')
        row = dict(arm=arm(m), method=m, panel=panel, subset=subset,
                   mechanism=panel[-1] if panel.startswith('E_') else 'H',
                   load=load or default.get(panel, 'C06|W+X' if panel.startswith('E_') else 'C06'),
                   parents=len(by), loads=len(v)//seed_count, seeds=seed_count, executions=len(v),
                   failed=sum(x['valid']=='0' for x in v))
        for q in 'EuNR':
            row[q] = mean(mean(r[q] for r in g) for g in by.values())
            if q != 'E':
                for k in ('pass2_', 'pass99_', 'near_'):
                    row[k+q] = sum(int(r[k+q]) for r in v)
        if not load:
            ref = source.pop((panel, subset, m))
            for k in row:
                if k in ref and k not in ('panel','method','subset'):
                    same(row[k],ref[k],(panel,subset,m,k))
        out.append(row)
    require(not source,'unmatched ABCD rows')
    return table('totals',out)


def increments(pairs):
    source = unique(records('04/tables/E_increment.csv'),'panel','method','q')
    bins = defaultdict(list)
    for r in pairs:
        m, q, mode, case = [r[k] for k in ('method','q','mechanism','case')]
        panel = 'region' if r['scope'] == 'region' else ('A' if mode == 'A' else 'MG')
        bins[panel,'all','all','all',m,q].append(r)
        for subset in ('all',r['scale']):
            bins[panel,mode,case,subset,m,q].append(r)
    out = []
    for (panel,mode,case,subset,m,q),v in sorted(bins.items()):
        seeds = len(group(v,'model'))
        strong = [r for r in v if int(r['strong'])]
        ok = [r for r in strong if int(r['eligible'])]
        weak = [r for r in v if not int(r['strong'])]
        parents = group(ok,'tag')
        row = dict(arm=arm(m), method=m, panel=panel, subset=subset, mechanism=mode, load=case, q=q,
                   parents=len(group(v,'tag')), strong_parents=len(parents), pairs_per_seed=len(v)//seeds,
                   strong_per_seed=len(strong)//seeds, seeds=seeds, total=len(v), failed=len(v)-sum(int(r['eligible']) for r in v),
                   strong=len(strong),valid=len(ok),wins=sum(int(r['win']) for r in v),
                   relative=mean(mean(r['relative'] for r in a) for a in parents.values()), weak=len(weak),
                   weak_abs_parent=mean(mean(r['absolute'] for r in a) for a in group(weak,'tag').values()),
                   weak_abs=mean(r['absolute'] for r in weak), unit='m' if q=='u' else 'N',
                   d_min=min(float(r['d']) for r in v),d_max=max(float(r['d']) for r in v))
        if mode == 'all':
            ref = source.pop((panel,m,q))
            for k in ('seeds','total','strong','valid','failed','wins','weak_abs'):
                same(row[k],ref[k],(panel,m,q,k))
            same(row['strong_parents'],ref['n'],'strong parents')
            same(row['relative'],ref['value'],'strong error')
        out.append(row)
    require(not source,'unmatched E_increment rows')
    return table('pairs',out)


def responses(lock):
    bins, pairs = defaultdict(list), []
    n = eps6 = 0
    require(set(lock['selection']) == {m for m in MAIN|EXTRA if m[:1] in ('0','1')}, 'frozen weights')
    for tag in lock['test']+lock['C']:
        rows, local = case_pass(tag,lock)
        n += len(rows)
        pairs += local
        for r in rows:
            eps6 += int('eps6' in r['method'])
            for panel in panels(r):
                loads = ('',r['key'].split('__')[-1]) if r['group']=='E' else ('',)
                for load, subset in product(loads, strata(r)):
                    bins[panel,load,subset,r['method']].append(r)
    require((n,eps6,len(pairs)) == (78900,9688,70200), 'execution counts')
    return dict(cases=n, failed=0, eps6=eps6, pair_channels=len(pairs), total_rows=totals(bins),
                pair_rows=increments(pairs), matched_ABCD=1743, matched_E_increment=108)
