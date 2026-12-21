"""06.3 offline scoring. Only the seven fixed development examples and templates.

Run after timing. No solves, inference, selection or cost measurements here.
One physical trial per graph + load, one model observation per additional seed.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from base06 import A, Q, b, dump, floors, keyed, norm, np, read, seeds, sha, table, templates
from engineering06 import collect
from operators06 import diff, mechanics, metrics

OUT = HERE / 'accuracy'
TAGS = [f'dev_F1_S{i}_01' for i in range(1, 6)] + ['dev_C1_S5_01', 'dev_C2_S5_01']
ARMS = dict(lu=(0,), direct=seeds, hard=seeds, potential=seeds)
WORK = dict(all=templates, c06=['C06'])
ROUTES = ('full', 'basis')
TOL = 1.e-10
PHYS = ('equil', 'constitutive', 'reaction')
ERRORS = ('E', *Q)
HITS = [q + '_' + k for q in (*Q, 'all') for k in ('hit2', 'hit99', 'joint')]
MEASURES = (*ERRORS, *PHYS, *(q + '_RMSE' for q in Q), 'critical_mean_signed',
            'critical_MAE', 'z_peak_MAE', 'tension_peak_MAE', 'compression_peak_MAE')


def physical(x, ops, F, P):
    _, An, Kcf, Kff = ops
    f = F[:, x['free']]
    u = P[0].T
    return dict(equil=norm((Kff @ u).T - f, axis=1) / np.maximum(norm(f, axis=1), 1.e-12),
                constitutive=diff(P[1], (An @ u).T, floors[1]),
                reaction=diff(P[2], (Kcf @ u).T - F[:, x['fixed']], floors[2]))


def evaluate(x, ids, keys, ops, F, Y, P, info):
    assert all(y.shape == p.shape and p.dtype == np.float64 for y, p in zip(Y, P))
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        stats = metrics(Y, P)
        stats.update(physical(x, ops, F, P))
    ok = np.logical_and.reduce([np.isfinite(z) for z in stats.values()])
    # Invalidate all channels on a bad key, including engineering hit counts.
    clean = [np.where(ok[:, None], a, np.nan) for a in P]
    peaks, env, critical = collect(x, ids, keys, Y, clean, info)
    for i, row in enumerate(peaks):
        assert row['valid'] == ok[i]
        row['force_sha'] = b.digest(F[i])
        if not ok[i]:
            row.update(reason='nonfinite prediction or metric', **dict.fromkeys(HITS, 0))
            continue
        row.update({k: z[i].item() for k, z in stats.items()})
        for q, y in zip(Q, Y):
            row[q + '_norm'] = norm(y[i])
            r2 = ''
            if not row[q + '_undefined_R2']:
                r2 = 1. - (row[q + '_abs'] / norm(y[i] - y[i].mean())) ** 2
            row[q + '_R2'] = r2
            assert row[q + '_hit99'] == (r2 != '' and r2 >= .99)
        for k in ('_hit2', '_hit99', '_joint'):
            row['all' + k] = min(row[q + k] for q in Q)
    return peaks, env, critical


def check_old(rows, prior, source):
    """Fixed-20k replay only. Selector scores and other keys are excluded."""
    method = rows[0]['method']
    prefix = '' if source == '03' else method + '_'
    deltas = defaultdict(list)
    for r in rows:
        old = prior[r['tag'], r['key'], str(r['seed'])]
        assert old['step'] == '20000'
        if prefix:
            assert old['index0'] == '199' and old['force_sha'] == r['force_sha']
            assert old['valid_' + method] == '1' and old['distribution'] == 'S'
        else:
            assert old['valid'] == '1'
        if not r['valid']:
            continue
        for k in (*ERRORS, *PHYS, *(q + '_RMSE' for q in Q)):
            ref = float(old[prefix + k])
            deltas[k].append(abs(r[k] - ref) / max(1., abs(ref)))
        for k in HITS:
            if not k.startswith('all_'):
                assert r[k] == int(old[prefix + k])
    return {'matched': len(deltas['E']), **{k: max(v) for k, v in deltas.items() if v}}


def compare(lhs, rhs):
    """Per-key relative discrepancy of two prediction paths."""
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        a = np.array([diff(l, r, floor) for l, r, floor in zip(lhs, rhs, floors)])
    valid = np.isfinite(a).all(0)
    return {q: max(v[valid]) if valid.any() else '' for q, v in zip(Q, a)} | dict(matched=int(valid.sum()))


def envelopes(info, raw):
    for sign in ('tension', 'compression'):
        part = [v for v in raw if v['sign'] == sign]
        eligible = [v for v in part if v['eligible']]
        valid = int(all(v['valid'] for v in part))
        hits = sum(v['control_hit'] for v in eligible)
        yield dict(**info, sign=sign, bars=len(part), eligible=len(eligible), valid=valid,
                   control_hits=hits, control_rate=hits/len(eligible) if eligible else '',
                   tied=sum(v['ties'] > 1 for v in eligible),
                   MAE_N=np.mean([v['abs_error_N'] for v in eligible]) if valid and eligible else '')


def grouped(rows, cols):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in cols)].append(r)
    for key, items in groups.items():
        yield dict(zip(cols, key)), items


def summarize(meta, rows):
    shared = [r for r in rows if r['common']]
    result = dict(**meta, planned=len(rows), valid=sum(r['valid'] for r in rows), common=len(shared),
                  new_fail=sum(r['new_fail_vs_lu'] for r in rows))
    result.update({k: sum(r[k] for r in rows) for k in HITS})
    for k in (*ERRORS, *PHYS):
        if shared:
            vals = [r[k] for r in shared]
            result[k + '_median'], result[k + '_P95'] = np.quantile(vals, [.5, .95])
            result[k + '_max'] = max(vals)
    graphs = [g for _, g in grouped(shared, ['tag'])]
    if graphs and len(graphs) == len({r['tag'] for r in rows}):
        for k in MEASURES:
            vals = [np.mean([r[k] for r in g]) for g in graphs]
            result[k + '_mean'] = np.mean(vals)
            if k in ERRORS and len(graphs) > 1:
                result[k + '_graph_P95'] = np.quantile(vals, .95)
    return result


def summary_tables(rows):
    graph, total = [], []
    for meta, part in grouped(rows, ['work', 'route', 'method']):
        for name, group in [({}, part), *grouped(part, ['tag'])]:
            dst = graph if name else total
            units = [summarize(meta | name | seed, rs) for seed, rs in grouped(group, ['seed'])]
            dst.extend(units)
            # Equal mean of seed-specific statistics. Counts retain all seed observations.
            if len(units) == 3:
                mean = dict(**meta, **name, seed='mean')
                for k in units[0]:
                    if k not in mean and all(k in v for v in units):
                        vals = [v[k] for v in units]
                        mean[k] = sum(vals) if k in ['planned', 'valid', 'common', 'new_fail', *HITS] else np.mean(vals)
                dst.append(mean)
    return graph, total


def paired(rows):
    """Descriptive paired deltas. One parent per stratum, hence no bootstrap or D."""
    by = keyed(rows, 'work', 'route', 'method', 'tag', 'seed', 'key')
    for meta, part in grouped(rows, ['work', 'route', 'tag']):
        for seed in seeds:
            for ref, test in [('direct', 'hard'), ('direct', 'potential'), ('hard', 'potential')]:
                def get(method, k):
                    return by[meta['work'], meta['route'], method, meta['tag'], seed, k]
                pairs = [(get(ref, k), get(test, k)) for k in WORK[meta['work']]]
                common = [(a, c) for a, c in pairs if a['common'] and c['common']]
                r = dict(**meta, seed=seed, reference=ref, candidate=test,
                         planned=len(pairs), common=len(common),
                         new_fail=sum(a['valid'] and not c['valid'] for a, c in pairs))
                for k in ERRORS:
                    if common:
                        old, new = np.mean([[a[k], c[k]] for a, c in common], axis=0)
                        r[k + '_delta_pp'] = 100 * (old - new)
                        r[k + '_g'] = (old - new) / old if old > 1.e-12 else ''
                yield r


def path(tag, method, seed, work, route):
    return HERE / 'pred' / tag / f'{method}_{seed}_{work}_{route}.npz'


def score():
    plan = [(t, m, s, w, r) for t in TAGS for m in ARMS
            for s, w, r in product(ARMS[m], WORK, ROUTES)]
    missing = [p for p in plan if not path(*p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(plan)} missing, comparison paused: {missing}')
    hist = keyed((r for r in read('energy_062/evaluation/physics_pairs.csv')
                  if r['tag'] in TAGS and r['key'] in templates), 'tag', 'key', 'seed')
    assert len(hist) == 270 and {k[0] for k in hist} == set(TAGS[:3])
    rows, replay, env, checks, sources = [], [], [], [], []
    for tag in TAGS:
        assert tag in b.dv
        x, ids = b.dev.inputs(tag, templates), b.dev.ids(tag)
        truth = b.dev.targets(tag, templates)
        Y = [truth[q] for q in Q]
        F = x['F']
        assert all(np.isfinite(a).all() for a in [*Y, F])
        ops = mechanics(x)
        fe = physical(x, ops, F, Y)
        assert max(np.max(v) for v in fe.values()) < TOL
        checks.append(dict(tag=tag, check='02_reference', matched=len(templates),
                           **{k: np.max(v) for k, v in fe.items()}))
        base = keyed((r for r in read(A / 'scores' / f'{tag}.csv')
                      if r['arm'] == 'B11' and r['mode'] == 'fixed' and r['key'] in templates),
                     'tag', 'key', 'seed')
        assert len(base) == 90
        for method, ss in ARMS.items():
            for seed in ss:
                unit = dict(tag=tag, method=method, seed=seed)
                vectors = {}
                for work, route in product(WORK, ROUTES):
                    info = dict(**unit, work=work, route=route)
                    p = path(tag, method, seed, work, route)
                    sources.append(dict(**info, sha256=sha(p)))
                    pred = b.load(p)
                    P = vectors[work, route] = [pred[q] for q in Q]
                    keys = WORK[work]
                    indices = [templates.index(k) for k in keys]
                    cases, members, critical = evaluate(x, ids, keys, ops, F[indices],
                                                        [y[indices] for y in Y], P, info)
                    rows.extend(cases)
                    if work == 'all':
                        env.extend(envelopes(info, members))
                        if route == 'full':
                            # C06 is also the sixth key here. Keep the large files once.
                            stem = f'{tag}/{method}_{seed}'
                            table(OUT / 'critical' / (stem + '.csv.gz'), critical)
                            table(OUT / 'members' / (stem + '.csv.gz'), members)
                            if method == 'direct':
                                replay.append(dict(**unit, source='03', **check_old(cases, base, '03')))
                            if method != 'lu' and tag in TAGS[:3]:
                                replay.append(dict(**unit, source='062', **check_old(cases, hist, '062')))
                for w in WORK:
                    checks.append(dict(**unit, check='basis_vs_full', work=w,
                                       **compare(vectors[w, 'basis'], vectors[w, 'full'])))
                for route in ROUTES:
                    idx = templates.index('C06')
                    checks.append(dict(**unit, check='c06_vs_all', route=route,
                                       **compare(vectors['c06', route], [a[[idx]] for a in vectors['all', route]])))
    assert len(rows) == 4340 and len(sources) == len(plan) == 280 and len(env) == 280
    for _, group in grouped(rows, ['work', 'tag', 'key']):
        assert len(group) == 20
        lu = {r['route']: r['valid'] for r in group if r['method'] == 'lu'}
        complete = int(all(r['valid'] for r in group))
        for r in group:
            r.update(common=complete, new_fail_vs_lu=int(lu[r['route']] and not r['valid']))
    for _, group in grouped(env, ['tag', 'sign']):
        complete = int(all(r['valid'] for r in group))
        for r in group:
            r.update(common=complete)
    graphs, summary = summary_tables(rows)
    table(OUT / 'predictions.csv', sources)
    table(OUT / 'cases.csv', rows)
    table(OUT / 'envelopes.csv', env)
    table(OUT / 'by_graph.csv', graphs)
    table(OUT / 'summary.csv', summary)
    table(OUT / 'paired.csv', list(paired(rows)))
    table(OUT / 'consistency.csv', checks)
    table(OUT / 'replay.csv', replay)

    failures = [r for r in rows if not r['valid']]
    maxima = dict(
        FE_reference=max(r[k] for r in checks if r['check'] == '02_reference' for k in PHYS),
        LU_accuracy=max((r[k] for r in rows if r['valid'] and r['method'] == 'lu' for k in (*Q, *PHYS)), default=None),
        recovery=max((r[k] for r in rows if r['valid'] and r['method'] in ('hard','potential')
                      for k in ('constitutive', 'reaction')), default=None),
        basis_vs_full=max((r[k] for r in checks if r['check'] == 'basis_vs_full' and r['matched'] for k in Q), default=None),
        c06_vs_all=max((r[k] for r in checks if r['check'] == 'c06_vs_all' and r['matched'] for k in Q), default=None),
        replay=max((r[k] for r in replay if r['matched'] for k in (*ERRORS, *PHYS, *(q + '_RMSE' for q in Q))), default=None))
    counts = {f"{src}_{m}": sum(r['matched'] for r in replay if r['source'] == src and r['method'] == m)
              for src, m in [('03', 'direct'), ('062', 'direct'), ('062', 'hard'), ('062', 'potential')]}
    passed = (not failures and list(counts.values()) == [630, 270, 270, 270]
              and all(v is not None and v < TOL for v in maxima.values()))
    report = dict(passed=bool(passed), tags=TAGS, requests={k:len(v) for k,v in WORK.items()},
                  physical_keys=210, c06_overlap=7, tolerance=TOL, maxima=maxima,
                  old_score_counts=counts, failed=failures,
                  score_units='Each workload and route separate. LU seed=0. mean averages seed statistics but sums counts.',
                  common='All methods, seeds and routes must succeed for each graph/load/request.',
                  precision='FP64. Crosschecks use L2 with channel floors or abs(delta)/max(1,abs(old_score)).',
                  engineering='all/full critical and envelope detail only. Both routes separately scored. SI units.',
                  script_sha=sha(__file__))
    dump(OUT / 'checks.json', report)
    print(report)
    assert passed, 'Inspect failed keys and implementation checks. Stop comparison.'


if __name__ == '__main__':
    score()
