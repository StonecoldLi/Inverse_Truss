"""06.2 evidence review. Only archived training traces, logs and paired development scores.

Run from 06 with python -B review/energy_review.py. A second run checks identical CSV bytes.
"""
import csv
import hashlib
import io
import json
from math import fsum, isclose, sqrt
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SEEDS = (11, 29, 47)
if not __debug__:
    raise RuntimeError("Keep Python assertions enabled")


def parse(buf):
    return list(csv.DictReader(io.StringIO(buf.decode('utf-8-sig'))))


def registry(name, digest):
    buf = (ROOT / name).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == digest, name
    return {r['path']: r for r in parse(buf)}


ENERGY = registry('manifest_062.csv', '32959c6a4aff7e01f2b7a3b9381731ee7dee7a8c4f51f084f281290bbfaa4288')
HARD = registry('manifest_B.csv', '6e6dd65ef60af3c785fc41747bed4bd78df2aa74cba65f32fcaae94e59dedd55')


def archived(name):
    hard = name.startswith('hard_B/')
    p = name if hard else 'energy_062/' + name
    item = (HARD if hard else ENERGY)[p]
    buf = (ROOT / p).read_bytes()
    assert len(buf) == int(item['bytes']) and hashlib.sha256(buf).hexdigest() == item['sha256'], p
    return buf


def write(name, rows):
    dest = OUT / f'energy_{name}.csv'
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode('utf-8-sig')
    if dest.exists():
        assert dest.read_bytes() == data, dest
    else:
        with dest.open('xb') as f:
            f.write(data)


def trace_counts(stage, trace, seed, lam, a):
    raw, scaled, total = a.T
    neg = np.flatnonzero(total < 0)
    return dict(stage=stage, trace=trace, seed=seed, lambda_value=lam, steps=len(a),
                pi_J_negative=int(sum(raw < 0)), pi_scaled_negative=int(sum(scaled < 0)),
                opposite_signs=int(sum(np.sign(raw)*np.sign(scaled) < 0)),
                raw_negative_scaled_positive=int(sum((raw < 0) & (scaled > 0))),
                raw_positive_scaled_negative=int(sum((raw > 0) & (scaled < 0))),
                either_zero=int(sum((raw == 0) | (scaled == 0))), total_negative=len(neg),
                mean_pi_J=fsum(raw)/len(a), mean_pi_scaled=fsum(scaled)/len(a),
                first_negative_total_step=int(neg[0]+1) if len(neg) and trace else '',
                minimum_total=float(min(total)), minimum_total_step=int(total.argmin()+1) if trace else '')


def signs():
    summary, examples = [], []
    for stage, file, settings in [('pilot', 'screen.csv', [(11, v) for v in (0., .001, .01, .1)]),
                                  ('formal', 'runs.csv', [(s, .001) for s in SEEDS])]:
        blocks = []
        for k, ((seed, lam), info) in enumerate(zip(settings, parse(archived(file)), strict=True)):
            stem = f'pilot/arm_{k}' if stage == 'pilot' else f'runs/energy_{seed}'
            assert int(info['seed']) == seed and float(info['lambda_value']) == lam
            n = 1000 if stage == 'pilot' else 20000
            trace = stem + '_trace.npz'
            buf = archived(trace)
            assert hashlib.sha256(buf).hexdigest() == info['trace_sha']
            with np.load(io.BytesIO(buf), allow_pickle=False) as z:
                fields = z['fields'].tolist()
                assert len(fields) == len(set(fields))
                train = z['train']
                assert train.shape == (n, len(fields)) and np.isfinite(train).all()
                a = train[:, [fields.index(q) for q in ('pi_J', 'pi_scaled', 'total')]]
                l0 = train[:, fields.index('L0')]
            assert np.array_equal(l0 + lam * a[:, 1], a[:, 2])
            buf = archived(stem + '.csv')
            assert hashlib.sha256(buf).hexdigest() == info['log_sha']
            for i, (batch, line) in enumerate(zip(a.reshape(-1, 100, 3), parse(buf), strict=True)):
                assert (i+1)*100 == int(line['step'])
                assert int(line['negative_pi']) == sum(batch[:, 1] < 0)
                assert int(line['negative_total']) == sum(batch[:, 2] < 0)
            stats = trace_counts(stage, 'energy_062/'+trace, seed, lam, a)
            assert stats['pi_scaled_negative'] == int(info['negative_pi'])
            assert stats['total_negative'] == int(info['negative_total'])
            summary.append(stats)
            for i in np.flatnonzero(np.sign(a[:, 0])*np.sign(a[:, 1]) < 0):
                examples.append(dict(stage=stage, trace='energy_062/'+trace, seed=seed, lambda_value=lam,
                                     step=i+1, index0=i, pi_J=a[i, 0], pi_scaled=a[i, 1],
                                     L0=l0[i], total=a[i, 2]))
            blocks.append(a)
        summary.append(trace_counts(stage, '', 'all', 'all' if stage == 'pilot' else .001, np.vstack(blocks)))
    assert len(examples) == sum(r['opposite_signs'] for r in summary if r['trace'])
    return summary, examples


def validation():
    # Same denominator as audit062.rel. Only aggregation changes.
    report = json.loads(archived('gate.json'))
    review = parse(archived('audit.csv'))
    cases = [dict(line=i, **r) for i, r in enumerate(parse(archived('sign.csv')), 2)]
    assert len(cases) == 54 and len(review) == len({r['tag'] for r in review}) == 9
    rows = []
    for metric, x, y in [('raw_diff', 'raw_J', 'explicit_J'), ('shifted_diff', 'gap_J', 'shifted_J')]:
        per_graph = []
        for r in review:
            subset = [a for a in cases if (a['tag'], a['seed']) == (r['tag'], r['seed'])]
            assert len(subset) == 6 and {a['key'] for a in subset} == {'C06','W+X','S300','W450','L_patch_1','L_point_2'}
            lhs = [float(a[x]) for a in subset]
            rhs = [float(a[y]) for a in subset]
            vector = sqrt(fsum((a-b)**2 for a, b in zip(lhs, rhs)))/max(1e-14, sqrt(fsum(b*b for b in rhs)))
            assert isclose(vector, float(r[metric]), rel_tol=1e-12, abs_tol=1e-27)
            by_key = [abs(a-b)/max(1e-14, abs(b)) for a, b in zip(lhs, rhs)]
            peak = subset[by_key.index(max(by_key))]
            per_graph.append(dict(metric=metric, graphs=1, loads=6, vector_max=vector, vector_tag=r['tag'],
                                  scalar_max=max(by_key), scalar_tag=peak['tag'], scalar_key=peak['key'],
                                  sign_csv_line=peak['line'], lhs_J=peak[x], rhs_J=peak[y]))
        top = max(per_graph, key=lambda r: r['vector_max'])
        assert isclose(top['vector_max'], report['checks'][metric], rel_tol=1e-12)
        rows += per_graph + [dict(max(per_graph, key=lambda r: r['scalar_max']), graphs=9, loads=54,
                                  vector_max=top['vector_max'], vector_tag=top['vector_tag'])]
    return rows


def tradeoffs():
    paired = [dict(line=i, **r) for i, r in enumerate(parse(archived('evaluation/physics_pairs.csv')), 2)]
    assert len(paired) == len({(r['tag'], r['key'], r['seed']) for r in paired}) == 1980
    for r in paired:
        assert (r['step'], r['index0'], r['distribution'], r['slots'], r['state']) == ('20000','199','S','H+','H')
        assert all(r[x] == '1' for x in ('valid_direct','valid_hard','valid_potential','common'))
        assert r['new_fail'] == '0' and float(r['lambda_hard']) == 0 and float(r['lambda_potential']) == .001
        for method in ('hard','potential'):
            e = sum(float(r[method+'_'+q]) for q in 'uNR') / 3
            assert isclose(e, float(r[method+'_E']), rel_tol=1e-12)
            gap = float(r[method+'_Pi_J'])-float(r['Pi_FE_J'])
            assert isclose(gap, float(r[method+'_dPi_J']), rel_tol=1e-10, abs_tol=1e-10)
    tally, selected = [], []
    for group, n, graphs in [('ID_inner',216,18),('dev_template',1620,18),('large_inner',144,12)]:
        group_rows = [r for r in paired if r['group'] == group]
        for seed in [*SEEDS, 'all']:
            rs = [r for r in group_rows if seed == 'all' or int(r['seed']) == seed]
            plan = n if seed == 'all' else n//3
            assert len(rs) == plan and len({r['parent'] for r in rs}) == graphs
            a = np.array([[float(r['hard_'+k])-float(r['potential_'+k]) for k in ('dPi_J','equil','E')] for r in rs])
            assert np.isfinite(a).all()
            d, eq, e = a.T
            both = (d > 0) & (eq > 0)
            bad = both & (e < 0)
            tally.append(dict(group=group, seed=seed, parents=graphs, planned=plan, common=len(rs),
                              dPi_down=sum(d > 0), equil_down=sum(eq > 0), E_down=sum(e > 0),
                              both_physical_down=sum(both), both_down_E_up=sum(bad)))
            if seed == 'all':
                for i in np.flatnonzero(bad):
                    r = rs[i]
                    selected.append(dict(physics_pairs_csv_line=r['line'],
                        **{k:r[k] for k in ('group','tag','parent','key','seed','force_sha')},
                        **{m+'_'+q:r[m+'_'+q] for m in ('hard','potential') for q in ('dPi_J','equil','u','N','R','E')}))
    return tally, selected


def costs():
    rs = parse(archived('training_costs.csv'))
    assert len(rs) == 13
    out = []
    for m, src in [('direct',None), ('hard','hard_B/pool_b.json'), ('potential','pool.json')]:
        rows = [r for r in rs if r['stage'] == 'formal' and r['method'] == m]
        assert sorted(int(r['seed']) for r in rows) == list(SEEDS) and all(int(r['steps']) == 20000 for r in rows)
        for seed in [*SEEDS, 'mean']:
            by_seed = [r for r in rows if seed == 'mean' or int(r['seed']) == seed]
            train, valid, fit = [fsum(float(r[k]) for r in by_seed)/len(by_seed) for k in ('train_s','validation_s','fit_job_s')]
            assert fit >= train+valid
            out.append(dict(method=m, seed=seed, jobs=len(by_seed), train_s=train, validation_s=valid,
                            train_plus_validation_s=train+valid, fit_job_s=fit, other_job_s=fit-(train+valid),
                            pool_wall_s=json.loads(archived(src))['wall_s'] if src and seed == 'mean' else ''))
    return out


if __name__ == '__main__':
    counts, steps = signs()
    diffs = validation()
    pairs, counterexamples = tradeoffs()
    jobs = costs()
    for label, rows in [('signs', counts), ('sign_steps', steps), ('validation', diffs), ('tradeoffs', pairs),
                        ('counterexamples', counterexamples), ('costs', jobs)]:
        write(label, rows)
    print('Energy review verified. 64,000 steps, 54 audit cases, 1,980 paired keys and 9 formal jobs.')
