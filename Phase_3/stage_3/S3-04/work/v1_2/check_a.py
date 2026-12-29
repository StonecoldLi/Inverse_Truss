"""K3-04 A. Array-only cross-check of the two matching ledgers by original keys."""
from collections import Counter
from statistics import NormalDist

import numpy as np


ORDER = (25, 32, 33, 26, 27, 28, 29, 30, 31, 34)
FEATURES = ('length_m', 'area_m2', 'angle_deg', 'near_support_m')
CONTROLS = ('inner_web', 'lower_chord')
STAR = NormalDist().inv_cdf(.95) + NormalDist().inv_cdf(.8)


def run(m, f, match):
    """Return summary and keyed mismatches. Unmatched calipers stay in the denominator."""
    issues = []
    maxima = dict(distance_sd=0., component_sd=0., feature=0., gap_m=0., expected_low=0.)

    def issue(key, message):
        issues.append(dict(step='A', key=str(key), error=message))

    def index(frame, cols, name):
        result = {}
        for row in frame.itertuples(index=False):
            key = tuple(getattr(row, c) for c in cols)
            if key in result:
                issue(key, name+' duplicate key')
            result[key] = row
        return result

    def compare(rec, key, col, value, kind=None):
        old = getattr(rec, col)
        if kind is None:
            ok = old == value
        else:
            diff = abs(float(old)-float(value))
            maxima[kind] = max(maxima[kind], diff)
            ok = diff <= (1e-12 if kind == 'expected_low' else 1e-8)
        if not ok:
            issue(key, f'{col} stored {old}, calculated {value}')

    ledger = index(f, ('g', 'end_member1', 'control'), 'v1.0')
    details = index(match, ('g', 'member1'), 'v1.1')
    uses = {k: Counter() for k in CONTROLS}
    stats = {k: Counter() for k in CONTROLS}
    tied = []
    # Each row in bounds is one anchor. Do not pool candidates when computing
    # the uniform expected number of low controls across anchors.
    bounds = {'exact': [], 'within_1e_10': []}
    graph_rows = []
    for g in ORDER:
        graph = m.loc[m.g == g].sort_values('member1')
        ids = graph.member1.to_numpy(dtype=int)
        if (not len(ids) or not np.array_equal(ids, np.arange(1, len(ids)+1))
                or not np.array_equal(ids, 1+graph.member0.to_numpy())):
            issue(g, 'unexpected member keys')
            continue
        gap = graph[['a_x_gap_m', 'b_x_gap_m']].min(axis=1).to_numpy()
        end = gap <= 1.e-6
        low = graph.D.to_numpy() < STAR
        mismatch = ((end != graph.end_x.to_numpy()) | (low != graph.low.to_numpy())
                    | (np.abs(gap - graph.x_gap_m.to_numpy()) > 1.e-8))
        for i in np.flatnonzero(mismatch):
            issue((g, int(ids[i])), 'end, end distance, or low indicator')
        web = graph.role.to_numpy() == 'web'
        anchors = np.flatnonzero(web & end)
        x = graph[list(FEATURES)].to_numpy(dtype=float).T
        sd = np.std(x, axis=1, ddof=0)
        sd[np.ptp(x, axis=1) == 0] = 0.
        totals = dict(g=g, anchors=len(anchors), anchor_low=int(low[anchors].sum()))
        for group, mask in zip(CONTROLS, (~end & web, graph.role.to_numpy() == 'lower_chord')):
            pool = np.flatnonzero(mask)
            if not len(pool):
                issue((g, group), 'missing control pool')
                continue
            # Reconstruct an anchor-by-candidate matrix one feature at a time.
            # Distance and caliper tests use geometry only.
            d2 = np.zeros((len(anchors), len(pool)))
            largest = np.zeros_like(d2)
            for column, s in zip(x, sd):
                if s > 0:
                    delta = np.subtract.outer(column[anchors], column[pool])/s
                    d2 += np.square(delta)
                    largest = np.maximum(largest, np.abs(delta))
            best = d2.min(axis=1)
            exact = d2 == best[:, None]
            caliper = largest <= .5
            # Pool columns follow ascending original number.
            positions = exact.argmax(axis=1)
            picked = pool[positions]
            full = int(caliper[np.arange(len(picked)), positions].sum())
            totals[group+'_supported'] = full
            totals[group+'_pool_in_caliper_sum'] = int(caliper.sum())
            uses[group].update((g, int(j)) for j in ids[picked])
            stats[group].update(anchors=len(anchors), supported=full,
                                no_supported_candidate=int((~caliper.any(axis=1)).sum()),
                                exact_tied=int((exact.sum(axis=1)>1).sum()),
                                selected_low=int(low[picked].sum()))
            for r, (i, j, pos) in enumerate(zip(anchors, picked, positions)):
                key = (g, int(ids[i]), group)
                rec = ledger.pop(key, None)
                cand = pool[exact[r]]
                if rec is None:
                    issue(key, 'missing v1.0 row')
                else:
                    for col, value in dict(end_member0=i, control_member0=j,
                        control_member1=ids[j], pool_n=len(pool), matched=True,
                        ties=len(cand), pool_in_caliper=caliper[r].sum(),
                        supported=caliper[r, pos], uses=uses[group][(g, int(ids[j]))],
                        end_low=low[i], control_low=low[j]).items():
                        compare(rec, key, col, value)
                    compare(rec, key, 'euclidean_sd', np.sqrt(best[r]), 'distance_sd')
                    compare(rec, key, 'max_abs_sd', largest[r, pos], 'distance_sd')
                    for name, values, s in zip(FEATURES, x, sd):
                        step = (values[i]-values[j])/s if s else 0.
                        compare(rec, key, 'sd_'+name, s, 'feature')
                        compare(rec, key, 'diff_sd_'+name, step, 'component_sd')
                        compare(rec, key, 'end_'+name, values[i], 'feature')
                        compare(rec, key, 'control_'+name, values[j], 'feature')
                if group != 'inner_web':
                    continue
                wider = pool[np.sqrt(d2[r]) <= np.sqrt(best[r])+1.e-10]
                for label, candidates in (('exact', cand), ('within_1e_10', wider)):
                    y = low[candidates]
                    bounds[label].append((y.all(), y.mean(), y.any()))
                first = bool(gap[j] <= gap[pool].min()+1.e-8)
                closest = bool(gap[j] <= gap[cand].min()+1.e-8)
                if len(cand)>1:
                    tied.append((gap[j], gap[cand], best[r] == 0., first, closest))
                rec = details.pop(key[:2], None)
                if rec is None:
                    issue(key, 'missing v1.1 row')
                    continue
                for col, value in dict(chosen1=ids[j], options=len(cand), zero=best[r]==0.,
                    chosen_low=int(low[j]), first_in_ties=closest, first_in_graph=first,
                    candidates1=' '.join(str(n) for n in ids[cand])).items():
                    compare(rec, key, col, value)
                compare(rec, key, 'mean_low', low[cand].mean(), 'expected_low')
                compare(rec, key, 'chosen_gap_m', gap[j], 'gap_m')
                compare(rec, key, 'mean_gap_m', gap[cand].mean(), 'gap_m')
                compare(rec, key, 'min_gap_m', gap[cand].min(), 'gap_m')
        graph_rows.append(totals)
    for rows, version in ((ledger, 'v1.0'), (details, 'v1.1')):
        for key in rows:
            issue(key, 'unexpected row in '+version)
    selected = np.array([r[0] for r in tied])
    means = np.array([r[1].mean() for r in tied])
    pooled = np.concatenate([r[1] for r in tied]) if tied else np.array([])
    for group in CONTROLS:
        stats[group].update(unique_controls=len(uses[group]),
                            max_uses=max(uses[group].values(), default=0))
    ranges = {}
    for mode, data in bounds.items():
        if data:
            a,b,c = np.asarray(data, dtype=float).sum(axis=0)
            ranges[mode] = dict(anchors=len(data), minimum=int(a), mean=float(b), maximum=int(c))
    detail = dict(tied=len(tied), zero=int(sum(r[2] for r in tied)),
                  closer_than_pool_mean=int((selected+1.e-8 < means).sum()),
                  first_in_graph=sum(r[3] for r in tied), first_in_ties=sum(r[4] for r in tied),
                  pooled_rows=len(pooled), **{name:float(np.median(v)) if len(v) else None
                    for name,v in [('selected_median_m',selected),('median_of_pool_means_m',means),
                                   ('pooled_median_m',pooled)]})
    for key, actual, expected in [('anchors',sum(a['anchors'] for a in graph_rows),500),
                                  ('matched_rows',len(f),1000),('matching_rows',len(match),500),
                                  ('tied',len(tied),464),('zero',detail['zero'],455),
                                  ('pooled_rows',len(pooled),10429)]:
        if actual != expected:
            issue(key, f'expected {expected}, calculated {actual}')
    return dict(checked_pairs=len(f), anchor_low=sum(a['anchor_low'] for a in graph_rows),
                controls={k:dict(v) for k,v in stats.items()}, ties=detail,
                bounds=ranges, by_graph=graph_rows, max_abs={k:float(v) for k,v in maxima.items()},
                n_issues=len(issues)), issues
