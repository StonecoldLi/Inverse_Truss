"""B. Nominal-only response calculation and separate key-level reconciliation."""
from collections import Counter
from statistics import NormalDist
import numpy as np


RULES = ('ge', 'half_mid', 'gt')
SCORES = ('S5', 'drop2', 'WY', 'AY', 'AX')
LIMIT = NormalDist().inv_cdf(.95) + NormalDist().inv_cdf(.80)


def predict(x, G):
    """Compute R=1e6 U |G f| / ||G||. The common mm/N factor cancels."""
    xyz, free = x['xyz_m'], x['free0']
    bar = x['conn0']
    top = np.unique(bar[x['member_role'] == 'upper_chord'])
    topmask = np.zeros(len(xyz), bool)
    topmask[top] = True
    is_top = topmask[free // 3]
    mid = .5 * (xyz.max(axis=0) + xyz.min(axis=0))
    zrows = np.flatnonzero(is_top & (free % 3 == 2))
    yrows = np.flatnonzero(is_top & (free % 3 == 1))
    assert list(x['load_id'][:4]) == ['C06', 'WX', 'WY', 'AY']
    norm = np.linalg.norm(x['F_N'][:, 1])
    # Columns 0:3 stay fixed. Each following pair is ordered (AY, AX).
    F = np.zeros((len(free), 3 + 2 * len(RULES)))
    F[:, :2] = x['F_N'][:, :2]
    F[yrows, 2] = 1.
    for k, axis in enumerate((1, 0)):
        a = xyz[free[zrows] // 3, axis]
        band = np.abs(a - mid[axis]) <= 1.e-12
        pos = a > mid[axis] + 1.e-12
        F[zrows, 3+k] = np.where(a >= mid[axis], -1., 0.)
        F[zrows, 5+k] = np.where(band, -.5, np.where(pos, -1., 0.))
        F[zrows, 7+k] = np.where(pos, -1., 0.)
    norms = np.sqrt((F[:, 2:] ** 2).sum(axis=0))
    lengths = np.linalg.norm(G, axis=1)
    if np.any(norms == 0) or norm == 0 or np.any(lengths <= 0):
        raise ValueError('Degenerate force or operator direction')
    F[:, 2:] *= norm / norms
    if not np.allclose(F[:, 2:4], x['F_N'][:, 2:4], rtol=0, atol=1.e-6):
        raise ValueError('Nominal WY or ge AY does not match frozen design')
    r = abs(G @ F) * (1.e6 * x['U_m_per_N'] / lengths)[:, None]
    if not np.all(np.isfinite(r)):
        raise ArithmeticError('Nonfinite nominal response')
    fit = np.hypot(r[:, 0], r[:, 1])
    out = {'D': fit / (1.25 * np.sqrt(2.))}
    for k, mode in enumerate(RULES):
        wy, ay, ax = r[:, 2], r[:, 3+2*k], r[:, 4+2*k]
        drop = np.hypot(wy, np.hypot(ay, ax))
        for score, y in zip(SCORES, [np.hypot(fit, drop), drop, wy, ay, ax]):
            out[mode + '/' + score] = y
    return out


def _q75(a):
    """Linear interpolation at 3(n-1)/4, no prefilter on D or member class."""
    y = np.sort(a)
    i, rem = divmod(3*(len(y)-1), 4)
    return y[i] if not rem else (y[i]*(4-rem) + y[i+1]*rem) / 4.


def run(pred, m, by, hits, stab):
    issues, errors = [], Counter()

    def bad(key, field, diff):
        issues.append(dict(branch='B', key=str(key), field=field, difference=str(diff)))

    def compare(key, name, a, b, tol=0.):
        delta = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
        worst = float(np.max(delta, initial=0.))
        if not np.isfinite(worst) or worst > tol:
            bad(key, name, worst)
        errors[name] = max(errors[name], worst)

    def index(df, fields, label):
        result = {}
        for rec in df.itertuples(index=False):
            key = tuple(getattr(rec, field) for field in fields)
            if key in result:
                bad(key, label, 'duplicate')
            result[key] = rec
        return result

    # 'strict' is a redundant literal > predicate in v1.1, not a fourth rule.
    rows = index(by[by['mode'] != 'strict'], ['g', 'mode', 'score'], 'by')
    named = index(hits[hits['mode'] != 'strict'], ['g', 'mode', 'score', 'member1'], 'hits')
    cross = index(stab, ['score', 'g', 'member1'], 'stability')
    nrows, nhits, ncross = len(rows), len(named), len(cross)
    counts = {s: {r: Counter() for r in RULES} for s in SCORES}
    summary = {s: Counter() for s in SCORES}
    groups = {s: set() for s in SCORES}
    keep = {r: [] for r in RULES}
    for g, output in pred.items():
        h = m.loc[m.g == g].sort_values('member1')
        n = len(h)
        if not np.array_equal(h.member1.values, np.arange(1, n+1)) or len(output['D']) != n:
            bad(g, 'members', 'inconsistent row keys')
            continue
        compare(g, 'D', output['D'], h.D.values, 1.e-7)
        low = output['D'] < LIMIT
        u = h.U_m_per_N.to_numpy()
        old = low & (u >= _q75(u))
        compare(g, 'low_flags', low, h.low.values)
        compare(g, 'old_flags', old, h.blind_U.values)
        end = (h.role == 'web').to_numpy() & h.end_x.to_numpy()
        for score in SCORES:
            flags = []
            for mode in RULES:
                key = (g, mode, score)
                values = output[mode + '/' + score]
                cut = _q75(values)
                new = low & (values >= cut)
                flags.append(new)
                if mode == 'ge':
                    compare(key, 'ge_um', values, h[score+'_um'].values, 1.e-6)
                    compare(key, 'ge_flags', new, h['blind_'+score].values)
                info = dict(n=n, low=low.sum(), old=old.sum(), new=new.sum(),
                            stay=(new & old).sum(), enter=(new & ~old).sum(),
                            leave=(~new & old).sum(), neither=(low & ~old & ~new).sum(),
                            changed_from_ge=(new != flags[0]).sum())
                counts[score][mode].update({k: int(v) for k, v in info.items()})
                state = rows.pop(key, None)
                if state is None:
                    bad(key, 'by', 'missing')
                else:
                    compare(key, 'cut_um', state.cut_um, cut, 1.e-6)
                    for field, value in info.items():
                        compare(key, field, getattr(state, field), value)
                for i in np.flatnonzero(new):
                    hitkey = key + (int(i+1),)
                    row = named.pop(hitkey, None)
                    if score == 'S5':
                        keep[mode].append(f'G{g}-{i+1}')
                    if row is None:
                        bad(hitkey, 'hits', 'missing')
                        continue
                    compare(hitkey, 'hit_old', row.old, old[i])
                    compare(hitkey, 'hit_um', row.response_um, values[i], 1.e-6)
                    compare(hitkey, 'cut_um', row.cut_um, cut, 1.e-6)
            nrules = np.sum(flags, axis=0)
            for i in np.flatnonzero(nrules):
                key = (score, g, int(i+1))
                rec = cross.pop(key, None)
                summary[score]['union'] += 1
                if rec is None:
                    bad(key, 'stability', 'missing')
                    continue
                compare(key, 'rules', [getattr(rec, r) for r in RULES] + [rec.n_rules],
                        [a[i] for a in flags] + [nrules[i]])
                if bool(end[i]) != bool(np.isfinite(rec.end_web_group1)):
                    bad(key, 'end_web_group1', 'unexpected group assignment')
                if nrules[i] == 3:
                    summary[score]['intersection'] += 1
                    summary[score]['original_U' if old[i] else 'outside_U'] += 1
                    if end[i] and np.isfinite(rec.end_web_group1):
                        summary[score]['end_web'] += 1
                        groups[score].add((int(g), int(rec.end_web_group1)))
    for label, remaining in [('by', rows), ('hits', named), ('stability', cross)]:
        for key in remaining:
            bad(key, label, 'unexpected')
    stable = {s: {k: summary[s][k] for k in ('union','intersection','original_U','outside_U','end_web')}
              for s in SCORES}
    for s in SCORES:
        stable[s]['end_web_groups_from_stability'] = len(groups[s])
    return dict(graph_rows=nrows, hit_rows=nhits, stability_keys=ncross,
                max_abs_difference=dict(errors), migration=counts, S5_members=keep,
                stability=stable), issues
