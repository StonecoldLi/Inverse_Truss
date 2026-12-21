"""Post-submission diagnostics only. No observations or fitted responses enter geometry."""
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
BANDS = ("near_health", "near_competitor", "separated")
RATES = (.10, .25, .50, .80)
SIZES = {"C2": (336, 72, 8), "F1": (432, 120, 12)}
NOISES = ("main", "fixed")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def records(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    require(len(rows) > 0, name)
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(d0, d1):
    return BANDS[0] if d0 <= 1 else BANDS[1] if d1 <= 1 else BANDS[2]


def fit_other(graph, z, points, noise):
    """Exact distance to every other member under a shared loss, d in [0,.8].

    In whitened observation space the single-bar curve is a line segment.
    Project the target onto a unit vector and clamp to the observable length.
    Evaluate the residual as a vector, even for near-coincident candidates.
    """
    ids, roles = z['member_ids'].astype(str), z['member_role'].astype(str)
    rho = z['rho']
    sigma = z['sigma'][:2] if noise == "main" else np.full(2, .01)
    t = (z['T'][:, :points, :2] / (np.sqrt(2.) * sigma)).reshape(len(ids), -1)
    require(np.isfinite(t).all() and min(sigma) > 0 and np.min(1 - .8*rho) > 1e-8,
            (graph, points, noise, "domain"))
    length = np.linalg.norm(t, axis=1)
    unit = np.divide(t, length[:, None], out=np.zeros_like(t), where=length[:, None] > 0)
    bound = .8 / (1 - .8 * rho)
    reach = length * bound
    for d in RATES:
        targets = t * (d / (1 - d * rho))[:, None]
        projection = targets @ unit.T
        for i, y in enumerate(targets):
            d0 = np.linalg.norm(y)
            tau = 1e-7 + 1e-10 * d0
            coord = np.clip(projection[i], 0, reach)
            q = np.linalg.norm(y - unit * coord[:, None], axis=1)
            require(q[i] <= tau, (graph, points, noise, ids[i], d, "self"))
            q[i] = np.inf
            d1 = q.min()
            other = np.flatnonzero(q <= d1 + tau)
            # The right endpoint or zero is legal, also for an unobservable bar.
            amp = np.divide(coord[other], length[other], out=np.zeros(len(other)),
                            where=length[other] > 0)
            est = np.clip(amp / (1 + rho[other] * amp), 0, .8)
            check = np.linalg.norm(y - t[other] * (est / (1 - rho[other]*est))[:, None], axis=1)
            require(d1 <= d0 + tau and len(other) and np.max(abs(check-q[other])) < 1e-10,
                    (graph, points, noise, ids[i], d, "inverse amplitude"))
            yield dict(graph=graph, points=points, noise=noise, member=ids[i], d=d,
                       band=group(d0, d1), D0=d0, D1=d1,
                       nearest="|".join(ids[other]), nearest_d="|".join(str(v) for v in est),
                       role=roles[i], series="main" if d <= .25 else "strong",
                       nearest_n=len(other), near_zero=int(reach[i] <= 1e-7),
                       equiv_within_tol=int(d1 <= tau), health_within_tol=int(d0 <= tau),
                       D1_over_D0=d1 / d0 if d0 else "", max_norm=reach[i],
                       sigma_C06_mm=sigma[0], sigma_WX_mm=sigma[1])


def key(r):
    return (r['graph'], int(r['points']), r['noise'], r['member'], float(r['d']))


def check_prior(index):
    previous = [r for r in records(ROOT.parent / "T02-A/cases.csv") if r['scope'] == "main"]
    require(len(previous) == len({(r['member'], float(r['d'])) for r in previous}) == 672,
            "T02-A main denominator")
    checks = []
    for old in previous:
        m, d = old['member'], float(old['d'])
        r = index["C2", 72, "main", m, d]
        err0, err1 = (abs(float(old[q]) - r[q]) for q in ('D0', 'D1'))
        old_alt = dict(zip(old['nearest'].split('|'), map(float, old['nearest_d'].split('|'))))
        new_alt = dict(zip(r['nearest'].split('|'), map(float, r['nearest_d'].split('|'))))
        require(old_alt.keys() == new_alt.keys(), (m, d, "closest competitor changed"))
        er = max(abs(old_alt[k] - new_alt[k]) for k in old_alt)
        require(max(err0, err1, er) <= 1e-7 and old['band'] == r['band'] and old['role'] == r['role'],
                (m, d, "baseline mismatch"))
        checks.append(dict(row=old['row'], member=m, d=d, role=r['role'], band=r['band'],
                           nearest=r['nearest'], abs_D0=err0, abs_D1=err1, abs_nearest_d=er,
                           passed=1))
    write("reference_check.csv", checks)
    require(Counter(r['band'] for r in checks) == dict(zip(BANDS, (300,60,312))), "strata")
    return {k: float(max(r[k] for r in checks)) for k in ('abs_D0','abs_D1','abs_nearest_d')}


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for graph, (n, full, sparse) in SIZES.items():
        with np.load(ROOT / "registry" / (graph + ".npz"), allow_pickle=False) as z:
            require(len(set(z['member_ids'])) == n and z['T'].shape == (n, full, 4)
                    and len(set(z['pick'])) == full and z['rho'].shape == (n,),
                    graph + " topology")
            for noise in NOISES:
                for points in (full, sparse):
                    rows.extend(fit_other(graph, z, points, noise))
    index = {key(r): r for r in rows}
    require(len(rows) == len(index) == 12288, "distance universe")
    baseline = check_prior(index)
    levels, changes = defaultdict(list), defaultdict(list)
    for r in rows:
        graph, n, ns, m, d = key(r)
        full = SIZES[graph][1]
        orig = index[graph, full, "main", m, d]
        matched = index[graph, full, ns, m, d]
        for val in ('D0', 'D1'):
            require(r[val] <= matched[val] + 1e-7, (key(r), "nested layout", val))
        r.update(original_band=orig['band'], full_band=matched['band'],
                 changed_neighbor=int(r['nearest'] != matched['nearest']))
        levels[graph, n, ns, d].append(r)
        if n != full:
            for base in (('main',) if ns == 'main' else ('main', 'fixed')):
                changes[graph, ns, d, base].append(r)
    write("distances.csv", rows)
    summary, migration = [], []
    for (g, n, ns, d), a in levels.items():
        summary.append(dict(graph=g, points=n, noise=ns, d=d, states=len(a),
                            **{k: sum(r['band']==k for r in a) for k in BANDS},
                            median_D0=np.median([r['D0'] for r in a]),
                            median_D1=np.median([r['D1'] for r in a]),
                            min_D0=min(r['D0'] for r in a), min_D1=min(r['D1'] for r in a),
                            near_zero=sum(r['near_zero'] for r in a),
                            health_within_tol=sum(r['health_within_tol'] for r in a),
                            equiv_within_tol=sum(r['equiv_within_tol'] for r in a),
                            tied_nearest=sum(r['nearest_n'] > 1 for r in a),
                            changed_neighbor=sum(r['changed_neighbor'] for r in a)))
    for (g, ns, d, base), a in changes.items():
        full, sparse = SIZES[g][1:]
        for b in BANDS:
            bins = [r for r in a if r['original_band' if base == 'main' else 'full_band'] == b]
            dest = Counter(r['band'] for r in bins)
            migration.append(dict(graph=g, full=full, sparse=sparse, d=d,
                                  full_noise=base, sparse_noise=ns, full_band=b,
                                  states=len(bins), **{k:dest[k] for k in BANDS}))
    write("distance_summary.csv", summary)
    write("migration.csv", migration)
    result = dict(rows=len(rows), groups=len(summary), prior_keys=672, max_difference=baseline,
                  C2_main_sparse=[r for r in summary if r['graph']=='C2' and r['noise']=='main'
                                  and r['points']==8])
    return result
