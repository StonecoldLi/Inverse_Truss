"""A-only replay after physical renumbering. No labels, grading or holdout."""
from match import *


def permute(x, seed):
    rng = np.random.default_rng(seed)
    nn, nm = len(x['node_ids']), len(x['member_ids'])
    # New row -> original row. Change IDs independently of both row orders.
    nodes, bars = rng.permutation(nn), rng.permutation(nm)
    back = np.argsort(nodes)
    y = {k: x[k][nodes] for k in ('xyz_m', 'ball_mass_kg', 'other_mass_kg')}
    for k in ('member_role', 'length_m', 'area_m2', 'E_Pa', 'density_kg_m3',
              'nu', 'outer_diameter_m', 'wall_m'):
        y[k] = x[k][bars]
    y['gravity_m_s2'] = x['gravity_m_s2'].copy()
    y['node_ids'] = np.array(['p'+str(i) for i in rng.permutation(nn)])
    y['member_ids'] = np.array(['b'+str(i) for i in rng.permutation(nm)])
    y['connectivity'] = back[x['connectivity'][bars, ::-1]]
    y['force'] = x['force'][:, nodes]
    y['pick'] = back[x['pick']]
    for k in ('free', 'fixed'):
        ix = x[k]
        y[k] = np.sort(3 * back[ix // 3] + ix % 3)
    ni, bi = canonical(x, y)
    need(np.array_equal(ni, back) and np.array_equal(bi, np.argsort(bars)), 'inverse')
    need(actions(y) == actions(x) and np.array_equal(nodes[y['pick']], x['pick']), 'actions')
    # Rebuild in new order. The only pinned derived field is the noise scale.
    tr = Truss(y)
    errors = {k: float(np.max(np.abs(v - x[k]))) for k, v in
              [('base', tr.base), ('T', tr.T[bi]), ('rho', tr.rho[bi]), ('sigma', tr.sigma)]}
    need(errors['sigma'] < 1e-12 and errors['base'] < 1e-8 and
         errors['T'] < 1e-8 and errors['rho'] < 1e-9, errors)
    y.update(base=tr.base, T=tr.T, rho=tr.rho, sigma=x['sigma'].copy())
    return y, ni, bi, errors


def mapped_readings(key, x, y, ni):
    noise, n = spec(key, x)
    obs = data('visible/' + key + '.npz')
    before = accept(x, obs, n, noise, obj('visible/bindings.json')[key])
    # Bind only the permitted change of names after checking the source packet.
    lut = dict(zip(x['node_ids'], y['node_ids'][ni]))
    moved = dict(obs, nodes=np.array([lut[q] for q in obs['nodes']]))
    after = accept(y, moved, n, noise, seal(moved))
    need(np.array_equal(before, after), key + ' observations')
    return after


def audit_batch(g, key, seed, x, y, ni, bi, errors, files, requested, cuts, replay, failures):
    noise, n = spec(key, x)
    zz = mapped_readings(key, x, y, ni)
    count = len(zz)
    fname = 'submitted/' + key + '_A.npz'
    need(hashfile(fname) == files[fname], 'A hash')
    initial = data(fname)
    need(all(len(a) == count for a in initial.values()), 'A rows')
    original, changed = flat(x, n, noise), flat(y, n, noise)
    new_to_old = np.argsort(bi)
    requested_n = int(noise != 'none') * count
    action_equal = np.ones(count, bool)
    triggered = 0
    if requested_n:
        req = 'requests/' + key + '.npz'
        need(hashfile(req) == requested[key], 'request hash')
        actions0 = data(req)['action']
        need(actions0.shape == (count, 3), 'request rows')
        triggered = int((actions0[:, 0] >= 0).sum())
        skip = 0 if key.endswith('_cal') else 512
        coins = streams(g, 3).random((count+skip, 2))[skip:]
        extra = proposals(y, noise)
    first_equal, top_equal = np.zeros((2, count), bool)
    scores, gaps, delta_r, delta_d, norms = np.zeros((5, count))
    selected = np.full(count, -1, dtype=int)
    groups = np.zeros(count, int)
    for j, z in enumerate(zz):
        r0, h0 = project(original, x['rho'], z)
        r, h = project(changed, y['rho'], z)
        norm = np.linalg.norm(z)
        norms[j] = norm
        a = match(r, h, norm)
        # Even an unreported over-budget first group must be identical.
        old = set(np.flatnonzero(r0 <= r0.min() + tau(norm)))
        new = set(new_to_old[np.flatnonzero(r <= r.min() + tau(norm))])
        k = int(initial['group'][j])
        top = initial['top'][j]
        first_equal[j] = (old == new and len(old) == k == a['group'] and
                          (k > 3 or set(top[:k]) == old))
        top_equal[j] = set(top[top >= 0]) == set(new_to_old[a['top'][a['top'] >= 0]])
        delta_r[j] = np.max(abs(r0 - r[bi]))
        delta_d[j] = np.max(abs(h0 - h[bi]))
        scores[j], gaps[j], groups[j] = a['score'], a['gap'], a['group']
        if requested_n:
            choices = choose(a, y, extra, coins[j])
            selected[j] = choices[0]
            action_equal[j] = np.array_equal(choices, actions0[j])

    # Reapply the predeclared calibration rule in the transformed coordinates.
    # Also report strict re-use of the original numeric cutoff: the calibration
    # sample at position 488 is exactly on the boundary in its own coordinates.
    base_cut = new_cut = 0.
    if requested_n:
        ck = g + '_' + noise + '_A'
        if key.endswith('_cal'):
            need(count == 512 and sorted(initial['score'])[487] == cuts[ck], 'calibration')
            replay[ck] = float(np.sort(scores)[487])
        base_cut, new_cut = cuts[ck], replay[ck]
        need(abs(base_cut - new_cut) < 1e-7, 'cutoff shift')
    need(np.array_equal(norms, initial['d0']), 'observation norm')
    eligible = gaps > tau(norms)
    alarms = eligible & (scores > new_cut)
    frozen = eligible & (scores > base_cut)
    boundary = np.flatnonzero(frozen != initial['alarm'])
    refuse = (groups == 0) | (alarms & (groups > 3))
    tests = dict(alarm=(alarms == initial['alarm']), first=first_equal, top=top_equal,
                 refusal=(refuse == initial['refuse']), action=action_equal,
                 residual=delta_r < 1e-7, amplitude=delta_d < 1e-7)
    passed = np.logical_and.reduce(list(tests.values()))
    for j in np.flatnonzero(~passed):
        failures.append(dict(batch=key, index0=int(j), failed='|'.join(k for k, ok in tests.items() if not ok[j]),
                             delta_r=delta_r[j], delta_d=delta_d[j],
                             original_action=int(actions0[j, 0]) if requested_n else '',
                             new_action=int(selected[j]) if requested_n else ''))
    return dict(batch=key, seed=seed, points=n, rows=count, passed=int(passed.sum()),
                same_alarm=int(tests['alarm'].sum()), same_first=int(first_equal.sum()),
                same_top=int(top_equal.sum()), same_refusal=int(tests['refusal'].sum()),
                action_rows=requested_n, triggered=triggered,
                same_actions=int(action_equal.sum()) if requested_n else 0,
                max_dr=float(delta_r.max()), max_dd=float(delta_d.max()),
                max_score_change=float(np.max(abs(scores-initial['score']))),
                cut=base_cut, replay_cut=new_cut, frozen_cut_alarm_changes=len(boundary),
                frozen_cut_indices0='|'.join(map(str, boundary)),
                **{'err_'+k: v for k,v in errors.items()})


def main():
    index = obj('submitted/index.json')
    for k in ('packet.py', 'match.py', 'physics.py', 'identify.py',
              'pin.json', 'visible/bindings.json', 'requests/issued.json'):
        need(hashfile(k) == index['source'][k], k)
    cal = 'submitted/calibration.json'
    need(hashfile(cal) == index['files'][cal], 'submitted calibration')
    cuts = obj(cal)
    requested = obj('requests/issued.json')['files']
    rows, failures, replay = [], [], {}
    for i, g in enumerate(G):
        seed = 211271 + i
        x = trusted(g)
        y, ni, bi, errors = permute(x, seed)
        for key in names(g):
            rows.append(audit_batch(g, key, seed, x, y, ni, bi, errors, index['files'],
                                    requested, cuts, replay, failures))
    for name, records, fields in (
            ('permutation', rows, list(rows[0])),
            ('permutation_failures', failures,
             'batch index0 failed delta_r delta_d original_action new_action'.split())):
        # Identical replay is allowed, but never change an existing receipt.
        import io
        buf = io.StringIO(newline='')
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
        target = path('validation/' + name + '.csv')
        content = buf.getvalue().encode('utf-8-sig')
        if target.exists():
            need(target.read_bytes() == content, name + ' prior receipt differs')
        else:
            with target.open('xb') as f:
                f.write(content)
    totals = {k: sum(v[k] for v in rows) for k in
              ('rows','passed','action_rows','triggered','same_actions','frozen_cut_alarm_changes')}
    return dict(**totals, failed=len(failures), max_dr=max(v['max_dr'] for v in rows),
                max_dd=max(v['max_dd'] for v in rows), code=hashfile('permutation.py'))
