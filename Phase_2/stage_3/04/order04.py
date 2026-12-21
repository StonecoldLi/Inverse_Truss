"""04.1 只读复算 03 旧批序。将 H+ 逐位置按 M 母组、真实键映射到独立训练索引。"""
import re
import sys
from base04 import (R, S, Counter, np, sha, read, js, table, dump, pack, load,
                    old, tags, healthy, keys, shared, families, quota)
from view04 import View

sys.path.insert(0, str(S / '03'))
import engine03 as engine

SEEDS = (11, 29, 47)
N = 6500


def roster():
    split = read(R / 'scale_split.csv')
    design = js(R / 'design.json')
    assert design['split'] == sha(S / '00/split_plan.csv')
    assert design['slots'] == sha(S / '03/healthy_slots.csv')
    new = [f'train_{f}_S{k}_{j:02d}' for k in (4, 5)
           for f, n in zip(families, quota[k-1]) for j in range(1, n+1)]
    assert [a['seat_id'] for a in design['seats']] == new
    assert len(split) == len(design['mapping']) == 130 and tags == engine.tr
    assert len({a['M_parent'] for a in split}) == 130
    xkeys = read(S / '02/held_design.csv')
    X = {a['seat_id'] for a in xkeys}
    assert X == {t for t in tags if old.records[t]['X_parent'] == '1'}
    assert len(X) == 9 and X <= set(shared)
    assert Counter(r['seat_id'] for r in xkeys) == {t: 4 for t in X}
    assert all(r['parent'] == old.records[r['seat_id']]['parent'] and r['load'] not in keys
               and r['kind'] == 'X_key' for r in xkeys)
    it = iter(new)
    for p, (t, row, frozen) in enumerate(zip(tags, split, design['mapping'])):
        u = t if t in shared else next(it)
        assert frozen == dict(position=p, S_tag=t, M_tag=u)
        assert (int(row['position']), row['S_tag'], row['M_tag']) == (p, t, u)
        assert (int(row['shared']), int(row['X_parent'])) == (int(u == t), int(u in X))
        assert row['state'] == 'H' and row['allowed'] == 'H+ train only'
        assert row['S_parent'] == old.records[t]['parent'] and row['M_parent']
        assert (row['S_parent'] == row['M_parent']) == (t == u)
    assert not list(it)
    return split


def mapping(split, mslots):
    assert len(mslots) == len(healthy) == N and engine.keys == keys
    plan = [a for a in read(S / '02/load_plan.csv') if a['part'] == 'train']
    assert [(int(a['slot0']), a['key']) for a in plan] == list(enumerate(keys))
    assert [a['kind'] for a in plan[38:]] == ['S']*4 + ['W']*4 + ['patch']*2 + ['point']*2
    by_parent = {(a['parent'], a['key']): j for j, a in enumerate(mslots)}
    by_tag = {(a['tag'], a['key']): j for j, a in enumerate(mslots)}
    assert len(by_parent) == len(by_tag) == N
    view = View('train')
    assert set(view.tags) == {r['M_tag'] for r in split}
    remap = np.empty(N, dtype=np.int64)
    same = np.empty(N, dtype=bool)
    for i, s in enumerate(healthy):
        p, slot = divmod(i, 50)
        row = split[p]
        if slot == 0:
            assert list(view.keys(row['M_tag'])) == keys
            x = view.inputs(row['M_tag'])
            assert len(x['F']) == 50 and len(x['length_m']) == int(row['M_bars'])
            stiffness = engine.digest(x['E_Pa'] * x['area_m2'] / x['length_m'])
        j = by_parent[row['M_parent'], s['key']]
        assert j == by_tag[row['M_tag'], s['key']] == i, (p, slot, s['key'], j)
        m = mslots[j]
        assert (int(m['position']), m['S_tag'], m['S_parent'], m['S_key']) == (p, s['tag'], s['parent'], s['key'])
        assert m['allowed'] == row['allowed'] and m['cohort'] == 'train'
        assert int(m['n_free']) == len(x['free']) and m['stiffness_sha'] == stiffness, (p, slot, 'stiffness')
        assert m['force_sha'] == engine.digest(x['F'][slot]), (p, slot, 'force')
        for arm, a in (('S', s), ('M', m)):
            assert (int(a['slot']), a['key'], a['state'], a['view']) == (slot, keys[slot], 'H', 'train')
            assert all(a[k] == row[arm+'_'+k] for k in ('tag', 'parent', 'family', 'scale', 'bars'))
            assert all(re.fullmatch('[0-9a-f]{64}', a[k]) for k in ('stiffness_sha', 'force_sha'))
        assert m['stiffness_sha'] == mslots[50*p]['stiffness_sha']
        common = bool(int(row['shared']))
        for k in ('force_sha', 'stiffness_sha'):
            assert (m[k] == s[k]) == common, (p, slot, k)
        if common:
            assert m['n_free'] == s['n_free']
        remap[i] = j
        same[j] = common
    return remap, same


def recompute(seed, saved_pairs):
    h, plus = engine.order(130, seed, 20000, tags)
    a = engine.load(f'orders/{seed}.npz')
    for k, expected in [('H_index', h), ('Hplus_index', plus), ('parent', plus//50), ('slot', plus%50)]:
        assert a[k].shape == (20000, 16) and a[k].dtype.kind in 'iu'
        assert np.array_equal(a[k], expected), (seed, k)
    # batch_pairs 按 H 替代槽分行。先逐对核对，再还原每个 H+ 槽的呈现次数。
    cnt = np.bincount((50*plus + h%50).ravel(), minlength=N*50).reshape(N, 50)
    recorded = np.zeros_like(cnt)
    for r in saved_pairs:
        if int(r['seed']) != seed:
            continue
        i, j = int(r['Hplus_index']), int(r['H_index'])
        assert 0 <= i < N and 0 <= j < N and i//50 == j//50 and j%50 < 38
        assert (r['tag'], r['state'], r['Hplus'], r['H'], int(r['slot'])) == (
            tags[i//50], 'H', keys[i%50], keys[j%50], i%50)
        assert not recorded[i, j%50] and int(r['count']) > 0
        recorded[i, j%50] = int(r['count'])
    assert np.array_equal(recorded, cnt)
    return a, recorded.sum(axis=1)


def audit():
    split = roster()
    mslots = read(R / 'm_slots.csv')
    remap, same = mapping(split, mslots)
    saved = read(S / '03/batch_pairs.csv')
    assert {int(r['seed']) for r in saved} == set(SEEDS)
    graph_rows, slot_rows, reports, orders = [], [], [], {}
    xp = np.array([int(r['X_parent']) for r in split], dtype=bool)
    actual_slot = np.array([keys.index(a['key']) for a in mslots])
    tag_pos = {r['M_tag']: i for i, r in enumerate(split)}
    actual_pos = np.array([tag_pos[a['tag']] for a in mslots])
    for seed in SEEDS:
        s, old_counts = recompute(seed, saved)
        m = remap[s['Hplus_index']]
        assert m.shape == (20000, 16) and int(m.min()) == 0 and int(m.max()) == N-1
        assert np.array_equal(m//50, s['parent']) and np.array_equal(m%50, s['slot'])
        assert np.array_equal(actual_pos[m], s['parent']) and np.array_equal(actual_slot[m], s['slot'])
        assert np.array_equal(same[m], np.array([int(r['shared']) for r in split])[s['parent']])
        first, last = [np.bincount(segment.ravel(), minlength=N) for segment in np.split(m, 2)]
        counts = first + last
        assert np.array_equal(counts, old_counts) and counts.sum() == 320000
        assert all(q.min() == 24 and q.max() == 25 for q in (first, last))
        per = counts.reshape(130, 50)
        graphs = per.sum(axis=1)
        assert np.array_equal(graphs, np.bincount(s['parent'].ravel(), minlength=130))
        for p, r in enumerate(split):
            info = dict(seed=seed, position=p, **{k: r[k] for k in
                        ('S_tag','M_tag','S_parent','M_parent','S_scale','M_scale','S_family','M_family',
                         'shared','X_parent','state','allowed')})
            graph_rows.append(dict(**info, count=graphs[p], basic=per[p,:38].sum(), snow=per[p,38:42].sum(),
                                   wind=per[p,42:46].sum(), local=per[p,46:].sum(), slots=np.count_nonzero(per[p]),
                                   first10k=first[50*p:50*p+50].sum(), last10k=last[50*p:50*p+50].sum()))
            for j in range(50*p, 50*p+50):
                a, b = healthy[j], mslots[j]
                slot_rows.append(dict(**info, Hplus_index=j, slot=b['slot'], key=b['key'], view=b['view'],
                                      S_force_sha=a['force_sha'], M_force_sha=b['force_sha'],
                                      S_stiffness_sha=a['stiffness_sha'], M_stiffness_sha=b['stiffness_sha'],
                                      count=counts[j], first10k=first[j], last10k=last[j]))
        reports.append(dict(seed=seed, checked=m.size, graphs=len(graphs), unique_slots=int(np.count_nonzero(counts)),
                            shared=int(same[m].sum()), new=int((~same[m]).sum()), per_graph=[int(graphs.min()),int(graphs.max())],
                            per_slot=[int(counts.min()),int(counts.max())], X_mothers=int(xp.sum()),
                            X_mothers_ordinary=int(graphs[xp].sum()), held_X_exposures=0,
                            source_sha=sha(S / f'03/orders/{seed}.npz')))
        orders[seed] = m
    return graph_rows, slot_rows, reports, orders


if __name__ == '__main__':
    graph_rows, slot_rows, reports, orders = audit()
    assert len(graph_rows) == 390 and len(slot_rows) == 19500
    for report in reports:
        seed = report['seed']
        path = f'orders/{seed}.npz'
        pack(path, Hplus_index=orders[seed])
        assert np.array_equal(load(path)['Hplus_index'], orders[seed])
        report['order_sha'] = sha(R / path)
    table('exposure.csv', graph_rows)
    table('exposure_slots.csv', slot_rows)
    paths = ('scale_split.csv','design.json','m_slots.csv','views/train/catalog.json','exposure.csv','exposure_slots.csv',
             '../02/held_design.csv','../02/load_plan.csv','../03/healthy_slots.csv','../03/batch_pairs.csv',
             '../03/engine03.py')
    result = dict(passed=True, checked=sum(r['checked'] for r in reports), steps=20000, batch=16, seeds=reports,
                  input_graphs=130, verified_slot_receipts=N,
                  sha={k:sha(R/k) for k in paths})
    dump('order_pass.json', result)
    print(result)
