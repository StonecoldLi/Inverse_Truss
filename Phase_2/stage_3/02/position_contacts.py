"""02.1 actual point positions against 01.2, independent of label/response generation."""
from collections import Counter, defaultdict
from fractions import Fraction

from setup02 import OUT, records, read, prior, index, table, order, train, dev, role
import numpy as np
from view02 import View


def lattice(t, view):
    ids = view.ids(t)['node_ids']
    xyz = view.inputs(t, ['C01'])['xyz_m']
    size = np.array([int(records[t][k]) for k in ('m', 'n')])
    xy = xyz[:, :2]
    ij = (xy - xy.min(axis=0)) / np.ptp(xy, axis=0) * size
    rows = {str(k): i for i, k in enumerate(ids)}
    assert len(rows) == len(ids)

    def position(node):
        h = rows[node]
        nearest = np.rint(ij[h]).astype(int)
        assert np.max(np.abs(ij[h] - nearest)) < 1e-10, (t, node, 'not a grid node')
        return tuple(Fraction(int(a), int(d)) for a, d in zip(nearest, size))
    return position, rows, xyz


def contacts():
    views = {mode: View(mode) for mode in ('train', 'dev')}
    old = defaultdict(list)
    for t, points in prior.items():
        locate, nodes, xyz = lattice(t, views['dev'])
        for p in points:
            node = p['node_id']
            assert records[t]['parent'] == p['parent'] and nodes[node] == int(p['node0'])
            assert p['axis'] == 'Z' and float(p['value_N']) == -1000
            assert np.max(np.abs(xyz[nodes[node]] - [float(p[k+'_m']) for k in 'xyz'])) < 1e-10
            old[locate(node)].append((p['parent'], t, p['load'], node))
    assert sum(map(len,old.values())) == 216

    # Exclude mapped positions used only to construct training reference columns.
    planned = index((r for r in read(OUT/'positions.csv') if r['reference_only']=='0'
                     and r['key'].startswith('L_point_')), 'tag', 'key')
    loads = index((r for r in read(OUT/'loads.csv') if r['kind']=='point'), 'tag', 'key')
    assert planned.keys() == loads.keys() and len(loads) == 320
    local = index((r for r in read(OUT/'projection_checks.csv') if r['space']=='contact'
                   and r['group']=='local'), 'tag', 'key')
    assert len(local) == 120
    rows = []
    for t in order:
        locate, _, _ = lattice(t, views[role(t)])
        parent = records[t]['parent']
        for key in ('L_point_1','L_point_2'):
            a = loads[t,key]
            b = planned[t,key]
            assert parent == a['parent'] and a['role'] == b['position_group'] == role(t)
            xy = locate(a['node_id'])
            for item in (a,b):
                assert xy == tuple(Fraction(item[k]) for k in ('x','y'))
                assert xy == tuple(Fraction(int(item[k]),int(records[t][n])) for k,n in zip('ij','mn'))
            matches = sorted(old.get(xy,[]))
            same = [p for p in matches if p[0] == parent]
            other = [p for p in matches if p[0] != parent]
            assert all((s,node) == (t,a['node_id']) for _,s,_,node in same)
            assert int(a['collision01']) == int(bool(same))
            new = int(local[t,key]['new']) if t in dev else ''
            if same:
                assert new == 0 and local[t,key]['duplicate'] == '1'
            rows.append(dict(tag=t, parent=parent, role=role(t), key=key, node_id=a['node_id'],
                             x=str(xy[0]), y=str(xy[1]), same_graph01=int(bool(same)),
                             cross_parent01=int(bool(other)), seen_position01=int(bool(matches)),
                             prior_count=len(matches), prior_tags='|'.join(p[1] for p in matches),
                             prior_keys='|'.join(p[2] for p in matches),
                             prior_node_ids='|'.join(p[3] for p in matches),
                             contact_new=new,
                             contact_new_unseen_point01=int(new and not matches) if t in dev else ''))
    assert not {(r['x'],r['y']) for r in rows if r['role']=='train'} & {
        (r['x'],r['y']) for r in rows if r['role']=='dev'}
    summary = []
    for mode, tags in [('train',train),('dev',dev)]:
        subset = [r for r in rows if r['role']==mode]
        assert Counter(r['tag'] for r in subset) == Counter({t:2 for t in tags})
        total = dict(role=mode, points=len(subset), prior01_points=216, prior01_positions=len(old))
        for col in ('same_graph01','cross_parent01','seen_position01'):
            total[col] = sum(r[col] for r in subset)
        total['position_unseen01'] = len(subset) - total['seen_position01']
        if mode == 'dev':
            patch = [int(r['new']) for r in local.values() if r['kind']=='patch']
            assert len(patch) == 60
            total['contact_new_points'] = sum(r['contact_new'] for r in subset)
            total['contact_new_patches'] = sum(patch)
            total['contact_new_local'] = total['contact_new_points'] + sum(patch)
            # Point-only sensitivity. Keep patches unchanged, keep the denominator 120.
            total['new_unseen_points'] = sum(r['contact_new_unseen_point01'] for r in subset)
            total['local_point_sensitivity'] = total['new_unseen_points'] + sum(patch)
        summary.append(total)
    return rows,summary


if __name__ == '__main__':
    rows, summary = contacts()
    table('point_contacts.csv',rows)
    table('point_contact_summary.csv',summary)
    print(summary)

