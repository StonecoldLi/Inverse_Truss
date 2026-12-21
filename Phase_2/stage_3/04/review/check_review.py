"""Check the 04 errata against released files only. No FE solve or model call."""
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
OLD = HERE / 'before'
C = R / 'condition'
SEEDS = ('11', '29', '47')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def js(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_history():
    manifest = OLD / 'manifest.csv'
    assert sha(manifest) == 'ad8b2f9766f425667dee38f80ad93b8198b5f7424b9930e710135d23de8a5ff4'
    changed = {'RESULTS.md', 'condition/fe43.py', 'condition/check43.py', 'growth/audit44.py'}
    rows = read(manifest)
    assert len(rows) == 1536
    for row in rows:
        name = row['path']
        p = (OLD if name in changed else R) / name
        assert sha(p) == row['sha256'], name
    previous = (OLD / 'RESULTS.md').read_bytes()
    assert previous.count(b'M 18.771%') == 1
    assert (R / 'RESULTS.md').read_bytes().startswith(previous.replace(b'M 18.771%', b'M 18.770%', 1))
    # The FE implementation after its module docstring is unchanged.
    assert (C / 'fe43.py').read_bytes().split(b'\n', 1)[1] == (OLD / 'condition/fe43.py').read_bytes().split(b'\n', 1)[1]
    for name in ('condition/check43.py', 'growth/audit44.py'):
        # Only the history-prefix check may change. Compare all surrounding code.
        a = (OLD / name).read_bytes().splitlines(keepends=True)
        b = (R / name).read_bytes().splitlines(keepends=True)
        i, = [i for i, line in enumerate(a) if b'.startswith((' in line and b'prior_RESULTS.md' in line]
        assert a[:i] == b[:i] and a[i+1:] == b[i+4:]
    return len(rows)


def check_entry():
    split = read(R / 'scale_split.csv')
    assert len(split) == 130 and sum(int(r['X_parent']) for r in split) == 9
    assert sum(r['M_tag'] == r['S_tag'] for r in split) == 78
    assert all(r['S_tag'] == r['M_tag'] for r in split if int(r['X_parent']))
    assert Counter(r['M_scale'] for r in split) == {f'S{i}': 26 for i in range(1,6)}
    checks = read(R / 'slot_checks.csv')
    assert len(checks) == 130 and all(r[k] == '1' for r in checks for k in
        ('passed', 'raw_equal', 'swap_force_caught', 'swap_label_caught', 'swap_cache_caught'))
    denied = read(R / 'denials.csv')
    assert len(denied) == 72 and all(r['blocked'] == '1' for r in denied)
    slots = read(R / 'm_slots.csv')
    assert len(slots) == 6500
    for i, row in enumerate(slots):
        p, slot = divmod(i, 50)
        assert int(row['slot']) == slot and row['key'] == row['S_key']
        assert (row['tag'], row['S_tag']) == (split[p]['M_tag'], split[p]['S_tag'])
    total = 0
    for seed in SEEDS:
        with np.load(R.parent / f'03/orders/{seed}.npz') as s, np.load(R / f'orders/{seed}.npz') as m:
            x = 50 * s['parent'] + s['slot']
            assert x.shape == (20000, 16) and np.array_equal(x, s['Hplus_index'])
            assert np.array_equal(x, m['Hplus_index'])
            total += x.size
    assert total == js(R / 'order_pass.json')['checked'] == 960000
    return total


def check_sections():
    spec = js(C / 'plan_addendum.json')
    assert sha(C / 'plan.json') == spec['plan_sha256'] and sha(C / 'data43.py') == spec['data43_py_sha256']
    s = spec['section']
    assert s['low'] == 'mid < center - tolerance_m' and s['unit'] == 'm'
    assert (s['tolerance_m'], s['area_multiplier_low'], s['area_multiplier_otherwise']) == (1e-12, .85, 1.15)
    rows, mismatches = [], []
    for r in read(C / 'variants.csv'):
        if r['condition'] != 'section':
            continue
        t = r['tag']
        src = R.parent / '02/views/dev' / t
        dst = C / r['path']
        assert sha(dst) == r['sha256']
        with np.load(src / 'inputs.npz') as x, np.load(src / 'ids.npz') as ids, np.load(dst) as y:
            for name in ('xyz_m', 'connectivity', 'E_Pa', 'length_m'):
                assert np.array_equal(x[name], y[name])
            assert np.array_equal(ids['member_ids'], y['member_ids'])
            pos = x['xyz_m'][:, 0]
            assert pos.dtype == np.dtype('float64')
            i, j = x['connectivity'].T
            mid = (pos[i]+pos[j])/2
            center = (pos.min()+pos.max())/2
            low = mid < center - s['tolerance_m']
            ratio = np.where(low, s['area_multiplier_low'], s['area_multiplier_otherwise'])
            assert np.array_equal(x['area_m2']*ratio, y['area_m2'])
            assert (low.sum(), (~low).sum()) == (int(r['light_bars']), int(r['heavy_bars']))
            diff = np.flatnonzero((mid < center) != low)
            for k in diff:
                mismatches.append(dict(tag=t, member_id=int(ids['member_ids'][k]),
                    mid_minus_center_m=float(mid[k]-center), strict_multiplier=.85, archived_multiplier=float(ratio[k])))
            rows.append(dict(tag=t, bars=len(i), low=int(low.sum()), high=int((~low).sum()),
                in_band=int((abs(mid-center) <= s['tolerance_m']).sum()), strict_disagreement=len(diff)))
    assert [r['tag'] for r in rows] == js(C / 'plan.json')['tags']
    assert sum(r['bars'] for r in rows) == 16304 and sum(r['in_band'] for r in rows) == 220
    case = spec['regression']
    assert len(mismatches) == case['affected_members_if_tolerance_omitted'] == 18
    assert {r['tag'] for r in mismatches} == {case['tag']}
    ex, = [r for r in mismatches if r['member_id'] == case['member_id']]
    assert ex['mid_minus_center_m'] == case['mid_minus_center_m'] and ex['archived_multiplier'] == case['expected_multiplier']
    return rows, mismatches


def check_batches():
    records = read(C / 'stability.csv')
    # Each batch is keyed by parent, condition and load phase.
    batches = {(r['tag'], r['condition'], r['phase']): r for r in records}
    assert len(batches) == len(records) == 54
    assert len({k[:2] for k in batches}) == 36
    expected = Counter((t, 'original', 'reference') for t in js(C / 'plan.json')['tags'] for _ in range(2))
    for a in read(C / 'loads.csv'):
        expected[a['tag'], a['condition'], 'fixed'] += 1
        if int(a['changed']):
            expected[a['tag'], a['condition'], 'rebuilt'] += 1
    assert expected == {k: int(r['rhs']) for k,r in batches.items()}
    assert sum(expected.values()) == 99
    assert all(int(r['factorizations']) == 1 for r in records)
    return {phase: dict(factorizations=sum(k[2] == phase for k in batches),
                        rhs=sum(n for k,n in expected.items() if k[2] == phase))
            for phase in ('reference', 'fixed', 'rebuilt')}


def check_scores():
    """Read each arm's original scores, checking both checkpoint modes without pooling them."""
    pairs = read(R / 'same_key.csv')
    def key(r):
        return r['tag'], r['seed'], r['mode'], r['key']
    lookup = {key(r): r for r in pairs}
    assert len(lookup) == len(pairs) == 9720
    assert all(r['common'] == '1' and r['new_fail'] == '0' for r in pairs)
    grid = read(R / 'dev_grid.csv')
    large = {r['tag'] for r in grid if r['cohort'] == 'large'}
    assert len(large) == 12 and all(r['S_grid'] == '0' and r['M_grid'] == '1' for r in grid if r['tag'] in large)
    peaks, best = {}, {}
    for arm, source, model in [('S', R.parent / '03', 'B11'), ('M', R, 'M')]:
        remaining = lookup.copy()
        values, peak_error, different = [], [], 0
        for g in grid:
            for r in read(source / 'scores' / (g['tag']+'.csv')):
                if r['arm'] != model or r['mode'] not in ('best','fixed'):
                    continue
                row = remaining.pop(key(r))
                assert row['group'] == r['group'] and row[arm+'_step'] == r['step']
                assert row[arm+'_valid'] == r['valid'] == '1'
                for q, floor in zip('uNR', (1e-12, 1e-6, 1.)):
                    assert float(row[arm+'_'+q]) == float(r[q])
                    hit = float(r[q+'_norm']) > floor and float(r[q]) <= .02
                    assert int(r[q+'_hit2']) == hit
                e = sum(float(r[q]) for q in 'uNR')/3
                assert abs(float(r['E']) - e) < 1e-12 and float(r['E']) == float(row[arm+'_E'])
                if r['tag'] in large and r['group'] == 'inner':
                    assert r['key'] in ('S350','S650','W200','W400')
                    if r['mode'] == 'best':
                        values.append(e)
                    else:
                        different += int(int(r['pred_z_id']) != int(r['FE_z_id']))
                        peak_error.append(abs(float(r['pred_z']) - float(r['FE_z'])))
        assert not remaining and len(values) == len(peak_error) == 144
        peaks[arm] = dict(different_node_ids=different, keys=144, mean_peak_error_mm=1000*float(np.mean(peak_error)))
        best[arm] = float(np.mean(values))*100
        target, = [r for r in read(R / 'scale_pairs.csv')
                   if (r['mode'],r['scope'],r['group'],r['seed']) == ('best','large','inner','mean')]
        assert abs(best[arm] - 100*float(target[arm+'_E'])) < 1e-11
    assert f"S {best['S']:.3f}%、M {best['M']:.3f}%" in (R / 'RESULTS.md').read_text(encoding='utf-8-sig')
    assert [peaks[a]['different_node_ids'] for a in 'SM'] == [133,109]
    d = js(R / 'D.json')
    for scope, group, metric, count in [('large','inner','primary',144), ('large','template','template_E',1080),
            ('ID','inner','ID_inner_E',216), ('ID','template','ID_template_E',1620)]:
        rows = [r for r in pairs if r['mode']=='fixed' and r['group']==group and (r['tag'] in large)==(scope=='large')]
        assert len(rows) == count
        for arm in 'SM':
            v = np.mean([float(r[arm+'_E']) for r in rows])
            assert abs(v-d['means'][arm+'_'+metric]) < 1e-12
    assert d['failed'] == ['ID_template_E'] and not d['D'] and d['preferred_06'] == 'S'
    assert d['means']['M_ID_template_E']/d['means']['S_ID_template_E'] > 1.05
    return dict(pairs=len(pairs), best_large_inner_E_percent=best, fixed_large_inner_peak=peaks)


def save_or_verify(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / name
    if sys.argv[1:] == ['--record'] and not path.exists():
        with path.open('xb') as out:
            out.write(buf.getvalue().encode('utf-8'))
    assert path.read_bytes() == buf.getvalue().encode('utf-8'), path


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--record']):
        raise SystemExit('Run without -O. Use --record only to create missing evidence tables.')
    print('Prior files verified', check_history(), 'order entries', check_entry())
    summary, examples = check_sections()
    print('Section totals', {k:sum(r[k] for r in summary) for k in ('bars','in_band','strict_disagreement')})
    print('Solve batches', check_batches())
    print('Score replay', check_scores())
    save_or_verify('section_by_graph.csv', summary)
    save_or_verify('section_exceptions.csv', examples)
