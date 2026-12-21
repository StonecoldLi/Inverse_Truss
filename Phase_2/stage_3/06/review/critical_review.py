"""Audit FE top-5% sign reversals on 06.1/06.2 development keys.

The later balance arm is labelled supplemental. Only archived scores, member
rows and the corresponding 02/dev references are used. No model or FE calls.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from pathlib import Path

assert __debug__
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT.parent / '02'))
from view02 import View
import numpy as np

SEEDS = ('11', '29', '47')
CASES = ('S350', 'S650', 'W200', 'W400')
GROUPS = {'ID_inner': (18, CASES), 'dev_template': (18, tuple(f'C{i:02}' for i in range(1, 31))),
          'large_inner': (12, CASES)}
DIRS = {'direct': '', 'recovered': '', 'hard': 'hard_B/evaluation/',
        'potential': 'energy_062/evaluation/', 'balance': 'balance_062/evaluation/'}
EXAMPLES = {('dev_F1_S3_01', 'S650', '47', '407'),
            ('dev_F1_S3_01', 'S650', '11', '407'),
            ('dev_F1_S5_02', 'W200', '29', '1764')}


def scope(method):
    return 'supplemental_P1' if method == 'balance' else '06.1_06.2_main'


def write(name, data):
    target = OUT / ('critical_' + name + '.csv')
    fp = io.StringIO()
    writer = csv.DictWriter(fp, fieldnames=list(data[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    raw = fp.getvalue().encode('utf-8-sig')
    if target.exists():
        assert raw == target.read_bytes(), target
    else:
        with target.open('xb') as f:
            f.write(raw)


def rows(raw):
    return csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))


def manifest():
    result = {}
    for label in ('A', 'B', '062', 'balance_062'):
        for row in rows((ROOT / f'manifest_{label}.csv').read_bytes()):
            k = row['path']
            if k != 'RESULTS.md':
                assert k not in result
                result[k] = row['sha256']
    return result


HASHES = manifest()


def archive(path):
    raw = (ROOT / path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == HASHES[path], path
    return gzip.decompress(raw) if path.endswith('.gz') else raw


def scores():
    data = {}
    for name, arms in [('physics_pairs.csv', ('direct', 'recovered', 'hard')),
                       (DIRS['potential'] + 'physics_pairs.csv', ('potential',)),
                       (DIRS['balance'] + 'physics_pairs.csv', ('balance',))]:
        seen = set()
        for row in rows(archive(name)):
            key = (row['tag'], row['key'], row['seed'])
            assert key not in seen
            seen.add(key)
            assert [row[k] for k in ('state','slots','distribution','step','index0','common','new_fail')] == [
                'H','H+','S','20000','199','1','0']
            meta = {k:row[k] for k in ('group','tag','parent','family','scale','key','seed','step','index0','force_sha')}
            dst = data.setdefault(key, meta.copy())
            assert all(dst[k] == v for k, v in meta.items())
            for m in (*arms,) if 'hard' in arms else ('hard', *arms):
                assert row['valid_' + m] == '1'
                for field in ('E', 'equil', 'critical_count', 'critical_MAE'):
                    k = m + '_' + field
                    assert dst.setdefault(k, row[k]) == row[k]
        assert len(seen) == len(data) == 1980
    return data


def members(meta, method, keys, truth):
    group, tag, seed = (meta[k] for k in ('group','tag','seed'))
    path = DIRS[method] + f'fields/{group}/{tag}/{seed}_{method}_critical.csv.gz'
    result = {k:{} for k in keys}
    for line, r in enumerate(rows(archive(path)), 2):
        assert all(r[k] == meta[k] for k in ('group','tag','family','scale','parent','seed'))
        assert r['method'] == method and r['valid'] == '1'
        key, member = r['key'], r['member_id']
        assert member not in result[key]
        rank, force = truth[key][member]
        assert rank == int(r['rank']) and float(r['FE_N']) == force
        pred = float(r['pred_N'])
        assert math.isfinite(pred) and force != 0 and pred != 0
        signed = float(r['signed_error_N'])
        assert math.isclose(pred - force, signed, abs_tol=1e-9)
        projected = float(r['EA_over_L_N_per_m']) * float(r['axial_error_m'])
        assert math.isclose(projected, float(r['projected_error_N']), abs_tol=1e-9)
        if method != 'direct':
            assert abs(projected - signed) < 1e-5
        result[key][member] = dict(r, line=line, source=path, reversed=int(force*pred < 0))
    assert all(result[k].keys() == truth[k].keys() for k in keys)
    return result


def fe(view, tag, keys):
    ids = view.ids(tag)['member_ids']
    forces = view.targets(tag, keys)['N']
    n = len(ids)
    assert len(set(ids.tolist())) == n and forces.shape == (len(keys), n) and np.isfinite(forces).all()
    return {key:{str(ids[i]):(rank,float(y[i])) for rank,i in enumerate(
             np.argsort(-np.abs(y),kind='stable')[:(n+19)//20], 1)} for key,y in zip(keys,forces)}


def main():
    view = View('dev')
    source = '../02/views/dev/catalog.json'
    assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest() == json.loads(archive('plan.json'))['input_sha'][source]
    roster = list(rows(archive('roster.csv')))
    index = scores()
    by_key, summary, examples, changes = [], [], [], []
    for group, (parents, keys) in GROUPS.items():
        graphs = [r for r in roster if r['group'] == group]
        assert len(graphs) == len({r['parent'] for r in graphs}) == parents
        block = []
        for graph in graphs:
            tag = graph['tag']
            assert tag in view.tags and int(graph['count']) == len(keys)
            truth = fe(view, tag, keys)
            for seed in SEEDS:
                meta = dict(graph, seed=seed)
                bundles = {m:members(meta,m,keys,truth) for m in DIRS}
                for key in keys:
                    row = index.pop((tag,key,seed))
                    assert all(row[k] == graph[k] for k in ('group','tag','parent','scale','family'))
                    row['members_per_arm'] = len(truth[key])
                    base = bundles['hard'][key]
                    ref = {i for i,r in base.items() if r['reversed']}
                    for m, bundle in bundles.items():
                        bars = bundle[key]
                        assert int(row[m+'_critical_count']) == len(bars)
                        mae = math.fsum(abs(float(v['signed_error_N'])) for v in bars.values()) / len(bars)
                        assert math.isclose(mae,float(row[m+'_critical_MAE']),rel_tol=1e-12)
                        flips = {i for i,v in bars.items() if v['reversed']}
                        row[m+'_flips'] = len(flips)
                        row[m+'_tension_to_compression'] = sum(truth[key][i][1]>0 for i in flips)
                        row[m+'_added_vs_hard'] = len(flips-ref)
                        row[m+'_corrected_vs_hard'] = len(ref-flips)
                        for i, v in bars.items():
                            assert all(base[i][k]==v[k] for k in ('i_node_id','j_node_id','EA_over_L_N_per_m'))
                            match = (tag,key,seed,i) in EXAMPLES
                            change = m in ('potential','balance') and v['reversed'] != base[i]['reversed']
                            if match or change:
                                record = {k:v[k] for k in ('group','tag','parent','key','seed','member_id','rank','method',
                                    'FE_N','pred_N','signed_error_N','EA_over_L_N_per_m','axial_error_m',
                                    'projected_error_N','reversed','source','line')}
                                record.update(scope=scope(m),hard_N=base[i]['pred_N'],hard_reversed=base[i]['reversed'],
                                    hard_file=base[i]['source'],hard_line=base[i]['line'],E=row[m+'_E'],equil=row[m+'_equil'])
                                if match:
                                    examples.append(record)
                                if change:
                                    changes.append(dict(record,transition='added' if v['reversed'] else 'corrected'))
                    block.append(row)
        assert len(block)==parents*len(keys)*len(SEEDS)
        by_key.extend(block)
        for m in DIRS:
            bad = [r for r in block if r[m+'_flips']]
            count = sum(r[m+'_flips'] for r in block)
            positive = sum(r[m+'_tension_to_compression'] for r in block)
            added = sum(r[m+'_added_vs_hard'] for r in block)
            fixed = sum(r[m+'_corrected_vs_hard'] for r in block)
            assert count == sum(r['hard_flips'] for r in block) + added - fixed
            if m in ('potential','balance'):
                assert sum(r['method']==m and r['group']==group for r in changes) == added+fixed
            summary.append(dict(group=group,method=m,scope=scope(m),
                member_records=sum(r['members_per_arm'] for r in block),flips=count,
                tension_to_compression=positive,compression_to_tension=count-positive,
                affected_seed_keys=len(bad),seed_keys=len(block),affected_parents=len({r['parent'] for r in bad}),
                parents=parents,added_vs_hard=added,corrected_vs_hard=fixed,shared_with_hard=count-added))
    assert not index and len(by_key)==1980 and len(examples)==len(EXAMPLES)*len(DIRS)
    assert len({(r['tag'],r['key']) for r in by_key})==660
    assert len({r['parent'] for r in by_key})==30
    for k, data in [('summary',summary), ('keys',by_key), ('transitions',changes), ('examples',examples)]:
        write(k,data)
    print('Checked',len(by_key),'graph/load/seed keys per arm and',len(changes),'changes from hard to potential/balance.')


if __name__=='__main__':
    main()
