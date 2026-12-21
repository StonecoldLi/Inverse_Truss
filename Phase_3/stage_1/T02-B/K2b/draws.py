"""Independent, post-submission audit of the archived draws and sensor replies.

No inference, direct FE or holdout access. Comparison of physical responses uses
the registered rank-one templates as a second representation of the saved bank.
"""
import csv
import io
import json
from zipfile import ZipFile

import numpy as np


LOAD = np.array(['C06', 'W+X', 'W+Y', 'W-X'])
MAIN = ('pick', 'random', 'repeat')
ADD = ('shared', 'ignored', 'restricted', 'restricted_random', 'restricted_shared',
       'random_shared', 'repeat_only', 'nominal', 'nominal_random')


def check(ok, key):
    if not ok:
        raise ValueError(key)


def equal(actual, target, key):
    a, b = np.asarray(actual), np.asarray(target)
    check(a.shape == b.shape and a.dtype.kind == b.dtype.kind, (key, a.shape, b.shape, a.dtype, b.dtype))
    if not np.array_equal(a, b):
        first = tuple(np.argwhere(a != b)[0])
        raise ValueError((key, 'index0', first, a[first], b[first]))


def packet(actual, fields, key):
    check(set(actual) == set(fields), (key, set(actual) ^ set(fields)))
    for name, target in fields.items():
        if np.asarray(target).dtype.kind == 'f':
            check(actual[name].dtype == np.float64 and np.isfinite(actual[name]).all(), (key, name))
        equal(actual[name], target, (key, name))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def write(out, name, records):
    with (out / ('draw_' + name + '.csv')).open('x', encoding='utf-8-sig', newline='') as f:
        table = csv.DictWriter(f, fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)


def main(base, out):
    config = json.loads((base / 'config.json').read_bytes())
    check(config['calibration'] == config['health'] == 512 and config['repetitions'] == 4,
          'counts')
    equal(config['loads'], LOAD, 'permitted loads')
    equal(config['rates'], [.1, .25, .5, .8], 'rates')
    with (base / 'actions.csv').open(encoding='utf-8-sig', newline='') as f:
        action_table = list(csv.DictReader(f))
    draws, initial, replies = [], [], []
    with ZipFile(base / 'history/first.zip') as first:
        for g, seed, m, n, p in [('C2', 211251, 336, 72, 8), ('F1', 211252, 432, 120, 12)]:
            meta = config['graphs'][g]
            check((seed, m, n, p) == tuple(meta[k] for k in ('seed', 'members', 'points', 'sparse')), g)
            reg = load(base / 'registry' / (g + '.npz'))
            node = reg['node_ids'][reg['pick']]
            equal(np.sort(3 * reg['pick'] + 2), np.sort(reg['free'][reg['free'] % 3 == 2]), g)
            nominal = reg['base']
            rms = np.maximum(.01, np.linalg.norm(nominal, axis=0) * (.005 / np.sqrt(n)))
            sigma_error = float(np.max(abs(rms - reg['sigma'])))
            check(sigma_error <= 1.e-12, (g, 'full scale'))
            equal(meta['sigma'], reg['sigma'], g)
            acts = sorted((a for a in action_table if a['graph'] == g), key=lambda a: int(a['action']))
            k = np.arange(2 * (n + p))
            # Decode 0-based action numbers independently of requests and packets.
            point = np.repeat(np.r_[p:n, :p, :p], 2)
            channel = k % 2 + 2*((k >= 2*(n-p)) & (k < 2*n))
            kind = np.select((k < 2*(n-p), k < 2*n), ('new', 'load'), default='repeat')
            check(len(k) == len(acts) == meta['actions'], (g, 'actions'))
            for j, entry in enumerate(acts):
                check((int(entry['action']), entry['kind'], int(entry['rank']), entry['node'],
                       entry['load'], entry['axis']) == (j, kind[j], point[j]+1, node[point[j]],
                                                        LOAD[channel[j]], 'Z'), (g, j))

            bank = load(base / 'private' / (g + '.npz'))['responses']
            member = np.tile(np.arange(m), 4)
            damage = np.repeat(np.asarray(config['rates']), m)
            if g == 'C2':
                member = np.append(member, reg['member_ids'].tolist().index('157'))
                damage = np.append(damage, .24137038778663386)
            healthy = len(member)
            check(bank.shape == (healthy+1, n, 4), g)
            coef = damage/(1-damage*reg['rho'][member])
            residual = bank[:-1] - nominal - reg['T'][member]*coef[:, None, None]
            max_err = float(np.abs(residual).max())
            check(max_err <= 1.e-7, (g, 'response bank', max_err))
            equal(bank[healthy], nominal, (g, 'healthy response'))
            member, damage = np.append(member, -1), np.append(damage, 0.)

            # Streams 1/2 are disjoint. For streams 3/4 consume calibration then
            # evaluation in one continuous call, regardless of actual triggering.
            rng = {i: np.random.Generator(np.random.PCG64([seed, i])) for i in range(1, 6)}
            order = rng[5].permutation(healthy+1)
            count = 16*m + 512
            shuffled = rng[2].permutation(count)
            state = np.where(shuffled < 16*m, shuffled//4, healthy)
            repeat = np.where(shuffled < 16*m, shuffled % 4, shuffled-16*m)
            # A single innovation pair per member/replicate reused at all four rates.
            address = np.where(state == healthy, 4*m+repeat, shuffled % (4*m))
            equal(np.bincount(address), np.repeat([4, 1], [4*m, 512]), (g, 'pairing'))
            zcal = rng[1].standard_normal((512, 2, p, 2))
            zeval = rng[2].standard_normal((4*m+512, 2, p, 2))
            coins = rng[3].random((512+count, 2))
            extra = rng[4].standard_normal((512+4*m+512, 2))
            # Healthy labels and replicate numbers repeat, sample identities do not.
            overlaps = [np.intersect1d(a, b).size for a, b in
                        ((zcal, zeval[-512:]), (extra[:512], extra[-512:]),
                         (coins[:512], coins[512:][state == healthy]))]
            check(not any(overlaps), (g, 'calibration / healthy check collision'))
            draws.append(dict(graph=g, seed=seed, cal=512, health_check=512, damaged=16*m,
                              cal_noise_stream=1, check_noise_stream=2,
                              extra_cal_start0=0, extra_health_start0=512+4*m,
                              initial_scalar_overlap=overlaps[0], extra_scalar_overlap=overlaps[1],
                              random_coin_overlap=overlaps[2], paired_quartets=4*m,
                              response_scalars=bank.size, bank_max_abs_mm=max_err, sigma_max_abs_mm=sigma_error))
            for batch in ('full','sparse','main_cal','main_eval','fixed_cal','fixed_eval'):
                key = g + '_' + batch
                cal = batch.endswith('cal')
                width = n if batch == 'full' else p
                scale = np.full(4, .01) if batch.startswith('fixed') else reg['sigma']
                if cal:
                    idx, rep, z = np.full(512, healthy), np.arange(512), zcal
                elif batch.endswith('eval'):
                    idx, rep, z = state, repeat, zeval[address]
                else:
                    idx, rep = order, np.zeros_like(order)
                    z = np.zeros((len(idx), 2, width, 2))
                packet(load(base / 'private' / (key+'.npz')),
                       dict(ix=idx, rep=rep, i=member[idx], d=damage[idx]), key)
                v = load(base / 'visible' / (key+'.npz'))
                b = nominal[:width,:2] + z[:,0]*scale[:2]
                c = bank[idx,:width,:2] + z[:,1]*scale[:2]
                packet(v, dict(nodes=node[:width], loads=LOAD[:2], axis='Z', unit='mm',
                               sigma=scale[:2], baseline=b, current=c, base_valid=np.ones_like(b, bool),
                               current_valid=np.ones_like(c, bool)), key)
                initial.append(dict(batch=key, rows=len(idx), healthy=int(sum(idx == healthy)),
                                    paired_channels=b.size, checked_mask_bits=2*b.size, mismatch=0))
                if '_' not in batch:
                    continue
                e = extra[:512] if cal else extra[512+address]
                u = coins[:512] if cal else coins[512:]
                req = 'requests/'+key+'.npz'
                q11 = load(base / req)['action']
                q10 = load(io.BytesIO(first.read(req)))['action']
                supp = load(base / 'feedback/issued' / (key+'.npz'))
                rows = np.flatnonzero(q11[:,0] >= 0)
                for version, names in (('1.0', MAIN), ('1.1', MAIN), ('supplement', ADD)):
                    for j, method in enumerate(names):
                        label = key+'_'+method
                        here = (version, label)
                        if version == 'supplement':
                            q = supp[method]
                            rx = load(base / 'feedback/observed' / (label+'.npz'))
                        else:
                            q = (q10 if version == '1.0' else q11)[:, j]
                            f = 'visible/'+label+'.npz'
                            rx = load(io.BytesIO(first.read(f)) if version == '1.0' else base / f)
                        equal(np.flatnonzero(q >= 0), rows, here)
                        check(len(q) == len(idx) and min(q) >= -1 and max(q) < len(k), here)
                        selected = q[rows]
                        if method in ('random', 'nominal_random'):
                            equal(selected, (u[rows,0]*len(k)).astype(int), here)
                        if method in ('restricted_random','random_shared'):
                            equal(selected, 2*(n-p)+(u[rows,0]*4*p).astype(int), here)
                        if method in ('repeat','shared','ignored'):
                            equal(selected, 2*n+(u[rows,1]*2*p).astype(int), here)
                        typ = kind[selected]
                        if method.startswith('restricted') or method == 'random_shared':
                            check('new' not in typ, here)
                        if method == 'repeat_only':
                            check(np.all(typ == 'repeat'), here)
                        r, l = point[selected], channel[selected]
                        s = scale[l]
                        expected = dict(ix=rows, action=selected, node=node[r], load=LOAD[l], sigma=s,
                                        current=bank[idx[rows], r, l]+e[rows,1]*s,
                                        current_valid=np.ones(len(rows), bool))
                        how = np.full(len(rows), 'archive', dtype='U10')
                        if method in ('shared','ignored','restricted_shared','random_shared','repeat_only'):
                            how[typ == 'repeat'] = 'shared'
                        if method.startswith('nominal'):
                            how[typ == 'new'] = 'nominal'
                        archived = np.flatnonzero(how == 'archive')
                        fresh = nominal[r[archived],l[archived]]+e[rows[archived],0]*s[archived]
                        if version == 'supplement':
                            expected.update(ref=how, archive_ix=archived, healthy=fresh,
                                            healthy_valid=np.ones(len(archived), bool))
                        else:
                            expected.update(baseline=fresh, base_valid=np.ones(len(archived), bool))
                        packet(rx, expected, here)
                        shared = how == 'shared'
                        check(v['base_valid'][rows[shared],r[shared],l[shared]].all(), here)
                        replies.append(dict(version=version, batch=key, method=method, rows=len(idx),
                                            returned=len(rows), archived=len(archived), shared=int(shared.sum()),
                                            nominal=int(sum(how == 'nominal')), mismatch=0))
    check((len(draws), len(initial), len(replies)) == (2, 12, 120), 'coverage')
    write(out, 'streams', draws)
    write(out, 'initial', initial)
    write(out, 'replies', replies)
    return dict(graphs=len(draws), initial_batches=len(initial), reply_batches=len(replies),
                initial_channels=sum(v['paired_channels'] for v in initial),
                returned_by_version={v:sum(a['returned'] for a in replies if a['version'] == v)
                                     for v in ('1.0', '1.1', 'supplement')}, mismatches=0)
