"""S3-01 evaluation only. Recompute from named open S2-04/05 records, Python 3.9+.
python -B Phase_3/stage_3/S3-01/work/audit45.py verifies the archived results in memory.
With --write it may additionally create missing outputs, never replace differing files.
"""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import io
import json
from math import fsum, ulp
from pathlib import Path

DEST = Path(__file__).resolve().parent
BASE = Path('Phase_3/stage_2')
V1, V2, V3, BENT = ('S2-04/work/', 'S2-04/work_v1_0_2/', 'S2-04/work_v1_0_3/', 'S2-05/work/')
A, B = 'physics5', '0a-P5'
CASE = 'group g j'
METHOD = CASE + ' method'
LAYOUTS = ('Z72', 'D24')
sources, outputs = [], {}


def check(ok, *detail):
    if not ok:
        raise ValueError(detail)


def read_source(path, locator):
    full = BASE / path
    data = full.read_bytes()
    sources.append(dict(path=full.as_posix(), sha256=sha256(data).hexdigest(), bytes=len(data),
                        key_or_lines=locator, use='open_archive_evaluation_only'))
    return data.decode('utf-8-sig')


def key(row, fields):
    return tuple(row[k] for k in fields.split())


def table(path, fields, keep=lambda x: True):
    rows = {}
    reader = csv.DictReader(io.StringIO(read_source(path, fields), newline=''))
    for r in reader:
        if not keep(r):
            continue
        k = key(r, fields)
        check(k not in rows, 'duplicate', path, k)
        r['_line'] = reader.line_num
        rows[k] = r
    return rows


def csv_result(name, rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    outputs[name] = buf.getvalue().encode('utf-8-sig')


def bit(flag):
    return '1' if flag else '0'


def endpoints():
    old = table(V1+'recovery.csv', METHOD)
    new = table(V2+'recovery.csv', METHOD)
    changes = table(V2+'endpoint_changes.csv', METHOD)
    check(len(old) == 17160 and old.keys() == new.keys(), 'method row keys differ')
    stats = Counter()
    details = []
    changed = set()
    for k, r in new.items():
        o = old[k]
        check(all(o[f] == r[f] for f in o if f not in ('hi', '_line')), 'non-hi change', k)
        check(r['lo_raw'] == o['lo'] and r['hi_raw'] == o['hi'], 'raw endpoint', k)
        pub = bool(r['member_hat'])
        status = 'unpublished' if not pub else ('nonempty' if r['hi'] else 'empty')
        check(bit(pub) == r['published'] and status == r['a0_status'] and
              bit(status == 'empty') == r['interval_empty'] and bool(r['lo']) == bool(r['hi']), 'status', k)
        stats[status] += 1
        stats['method_rows'] += 1
        stats['failed'] += int(r['failed'])
        stats['diverged'] += int(r['diverged'])
        stats['published'] += pub
        ok = (r['scope'] == 'known' or
              (r['scope'] in ('primary', 'strong') and pub and r['tie_n'] == '1'
               and r['member_hat'] == r['member']))
        check(ok == bool(r['coverage']) and r['coverage'] == r['a0_truth_covered'], 'coverage eligibility', k)
        if status != 'nonempty':
            check(not r['d_hat_in_ci'] and not ok, 'empty or unpublished', k)
            continue
        lo, hi, raw, dhat = map(float, (r['lo'], r['hi'], o['hi'], r['d_hat']))
        check(0 <= lo <= hi <= 0.8, 'outside physical range', k)
        stats['old_hi_above_cap'] += raw > 0.8
        stats['new_hi_above_cap'] += hi > 0.8
        old_in, new_in = lo <= dhat <= raw, lo <= dhat <= hi
        check(bit(new_in) == r['d_hat_in_ci'], 'estimate in interval', k)
        stats['new_d_hat_inside'] += new_in
        stats['new_d_hat_outside'] += not new_in
        stats['d_hat_inside_changed'] += old_in != new_in
        if ok:
            d = float(r['d'])
            check(bit(lo <= d <= hi) == r['coverage'], 'truth direct test', k)
            stats['truth_eligible'] += 1
            stats['truth_covered'] += lo <= d <= hi
            stats['old_direct_truth_vs_flag_mismatch'] += bit(lo <= d <= raw) != o['coverage']
            stats['new_direct_truth_vs_flag_mismatch'] += bit(lo <= d <= hi) != r['coverage']
            stats['flag_changes'] += o['coverage'] != r['coverage']
        if o['hi'] != r['hi']:
            changed.add(k)
            c = changes[k]
            check(raw != hi == 0.8 and abs(hi-raw) == ulp(0.8) and r['a0_at_cap'] == '1'
                  and c['source'] == 'physical_cap' and float(c['upper_unclipped']) >= float(c['cap'])
                  and c['old_hi'] == o['hi'] and c['new_hi'] == r['hi'], 'physical cap', k)
            mismatch = ok and bit(lo <= d <= raw) != o['coverage']
            check(c['previous_coverage_fix'] == bit(mismatch), 'prior coverage repair', k)
            stats['hi_changed'] += 1
            stats['changed_old_below_cap'] += raw < 0.8
            details.append(dict(group=k[0], g=k[1], j=k[2], method=k[3], scope=r['scope'],
                                v101_line=o['_line'], v102_line=r['_line'], changes_line=c['_line'],
                                old_hi=o['hi'], new_hi=r['hi'], coverage=r['coverage'],
                                old_direct_disagrees=bit(mismatch) if ok else '',
                                old_d_hat_in_ci=bit(old_in), new_d_hat_in_ci=bit(new_in)))
    check(changed == changes.keys(), 'changed record mismatch')
    csv_result('45endpoints.csv', details)
    return dict(stats), new


def mean(nums):
    values = list(nums)
    return fsum(values) / len(values) if values else None


def primary(new):
    opp = table(V3+'opportunities.csv', CASE)
    sw = table(V3+'switch_cases.csv', CASE+' reference target',
               lambda r: r['reference'] == A and r['target'] == B)
    cases = {k[:-1] for k in new if k[0] == 'submit' and k[-1] == A}
    check(len(cases) == 1200 and cases == opp.keys() == {k[:-2] for k in sw}, 'v103 key coverage')
    for k in cases:
        r, s = opp[k], sw[k+(A, B)]
        for m, pref in [(A, 'ref'), (B, 'target')]:
            e = new[k+(m,)]
            check(key(e, 'scope row member d member2 d2') == key(r, 'scope row member d member2 d2')
                  == key(s, 'scope row member d member2 d2') and r['gate'] == e['gate']
                  and r['pool'] == e['pool'] and s['cell'] == r['cell'], 'same case', k, m)
            check(e['member_hat'] == s[pref+'_id'] and e['published'] == s['published'],
                  'v103 selected member', k, m)
            if e['published'] == '1':
                check(float(e['d_hat']) == float(s[pref+'_at_'+pref]), 'v103 estimate', k, m)
    keys = sorted(k for k in cases if opp[k]['scope'] == 'primary')
    check(len(keys) == 360, 'primary denominator')
    rows = {m: {k: new[k+(m,)] for k in keys} for m in (A, B)}
    wrong, correct, hit, summary = {}, {}, {}, {}
    for m, values in rows.items():
        wrong[m], correct[m], hit[m] = set(), set(), set()
        for k, r in values.items():
            pub, truth, sel = bool(r['member_hat']), r['member'], r['member_hat']
            d = float(r['d'])
            dh = float(r['d_hat'] or 0)
            issued = r['issued'].split('|') if r['issued'] else []
            check(pub == bool(int(r['gate'])) and pub == bool(issued) and
                  (not pub or (issued[0] == sel and r['tie_n'] == '1')), 'gate and rank', k, m)
            if pub:
                (correct[m] if sel == truth else wrong[m]).add(k)
            if pub and 1 <= len(issued) <= 3 and truth in issued:
                hit[m].add(k)
            check(r['unique'] == bit(k in correct[m]) and r['wrong_first'] == bit(k in wrong[m])
                  and r['top3'] == bit(k in hit[m]) == opp[k][m+'_hit'], 'rank outcomes', k, m)
            loss = abs(d-dh) if sel == truth else d+dh
            check(abs(loss-float(r['L1'])) < 1e-13, 'vector L1', k, m)
        summary[m] = dict(n=len(keys), published=len(correct[m])+len(wrong[m]),
                          not_published=len(keys)-len(correct[m])-len(wrong[m]),
                          R3_count=len(hit[m]), R1_count=len(correct[m]), wrong=len(wrong[m]),
                          mean_d_hat_wrong=mean(float(values[k]['d_hat']) for k in wrong[m]),
                          correct_conditional_MAE=mean(float(values[k]['L1']) for k in correct[m]),
                          mean_L1=mean(float(r['L1']) for r in values.values()))
    both = wrong[A] & wrong[B]
    same = {k for k in both if rows[A][k]['member_hat'] == rows[B][k]['member_hat']}
    for m in (A, B):
        summary[m].update(mean_d_hat_both_wrong=mean(float(rows[m][k]['d_hat']) for k in both),
                          mean_d_hat_same_wrong_rod=mean(float(rows[m][k]['d_hat']) for k in same))
    first = table(V2+'wrong_first_step.csv', 'g j candidate')
    needed = {k+(rows[B][k]['member_hat'],) for k in wrong[B]}
    tr = table(V1+'traces.csv', CASE+' candidate branch step',
               lambda r: r['branch'] == '0a-P' and r['step'] == '1'
               and key(r, CASE+' candidate') in needed)
    check(needed == {('submit',)+k for k in first} == {k[:4] for k in tr}, 'step records')
    details, delta = [], {}
    for k in keys:
        a, b, s, o = rows[A][k], rows[B][k], sw[k+(A, B)], opp[k]
        in_pool = a['member'] in a['pool'].split('|')
        cell = ('pool' if in_pool else 'omitted') + ('_alarm' if int(a['gate']) else '_quiet')
        delta[k] = float(b['L1'])-float(a['L1'])
        check(cell == o['cell'] and abs(float(s['delta_L1'])-delta[k]) < 1e-13, 'L1 by strata', k)
        t = {}
        if k in wrong[B]:
            t = tr[k+(b['member_hat'], '0a-P', '1')]
            f = first[k[1:]+(b['member_hat'],)]
            check(t['status'] == f['status'] and float(t['after']) == float(f['d_after'])
                  and float(f['d_hat']) == float(b['d_hat']), 'first step', k)
        details.append(dict(group=k[0], g=k[1], j=k[2], row=a['row'], cell=cell, truth=a['member'],
                            d=a['d'], physics5_id=a['member_hat'], proxy_id=b['member_hat'],
                            physics5_d=a['d_hat'], proxy_d=b['d_hat'], physics5_L1=a['L1'],
                            proxy_L1=b['L1'], delta_L1=delta[k], proxy_wrong_step1=t.get('status', ''),
                            trace_line=t.get('_line',''), v102_physics_line=a['_line'],
                            v102_proxy_line=b['_line'], v103_opp_line=o['_line'], v103_switch_line=s['_line']))
    csv_result('45primary.csv', details)
    summary.update(method_order='0a-P5 minus physics5', joined_v103_all_scopes=len(cases),
                   both_wrong=len(both), same_wrong_rod=len(same),
                   changed_rod=sum(rows[A][k]['member_hat'] != rows[B][k]['member_hat'] for k in keys),
                   proxy_wrong_step1=Counter(r['status'] for r in tr.values()),
                   gained_R1=sorted(correct[B]-correct[A]), lost_R1=sorted(correct[A]-correct[B]),
                   gained_R3=sorted(hit[B]-hit[A]), lost_R3=sorted(hit[A]-hit[B]),
                   mean_L1_no_update=mean(float(r['d']) for r in rows[A].values()),
                   delta_L1=mean(delta.values()), cells={})
    for cell in ('pool_alarm', 'omitted_alarm', 'pool_quiet', 'omitted_quiet'):
        ids = [k for k in keys if opp[k]['cell'] == cell]
        contribution = fsum(delta[k] for k in ids)/len(keys)
        summary['cells'][cell] = dict(n=len(ids), contribution=contribution,
                                      share_of_net_delta=contribution/summary['delta_L1'])
    return summary


def bent():
    fields = 'layout method id'
    scores = table(BENT+'scored.csv', fields, lambda r: r['layout'] in LAYOUTS)
    local = table(BENT+'local.csv', fields, lambda r: r['layout'] in LAYOUTS)
    screen = table(BENT+'screen.csv', 'layout method scope', lambda r: r['layout'] in LAYOUTS)
    mech = table(BENT+'mechanisms.csv', 'layout method mech', lambda r: r['layout'] in LAYOUTS)
    ids = [str(i) for i in range(1344)]
    check(scores.keys() == {(l,m,i) for l in LAYOUTS for m in ('node','local') for i in ids},
          'missing scored case')
    check(local.keys() == {(l,'local',i) for l in LAYOUTS for i in ids}, 'missing local case')
    details, totals = [], {}
    for l in LAYOUTS:
        totals[l] = {}
        for m in ('node','local'):
            totals[l][m] = {}
            for truth in ('B','BM','H','M'):
                k = l, m, truth
                agg, confusion = screen[k], mech[k]
                n = Counter()
                preds = Counter()
                for i in ids:
                    r = scores[l,m,i]
                    if r['mech'] != truth:
                        continue
                    base = scores['Z72','node',i]
                    check(key(r,'mech member true_d true_r') == key(base,'mech member true_d true_r'),
                          'same id across layouts', l, m, i)
                    target = truth != 'H'
                    rod, pred, alarm = r['member'], r['pred'], r['alarm'] == '1'
                    preds[pred] += 1
                    pre = r['pre'].split('|')
                    top = r['top'].split('|') if r['top'] else []
                    prehit = target and rod in pre
                    hit3 = target and alarm and 1 <= len(top) <= 3 and rod in top
                    hit1 = hit3 and r['first'] == rod
                    joint3, joint1 = hit3 and pred == truth, hit1 and pred == truth
                    refused = pred == 'R'
                    probe = m == 'local' and target and rod == r['fine']
                    flags = dict(prehit=prehit, hit3=hit3, hit1=hit1, joint3=joint3, joint1=joint1,
                                 mechref=refused, alarm=alarm, fine_true=probe,
                                 fine_wrong=(m == 'local' and target and not probe),
                                 false_alarm=(not target and alarm))
                    check(all(r[f] == bit(b) for f,b in flags.items()), 'flag mismatch', l, m, i)
                    n.update({f:int(b) for f,b in flags.items()})
                    n['n'] += 1
                    n.update({f:int(r[f]) for f in ('failed','absent','missing','over_budget','locref')})
                    n['label_only_correct'] += pred == truth
                    if m == 'local':
                        p, node = local[l,m,i], scores[l,'node',i]
                        cols = 'pre initial fine reads alarm top first pred locref status'
                        check(key(p,cols) == key(r,cols) and r['pre'] == node['pre']
                              and r['initial'] == node['alarm'] and pre[0] == p['fine'],
                              'local publication and fine rod', l, i)
                        n['cancelled_alarm'] += int(node['alarm']) > int(alarm)
                        if truth in ('B','BM'):
                            n['missed_screen_no_alarm'] += not prehit and not alarm
                            n['missed_screen_alarm'] += not prehit and alarm
                            n['hit1_R'] += hit1 and refused
                            n['hit1_explicit_wrong'] += hit1 and not refused and pred != truth
                            n['hit1_fine_true_R'] += hit1 and probe and refused
                            n['hit1_fine_wrong_R'] += hit1 and not probe and refused
                            n['prehit_fine_wrong'] += prehit and not probe
                            n['prehit_no_hit1'] += prehit and not hit1
                            n['missed_screen_hit1'] += not prehit and hit1
                            details.append(dict(layout=l, method=m, id=i, truth=truth, member=rod,
                                                pre=r['pre'], fine=r['fine'], first=r['first'],
                                                alarm=r['alarm'], pred=pred, prehit=bit(prehit),
                                                hit1=bit(hit1), joint1=bit(joint1), mechref=bit(refused),
                                                scored_line=r['_line'], local_line=p['_line'],
                                                screen_line=agg['_line'], mechanisms_line=confusion['_line']))
                check(n['n'] == 336 and all(n[f] == int(agg[f]) for f in n.keys() & agg.keys()),
                      'screen totals', k, n)
                check(all(preds[c] == int(confusion[c]) for c in ('H','M','B','BM','R')),
                      'mechanism labels', k)
                totals[l][m][truth] = dict(n, pred_counts=preds, screen_line=agg['_line'],
                                           mechanisms_line=confusion['_line'])
    csv_result('45bent.csv', details)
    return totals


def run(create=False):
    for path, loc in [(V2+'README.md','L3-37'), (V2+'reproduction.md','L3-20,26,32'),
                      (V3+'README.md','L3-50'), (V3+'reproduction.md','L15,30,35'),
                      ('S2-04/review/delta_20261225/review.md','L3-9'),
                      (BENT+'README.md','L3-67'), (BENT+'reproduction.md','L63-66')]:
        read_source(path,loc)
    report = {'version':'S3-01/1.0', 'as_of':'2026-12-25',
              'purpose':'archived evaluation only, no new simulations or inference'}
    report['S2-04_endpoints'], new = endpoints()
    report['S2-04_primary'] = primary(new)
    del new
    report['S2-05_G35'] = bent()
    csv_result('sources45.csv', sources)
    report['artifacts_sha256'] = {name:sha256(data).hexdigest() for name,data in outputs.items()}
    outputs['audit45.json'] = (json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode('utf-8')
    for name,data in outputs.items():
        path = DEST/name
        if not path.exists() and create:
            with path.open('xb') as f:
                f.write(data)
        check(path.read_bytes() == data, 'archived output differs, use a new version', name)
        print(name, len(data), sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    run(parser.parse_args().write)
