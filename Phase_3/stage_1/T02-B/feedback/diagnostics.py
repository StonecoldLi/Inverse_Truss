"""Read-only post hoc diagnostics on the existing T02-B v1.1 submissions.

The evaluation-health operating points are sensitivity bounds only. No threshold or
prediction is updated. Only the six derived CSVs are written under feedback/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'feedback'
REVIEW = BASE.parent / 'T02-B_Review'
LOGS = {
    'C2': ('proxy0a/C2_211249_042378.json', 'proxy11/C2_211259_215781.json'),
    'F1': ('proxy0a/F1_211303_414127.json', 'proxy11/F1_211349_893248.json'),
}
KEYS = ['graph', 'points', 'noise', 'method', 'scope']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(filename):
    return json.loads((BASE / filename).read_bytes())


def frame(filename):
    return pd.read_csv(BASE / filename, encoding='utf-8-sig', float_precision='round_trip')


def arrays(filename, fields=None):
    with np.load(BASE / (filename + '.npz'), allow_pickle=False) as f:
        return {k: f[k] for k in (fields or f.files)}


def audit_main(a):
    review = frame(REVIEW / 'recomputed_main_table.csv')
    m = a.merge(review, on=KEYS + ['n'], validate='one_to_one')
    require(len(m) == len(a) == len(review) == 160, 'main keys and denominators')
    counts = ['alarm', 'hit', 'top_hit', 'health_n', 'false_alarm', 'err05',
              'refusal', 'screen_missed']
    fields = dict(top_hit_rate='top_hit_rate', false_alarm_rate='false_rate',
                  mae_on_hit='mae_on_hit', l1_sum='l1')
    tab = m[KEYS + ['n']].copy()
    for tag in ['indep_', 't02b_']:
        tab[tag+'count_disagreements'] = sum((m[tag+k] != m[k]).astype(int) for k in counts)
        require(not tab[tag+'count_disagreements'].any(), 'count mismatch')
        for k, col in fields.items():
            delta = (m[tag+k]-m[col]).abs()
            require(m[tag+k].isna().equals(m[col].isna()), 'undefined denominators')
            require(delta.dropna().max() <= (1e-8 if k == 'l1_sum' else 1e-10), k)
            tab[tag+'abs_diff_'+k] = delta
    tab['passed'] = 1
    return tab


def alarm_at(a, threshold):
    return (a['gap'] > 1e-7+1e-10*a['d0']) & (a['score'] > threshold)


def outcomes(a, truth, alarm=None):
    if alarm is None:
        alarm = a['alarm'].astype(bool)
    eligible = (truth >= 0) & alarm & (a['group'] > 0) & (a['group'] <= 3)
    first = eligible & (a['group'] == 1) & (truth == a['top'][:, 0])
    top = eligible & (truth[:, None] == a['top']).any(axis=1)
    return {'alarm': alarm, 'hit': first, 'top': top}


def report_actions(g, ns, met, scopes, kinds, A, B, audit, records):
    for name, ix in scopes.items():
        for kind in ['all', 'new', 'load', 'repeat', 'none']:
            take = ix if kind == 'all' else ix & (kinds == kind)
            triggered = np.count_nonzero(take & (kinds != 'none'))
            row = dict(graph=g, noise=ns, method=met, scope=name, kind=kind, n=take.sum(),
                       trigger=triggered, current_scalars=triggered, historical_scalars=triggered)
            for key in ['alarm', 'hit', 'top']:
                pre, post = A[key][take], B[key][take]
                row.update({key+'_A': pre.sum(), key+'_post': post.sum(),
                            key+'_gain': (~pre & post).sum(), key+'_loss': (pre & ~post).sum(),
                            key+'_net': post.sum()-pre.sum()})
            if met == 'pick' and name != 'healthy' and kind != 'all':
                prior = audit['pick_net_gain_by_action_kind'][g+'_'+ns+'_'+name][kind]
                require((row['n'], row['hit_net'], row['top_net']) ==
                        (prior['n'], prior['net_hit_gain'], prior['net_top_hit_gain']), 'action attribution')
            records.append(row)


def matched(g, ns, met, scopes, truth, initial, method, cuts, audit, records):
    health = scopes['healthy']
    target = int(initial['alarm'][health].sum())
    # This uses only healthy rows. The qualifying threshold is any value in [lo,hi).
    eligible = method['gap'] > 1e-7 + 1e-10 * method['d0']
    healthy_scores = np.sort(method['score'][health & eligible])
    require(0 < target < len(healthy_scores), 'target outside range')
    lo, hi = healthy_scores[-target-1:-target+1] if target > 1 else healthy_scores[-2:]
    require(lo < hi and lo > 0, 'no separating operating point')
    end = np.nextafter(hi, -np.inf)
    left, right = alarm_at(method, lo), alarm_at(method, end)
    require(left[health].sum() == right[health].sum() == target, 'health count')
    require(alarm_at(method, hi)[health].sum() < target, 'upper end must be excluded')
    require(alarm_at(method, np.nextafter(lo, -np.inf))[health].sum() > target, 'lower bound')
    original = outcomes(method, truth)
    maximal = outcomes(method, truth, left)
    minimal = outcomes(method, truth, right)
    base = outcomes(initial, truth)
    for name, ix in scopes.items():
        if name == 'healthy':
            continue
        row = dict(graph=g, noise=ns, method=met, scope=name, n=ix.sum(), health_n=health.sum(),
                   fa_target=target, fa_original=original['alarm'][health].sum(),
                   cut_A=cuts[g+'_'+ns+'_A'], cut_original=cuts[g+'_'+ns+'_'+met],
                   lower_inclusive=lo, upper_exclusive=hi)
        for key in ['hit', 'top']:
            prior = base[key][ix].sum()
            best, worst = maximal[key][ix].sum(), minimal[key][ix].sum()
            row.update({key+'_A': prior, key+'_original': original[key][ix].sum(),
                        key+'_min': worst, key+'_max': best,
                        key+'_net_min': worst-prior, key+'_net_max': best-prior})
        if met == 'pick':
            review = audit['matched_far_counterfactual'][g+'_'+ns]['pick_at_matched_eval_FA']
            require((target, lo, row['hit_max'], row['top_max']) ==
                    (review['fa'], review['th'], review[name]['hit'], review[name]['top_hit']),
                    'review point')
        records.append(row)


def step_check(g, ns, key, truth, rates, initial, records):
    p = arrays('submitted/'+key+'_stepA')
    v = arrays('visible/'+key)
    r = arrays('registry/'+g, ('T','rho'))
    n = len(v['nodes'])
    y = (v['current'] - v['baseline']) / (np.sqrt(2)*v['sigma'])
    t = r['T'][:, :n, :2] / (np.sqrt(2)*v['sigma'])
    j = truth.clip(min=0)
    f = 1 - .05*r['rho'][j]
    sq = (t[j]**2).sum(axis=(1,2))
    active = (sq/f**4 > 1e-20) & (truth >= 0)
    coeff = np.divide((y*t[j]).sum(axis=(1,2)), sq, out=np.zeros_like(sq), where=active)
    # Unconstrained update at the true member, before FE rescoring of all members.
    raw = .05 + f**2*(coeff-.05/f)
    if ns == 'none':
        exact = rates + r['rho'][j]*(rates-.05)**2/(1-r['rho'][j]*rates)
        require(np.max(np.abs(raw[active]-exact[active])) < 1e-6, 'clean step formula')
    A, one = outcomes(initial, truth), outcomes(p, truth)
    hit = one['hit']
    require(np.allclose(p['d'][hit, 0], np.clip(raw[hit],0,.8), atol=1e-8, rtol=0), 'step hit amplitude')
    for rate in (.5, .8):
        ix = rates == rate
        valid = ix & active
        correct = ix & hit
        records.append(dict(graph=g, noise=ns, d=rate, n=ix.sum(), active=valid.sum(),
                            near_zero=(ix & ~active).sum(), raw_median_true=np.median(raw[valid]),
                            true_above_d=(raw[valid]>rate).sum(), true_clipped_high=(raw[valid]>.8).sum(),
                            alarm=one['alarm'][ix].sum(), hit=correct.sum(), top=one['top'][ix].sum(),
                            clipped_high_hits=(raw[correct]>.8).sum(), A_hit=A['hit'][ix].sum(),
                            A_top=A['top'][ix].sum(),
                            mae_on_hit=np.abs(p['d'][correct,0]-rate).mean() if correct.any() else None))


def main():
    main_table = frame('main.csv')
    comparisons = audit_main(main_table)
    audit = read_json(REVIEW / 'biases_and_fairness_audit.json')
    cuts = read_json('submitted/calibration.json')
    config = read_json('config.json')['graphs']
    kind_map = frame('actions.csv').set_index(['graph','action']).kind.to_dict()
    eq, actions, steps, timing, threshold = [], [], [], [], []
    for g in ('C2','F1'):
        prep = {'A': config[g]['first_prepare_ms']/1000,
                'D0': read_json(LOGS[g][0])['result']['candidates_inc_jvp_sec'],
                'B11': read_json(LOGS[g][1])['candidate_sec']}
        for ns in ('none', 'main', 'fixed'):
            key = g + ('_sparse' if ns == 'none' else '_'+ns+'_eval')
            labels = arrays('private/'+key, ('i', 'd'))
            truth, rates = labels['i'], labels['d']
            initial = arrays('submitted/'+key+'_A')
            step_check(g,ns,key,truth,rates,initial,steps)
            if ns == 'none':
                continue
            scopes = {'healthy': truth < 0, 'primary': np.isin(rates,[.1,.25]),
                      'strong': np.isin(rates,[.5,.8])}
            require(scopes['healthy'].sum()==512 and sum(x.sum() for x in scopes.values())==len(rates),
                    'independent healthy checks')
            table = main_table[(main_table.graph==g)&(main_table.noise==ns)]
            for met in table.method.unique():
                submitted = arrays('submitted/'+key+'_'+met)
                calib = arrays('submitted/'+g+'_'+ns+'_cal_'+met, ('score',))['score']
                cutoff = cuts[g+'_'+ns+'_'+met]
                require(len(calib)==512 and np.partition(calib,487)[487]==cutoff, 'rank 488')
                require(np.array_equal(alarm_at(submitted, cutoff),submitted['alarm']), 'eval alarm')
                threshold.append(dict(graph=g,noise=ns,method=met,cal_n=len(calib),rank=488,
                                      cutoff=cutoff,check_n=scopes['healthy'].sum(),
                                      false_alarms=submitted['alarm'][scopes['healthy']].sum(),passed=1))
                if met in prep:
                    for name in ('primary','strong'):
                        ix=scopes[name]
                        r=table[(table.method==met)&(table.scope==name)].iloc[0]
                        p50,p95=np.percentile(submitted['ms'][ix], [50,95])
                        require(np.allclose([r.p50_ms,r.p95_ms],[p50,p95],rtol=0,atol=1e-12),'timing')
                        timing.append(dict(graph=g,noise=ns,method=met,scope=name,n=ix.sum(),
                                           prep_sec=prep[met],p50_ms=p50,p95_ms=p95))
                if met in ('pick','random','repeat'):
                    kinds=np.array(['none' if a<0 else kind_map[g,a] for a in submitted['action']])
                    report_actions(g,ns,met,scopes,kinds,outcomes(initial,truth),
                                   outcomes(submitted,truth),audit,actions)
                    matched(g,ns,met,scopes,truth,initial,submitted,cuts,audit,eq)
    outputs = {'equal_fa': eq, 'by_action': actions, 'step_boundary': steps,
               'timing': timing, 'main_check': comparisons, 'threshold_check': threshold}
    for name, tab in outputs.items():
        pd.DataFrame(tab).to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')
    return {name:len(tab) for name,tab in outputs.items()}
