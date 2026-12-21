"""Offline audit of coverage, exclusions, paired strata, and recorded process failures."""
import csv
import json
import numpy as np
import pandas as pd

BLOCK = ['graph', 'points', 'noise', 'method']
KEY = BLOCK + ['row']
LABEL = ['member', 'role', 'd', 'rep', 'scope', 'trigger']
FIELDS = KEY + LABEL + ('alarm best top top_n first_n hit top_hit estimate issued valid refusal failed '
                        'wrong budget in_screen kept_healthy').split()
ORIG = 'A gridA D0 B11 A10_D0 D010 A10_B11 B1110 stepA stepD0 stepB11'.split()
EXTRA = 'shared ignored restricted restricted_random restricted_shared random_shared repeat_only nominal nominal_random'.split()


def require(test, label):
    if not test:
        raise ValueError(str(label))


def same(a, b, label):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  check_dtype=False, check_exact=True, obj=str(label))


def rows(base, extra):
    ledger = base / ('feedback/cases.csv.gz' if extra else 'cases.csv')
    t = pd.read_csv(ledger, usecols=FIELDS, dtype={'top': str}, float_precision='round_trip', low_memory=False)
    require(not t.duplicated(KEY).any(), ledger)
    expected = {}
    for g, m, p, full in [('C2', 336, 8, 72), ('F1', 432, 12, 120)]:
        for ns in ('main', 'fixed'):
            for meth in EXTRA if extra else ORIG + ['pick', 'random', 'repeat']:
                expected[g, p, ns, meth] = 16*m + 512
        if not extra:
            for n, methods in [(p, ORIG), (full, ['A'])]:
                for meth in methods:
                    expected[g, n, 'none', meth] = 4*m + 1 + int(g == 'C2')
    require(t.groupby(BLOCK).size().to_dict() == expected, 'batch layout')
    for k, r in t.groupby(BLOCK):
        require(np.array_equal(np.sort(r.row), np.arange(1, expected[k]+1)), k)
    truth = t.member.notna()
    require((t.scope.eq('healthy') == ~truth).all(), 'healthy label')
    require((t.loc[~truth, 'd'] == 0).all(), 'healthy rate')
    for scope, ds in [('primary', [.10, .25]), ('strong', [.50, .80]), ('boundary', [.24137038778663386])]:
        require(t.scope.eq(scope).equals(t.d.isin(ds)), scope)
    for col in 'alarm hit top_hit trigger issued valid refusal failed wrong kept_healthy in_screen'.split():
        require(t[col].isin([0, 1]).all(), col)
    # Recompute decisions from the issued candidate IDs rather than trusting the hit flags.
    decisions = t.alarm.eq(1) & t.refusal.eq(0) & t.failed.eq(0)
    issued = decisions & t.first_n.eq(1)
    require(t.issued.eq(1).equals(issued) and t.best.notna().equals(issued)
            and t.estimate.notna().equals(issued) and t.kept_healthy.eq(0).equals(issued), 'issued')
    require(t.top.notna().equals(decisions) and t.top_n.between(0, 3).all(), 'top list')
    require(t.refusal.eq(1).equals(t.first_n.eq(0) | (t.alarm.eq(1) & t.first_n.gt(3))), 'refusal rule')
    require(t.refusal.eq(1).equals(t.budget.eq(0)), 'observed zero screen budget')
    for g, mid in [('C2', 336), ('F1', 432)]:
        u = t.loc[t.graph.eq(g) & decisions]
        ids = u.top.str.split('|', regex=False, expand=True).astype(float)
        require(ids.count(axis=1).eq(u.top_n).all() and ids[0][u.issued.eq(1)].eq(u.best[u.issued.eq(1)]).all(), 'nominees')
        v = ids.to_numpy()
        require(np.all(np.isnan(v) | ((v == np.floor(v)) & (v >= 1) & (v <= mid))), 'member domain')
        require(not any((v[:, i] == v[:, j]).any() for i in range(v.shape[1]) for j in range(i)), 'repeated member')
        require(np.array_equal((v == u.member.to_numpy()[:, None]).any(axis=1), u.top_hit), 'top coverage')
    require(t.loc[~decisions, 'top_hit'].eq(0).all() and t.loc[~decisions, 'top_n'].eq(0).all(), 'empty nominations')
    hit = issued & t.member.eq(t.best)
    require(t.hit.eq(1).equals(hit) and t.valid.eq(1).equals(hit) and t.wrong.eq(1).equals(issued & ~hit), 'first')
    t['miss'] = (truth & t.top_hit.eq(0)).astype(int)
    t['unresolved_alarm'] = (truth & t.alarm.eq(1) & ~issued & t.refusal.eq(0)).astype(int)
    t['no_alarm_nonrefusal'] = (truth & t.alarm.eq(0) & t.refusal.eq(0)).astype(int)
    t['wrong_not_top'] = (truth & t.wrong.eq(1) & t.top_hit.eq(0)).astype(int)
    t['missed_screen'] = (truth & t.in_screen.eq(0) & t.refusal.eq(0)).astype(int)
    require(np.array_equal(t.miss, (truth & t.refusal.eq(1)).astype(int) + t.no_alarm_nonrefusal +
                           t.unresolved_alarm + t.wrong_not_top), 'miss components')
    return t


def index_and_misses(base, t, s):
    # Every method, including the supplemental ones, must have the same case labels as A.
    keys = ['graph', 'points', 'noise', 'row']
    a = t[t.method.eq('A')].set_index(keys)
    for table in (t, s):
        ref = a.reindex(pd.MultiIndex.from_frame(table[keys]))
        same(table[LABEL], ref[LABEL], 'paired labels and trigger')
    for (g, p, noise), u in a.reset_index().groupby(keys[:3]):
        nr = 1 if noise == 'none' else 4
        count = 336 if g == 'C2' else 432
        regular = u[u.scope.isin(['primary', 'strong'])]
        actual = pd.MultiIndex.from_frame(regular[['member', 'd', 'rep']]).sort_values()
        expected = pd.MultiIndex.from_product([range(1, count+1), [.1, .25, .5, .8], range(nr)])
        require(actual.equals(expected), (g, p, noise, 'member x rate x rep'))
        require(sorted(u.loc[u.scope.eq('healthy'), 'rep']) == list(range(1 if nr == 1 else 512)), 'health index')
        require(u.loc[u.scope.eq('boundary'), 'member'].tolist() == ([157] if g == 'C2' and nr == 1 else []), 'boundary')
    failed = pd.read_csv(base/'failures.csv')
    require(failed.empty and not t.failed.any() and not s.failed.any() and set(KEY+['failed']) <= set(failed), 'failed keys')
    cols = KEY + ['scope', 'd', 'member', 'rep', 'alarm', 'best', 'in_screen', 'refusal', 'failed']
    obs = pd.read_csv(base/'misses.csv', float_precision='round_trip').sort_values(KEY).reset_index(drop=True)
    ref = t.loc[t.miss.eq(1), cols].sort_values(KEY).reset_index(drop=True)
    require(set(obs.columns) == set(cols) and not obs.duplicated(KEY).any(), 'miss keys')
    rest = [x for x in cols if x != 'd']
    same(obs[rest], ref[rest], 'missed rows')
    diff = (ref.d-obs.d).abs()
    require(diff.le(1e-16).all() and (diff.eq(0) | ref.scope.eq('boundary')).all(), 'only interpolated d rounded')
    return ref[diff.ne(0)].assign(d_export=obs.d, abs_diff=diff)


def bands(base, t, s):
    dist = pd.read_csv(base/'analysis/distances.csv', float_precision='round_trip')
    dist = dist[dist.points.isin([8, 12])].copy()
    dist['sparse_band'] = np.select([dist.D0.le(1), dist.D1.le(1)], ['near_health', 'near_competitor'], 'separated')
    require(len(dist) == 6144 and dist.sparse_band.eq(dist.band).all(), 'distance classes')
    keys = ['graph', 'points', 'noise', 'member', 'd']
    init = t[(t.noise != 'none') & t.member.notna() & t.method.isin(['A', 'pick', 'repeat', 'random'])]
    joint = pd.concat([init, s[s.member.notna()]], ignore_index=True)
    joint = joint.merge(dist[keys+['sparse_band']], on=keys, how='left', validate='many_to_one')
    require(joint.sparse_band.notna().all(), 'distance lookup')
    k = ['graph', 'noise', 'row']
    ref = joint[joint.method.eq('A')][k+['top_hit']].rename(columns={'top_hit':'initial_top'})
    joint = joint.merge(ref, on=k, how='left', validate='many_to_one')
    joint['net'] = joint.top_hit - joint.initial_top
    joint['gain'] = joint.net.gt(0).astype(int)
    joint['loss'] = joint.net.lt(0).astype(int)
    panel = pd.read_csv(base/'analysis/migration_hits.csv', float_precision='round_trip')
    view = panel[(panel.subset == 'all') & (panel.original_band == 'all') & (panel.sparse_band != 'all')]
    dims = ['graph', 'points', 'noise', 'd', 'method', 'sparse_band']
    nums = ['alarm', 'hit', 'top_hit', 'wrong']
    grouped = joint[joint.method.isin(['A', 'pick'])].groupby(dims)
    calc = grouped[nums].sum().assign(cases=grouped.size()).reset_index()
    original = view[view.method.isin(['A', 'pick'])][dims+nums+['cases']]
    same(calc.sort_values(dims), original.sort_values(dims), 'published migration cells')
    idx = ['graph', 'noise', 'method', 'scope', 'sparse_band']
    groups = joint.groupby(idx)
    summary = groups[['initial_top','top_hit','gain','loss','net','trigger','alarm','hit','wrong']].sum()
    summary = summary.assign(n=groups.size()).reset_index()
    recommended = summary[(summary.method == 'pick') & (summary.scope == 'primary') & (summary.noise == 'main')]
    ordered = recommended.sort_values(['graph','sparse_band'])[['initial_top','top_hit','n']].values.tolist()
    require(ordered == [[44,62,356],[1,3,2284],[31,34,48],[53,68,396],[3,2,2980],[56,65,80]], 'v1.6 lines 374-375')
    return summary, len(calc)


def threads(record):
    if record is None:
        return 'missing'
    counts = list(record['readback'].values()) if isinstance(record, dict) else [x['num_threads'] for x in record]
    require(counts and all(x == 1 for x in counts), 'thread readback')
    return '1'


def logs(base):
    audit, denied = [], []
    for folder in ('logs', 'proxy0a', 'proxy11', 'feedback/logs'):
        for f in sorted((base/folder).glob('*.json')):
            r = json.loads(f.read_bytes())
            if 'access' in r:
                events = r['access']
            else:
                with f.with_suffix('.csv').open(encoding='utf-8-sig', newline='') as fp:
                    events = list(csv.DictReader(fp))
            bad = [e for e in events if not int(e['allowed'])]
            require(len(events) == r.get('events',len(events)) and len(bad) == r.get('blocked',len(bad)), f)
            begin, end = threads(r.get('before')), threads(r.get('after'))
            require(begin == '1' and (end == '1') == r['ok'], f)
            step = r.get('stage', folder)
            status = 'ok'
            for e in bad:
                kind = 'cache' if not int(e['write']) and e['path'].endswith('.pyc') else 'aux_write'
                if kind == 'aux_write':
                    require(step == 'grade' and int(e['write']) and e['path'].endswith('/feedback/holdout/checks.csv'), e)
                denied.append(dict(log=f.name, kind=kind, time=e['time'], path=e['path'], write=int(e['write'])))
            perm = r.get('result', {}) if step == 'verify' else {}
            if not r['ok']:
                if step == 'summarize':
                    require('TypeError' in r['error'] and 'validate' in r['error'], f)
                    status = 'pandas_join_validate'
                else:
                    require(step == 'grade' and 'PermissionError' in r['error'] and len(bad) == 1, f)
                    times = [e['time'] for e in events if int(e['allowed']) and int(e['write'])
                             and e['path'].endswith('/feedback/cases.csv.gz')]
                    require(len(times) == 1 and times[0] < bad[0]['time'], 'output open order')
                    require(not (base/'feedback/holdout/checks.csv').exists(), 'historical auxiliary')
                    status = 'aux_write_denied'
            elif perm.get('failed', 0):
                status = 'permutation_disagreement'
            audit.append(dict(folder=folder, log=f.name, stage=step, ok=int(r['ok']), finding=status,
                              events=len(events), blocked=len(bad), before=begin, after=end,
                              permutation_failures=perm.get('failed', 0), fixed_cut_changes=perm.get('frozen_cut_alarm_changes',0)))
    p, b = pd.DataFrame(audit), pd.DataFrame(denied)
    require(len(p) == 33 and p.ok.sum() == 31 and p.events.sum() == 8334, 'process count')
    require(b.kind.value_counts().to_dict() == {'cache':16, 'aux_write':1}, 'blocked events')
    first = pd.read_csv(base/'history/permutation_failures.csv')
    last = pd.read_csv(base/'validation/permutation.csv')
    require(len(first) == p.permutation_failures.sum() == 19 and first.failed.eq('action').all()
            and not first.duplicated(['batch','index0']).any(), 'historical nonfatal action mismatches')
    require(last.rows.sum() == last.passed.sum() == 34822 and last.action_rows.sum() == last.same_actions.sum() == 28672
            and last.frozen_cut_alarm_changes.sum() == 2
            and last.loc[last.frozen_cut_alarm_changes > 0, 'batch'].str.endswith('_cal').all(), 'revised permutation')
    return p, b


def main(base, out):
    t, s = rows(base, False), rows(base, True)
    rounding = index_and_misses(base, t, s)
    strata, n_cells = bands(base, t, s)
    processes, denied = logs(base)
    counts = []
    for label, a in [('1.1',t), ('supplement',s)]:
        g = a.groupby(BLOCK+['scope'])
        metrics = ('alarm hit top_hit miss wrong refusal failed issued no_alarm_nonrefusal '
                   'unresolved_alarm wrong_not_top missed_screen').split()
        counts.append(g[metrics].sum().assign(n=g.size(), version=label).reset_index())
    totals = pd.concat(counts, ignore_index=True)
    nonunique = t[(t.refusal == 1) | (t.unresolved_alarm == 1)]
    tables = {'counts':totals, 'nonunique':nonunique, 'rounding':rounding, 'bands':strata,
              'process':processes, 'blocked':denied}
    if out is not None:
        for tag, df in tables.items():
            df.to_csv(out/('exc_'+tag+'.csv'), index=False, encoding='utf-8-sig')
    return dict(original_rows=len(t), original_damage=int(t.member.notna().sum()), misses=int(t.miss.sum()),
                misses_rounding=len(rounding), refusal=int(t.refusal.sum()), refusal_healthy=int(t.loc[t.member.isna(),'refusal'].sum()),
                unresolved_alarm=int(t.unresolved_alarm.sum()), failed_rows=int(t.failed.sum()+s.failed.sum()),
                supplement_rows=len(s), supplement_misses=int(s.miss.sum()), supplement_refusal=int(s.refusal.sum()),
                migration_cells=n_cells, k2b_primary_cells=6, processes=len(processes), unsuccessful=int((1-processes.ok).sum()),
                events=int(processes.events.sum()), denied=len(denied), missing_end_readback=int(processes.after.eq('missing').sum()))
