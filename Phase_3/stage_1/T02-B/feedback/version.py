"""Reconstruct the two recorded submissions. Never open any load or FE archive."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
EVIDENCE = (
    ('1.0', 'identify_211831_516434', 'score_212142_857763'),
    ('1.1', 'identify_212750_149747', 'score_212849_001869'),
)


def check(ok, key):
    if not ok:
        raise ValueError(key)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def current(key):
    # Use captured v1.1 evidence for documents subsequently annotated.
    saved = OUT / 'original' / key
    return (saved if saved.is_file() else ROOT / key).read_bytes()


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def publish(name, raw):
    target = OUT / name
    if target.is_file():
        check(target.read_bytes() == raw, 'earlier receipt differs: ' + name)
    else:
        with target.open('xb') as stream:
            stream.write(raw)
    return sha(raw)


def write(name, values):
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=list(values[0]))
    writer.writeheader()
    writer.writerows(values)
    return publish(name, text.getvalue().encode('utf-8-sig'))


def timeline(get, version, identify, score):
    raw = get('submitted/index.json')
    index = json.loads(raw)
    hold = get('validation/holdout_open.json')
    rec = json.loads(hold)
    log = json.loads(current('logs/' + score + '.json'))
    job = json.loads(current('logs/' + identify + '.json'))
    audit = rows(current('logs/' + score + '.csv'))
    check(log['ok'] and job['ok'], 'incomplete')
    check(job['result']['submitted'] == rec['index_sha'] == sha(raw) ==
          log['result']['submission'], 'submit digest')
    check(index['submitted'] == rec['submitted'] and rec['files'] == 136, 'submit')
    check(len(index['files']) == 137 and sum(k.endswith('.npz') for k in index['files']) == 136, 'file count')
    for group in ('files', 'source'):
        for key, h in index[group].items():
            check(sha(get(key)) == h, (version, key))
    for key, h in log['code'].items():
        check(sha(get(key)) == h, (version, key))
    receipt_at = min(a['time'] for a in audit if a['path'].endswith('/validation/holdout_open.json')
                     and a['write'] == a['allowed'] == '1')
    opened_at = {g: min(a['time'] for a in audit if a['path'].endswith('/dev_' + g + '_S1_01/main_x.npz')
                        and a['write'] == '0' and a['allowed'] == '1') for g in ('C2', 'F1')}
    check(job['started'] <= rec['submitted'] <= job['finished'] <= log['started'] <=
          rec['verified_before_open'] <= receipt_at <= opened_at['C2'] <= opened_at['F1']
          <= log['finished'], 'event order')
    return index, dict(version=version, **rec, receipt_sha256=sha(hold),
        identify_log=identify, score_log=score, receipt_written=receipt_at,
        first_logged_input_open=opened_at, score_end=log['finished'],
        cases_sha256=log['result']['cases'], case_count=log['result']['rows'])


def reconstruct(get):
    # main.csv had not yet been generated at archive time.
    key = lambda row: tuple(row[k] for k in ('graph', 'points', 'noise', 'method'))
    healthy = {key(r): r for r in rows(get('results.csv')) if r['scope'] == 'healthy'}
    schema = list(rows(current('main.csv'))[0])
    records = []
    for entry in rows(get('by_scope.csv')):
        h = healthy[key(entry)]
        entry.update(health_n=h['n'], false_alarm=h['alarm'], false_rate=h['alarm_rate'])
        records.append({k: entry[k] for k in schema})
    check(len(healthy) == 80 and len(records) == 160, 'v1.0 table keys')
    return sorted(records, key=lambda r:(r['graph'], int(r['points']), r['noise'], r['method'], r['scope']))


def inspect_batches(get, before, after):
    changed = [k for k, h in before['files'].items() if h != after['files'][k]]
    check(len(changed) == 8 and all(k.endswith('_pick.npz') for k in changed), 'revision scope')
    check(len(json.loads(get('submitted/calibration.json'))) == 56, 'thresholds')
    cases = {}
    clocks_only = []
    for name in changed:
        key = Path(name).stem[:-5]
        left = dict(np.load(io.BytesIO(get(name)), allow_pickle=False))
        right = dict(np.load(io.BytesIO(current(name)), allow_pickle=False))
        check(left.keys() == right.keys(), name)
        diff = left['action'] != right['action']
        changes = [{'index0': int(i), 'old': int(left['action'][i]), 'new': int(right['action'][i])}
                   for i in np.flatnonzero(diff)]
        check(changes == after['action_changes'][key], 'action changes ' + key)
        for field in left.keys() - {'ms'}:
            check(np.array_equal(left[field][~diff], right[field][~diff]), (name, field))
        if not changes:
            clocks_only.append(name)
        graph, noise, split = key.split('_')
        for i in np.flatnonzero(diff):
            eq = sorted(left['top'][i]) == sorted(right['top'][i])
            rec = dict(graph=graph, noise=noise, split=split, row=int(i)+1,
                       index0=int(i), changed_proposal_set=int(not eq))
            for ver, v in [('v10', left), ('v11', right)]:
                rec['action_' + ver] = int(v['action'][i])
                rec['alarm_' + ver] = int(v['alarm'][i])
                rec['score_' + ver] = float(v['score'][i])
            cases[graph, noise, split, str(i+1)] = rec
    return changed, clocks_only, cases


def compare_rows(get, events, cases):
    fields = ['n', 'alarm', 'hit', 'top_hit', 'valid', 'err05', 'err1e6', 'wrong',
              'refusal', 'failed', 'improved', 'l1']
    sources = (get, current)
    tables = []
    for event, source in zip(events, sources):
        raw = source('cases.csv')
        check(sha(raw) == event['cases_sha256'], 'cases digest')
        # Select only the pick rows for event-level version attribution.
        reader = csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding='utf-8-sig', newline=''))
        picks = {}
        for row in reader:
            if row['method'] == 'pick':
                key = (row['graph'], row['noise'], 'eval', row['row'])
                check(key not in picks, 'duplicate observation')
                picks[key] = row
        check(reader.line_num == event['case_count'] + 1, 'case count')
        tables.append(picks)
    left, right = tables
    check(left.keys() == right.keys() and len(left) == 26624, 'paired evaluations')
    for key, a in left.items():
        b = right[key]
        if key not in cases:
            check(all(a[k] == b[k] for k in a if k != 'ms'), key)
            continue
        check(a['action'] != b['action'], key)
        item = cases[key]
        for field in ('scope', 'member', 'role', 'd', 'rep'):
            check(a[field] == b[field], (key, field))
            item[field] = a[field]
        for lab, record in [('v10', a), ('v11', b)]:
            check(int(record['action']) == item['action_' + lab], key)
            for field in ('best','top','estimate','hit','top_hit','err05','err1e6','wrong','l1','improved'):
                item[field + '_' + lab] = record[field]
    for row in cases.values():
        if row['split'] == 'cal':
            for k in ('scope','member','role','d','rep'):
                row[k] = 'calibration' if k == 'scope' else ''
            for ver in ('v10','v11'):
                for k in ('best','top','estimate','hit','top_hit','err05','err1e6','wrong','l1','improved'):
                    row[k + '_' + ver] = ''
    versions = []
    for idx, source in enumerate(sources):
        groups = {}
        for row in tables[idx].values():
            groups.setdefault((row['graph'],row['noise'],row['d']), []).append(row)
        for r in rows(source('results.csv')):
            if r['method'] != 'pick':
                continue
            key = r['graph'], r['noise'], r['d']
            block = groups.pop(key)
            if idx == 0:
                versions.append(dict(graph=r['graph'], noise=r['noise'], scope=r['scope'], d=r['d']))
            dest = next(q for q in versions if (q['graph'],q['noise'],q['d']) == key)
            for k in fields:
                observed = len(block) if k == 'n' else math.fsum(float(v[k]) for v in block)
                check(math.isclose(observed, float(r[k]), rel_tol=1e-12, abs_tol=1e-12), (key, k))
                dest[k + ('_v10' if idx == 0 else '_v11')] = r[k]
        check(not groups, 'unmatched rows')
    for q in versions:
        for k in fields:
            q['change_' + k] = float(q[k+'_v11']) - float(q[k+'_v10'])
    check(len(versions) == 20, 'scope')
    return versions


def main():
    receipt = json.loads(current('history/receipt.json'))
    archive = ROOT / 'history/first.zip'
    check(sha(archive.read_bytes()) == receipt['zip_sha'], 'history zip')
    with ZipFile(archive) as z:
        check(len(z.namelist()) == receipt['count'] == len(receipt['files'])
              and set(z.namelist()) == set(receipt['files']), 'history membership')
        def prior(key):
            if key not in receipt['files']:
                return current(key)
            raw = z.read(key)
            check(sha(raw) == receipt['files'][key], key)
            return raw
        before, first = timeline(prior, *EVIDENCE[0])
        after, second = timeline(current, *EVIDENCE[1])
        check(before['files'].keys() == after['files'].keys() and
              after['previous'] == first['index_sha'] and
              first['score_end'] < receipt['time'] < second['submitted'], 'time chain')
        events = [first, second]
        changed, clocks_only, cases = inspect_batches(prior, before, after)
        versions = compare_rows(prior, events, cases)
        archive_table = reconstruct(prior)
    # Historical logs are evidence about this process only, not system-level isolation.
    logs = {}
    for name in ['identify_212727_507074', 'identify_212750_149747']:
        records = rows(current('logs/' + name + '.csv'))
        approved = [r for r in records if r['allowed'] == '1']
        check(not any(any(q in r['path'] for q in ('/private/', '/cases.csv', 'S_half', '/main_x.npz'))
                      for r in approved), 'unexpected scoring evidence path')
        logs[name] = dict(events=len(records), allowed=len(approved), scoring_paths=0)
    changed_rows = sorted(cases.values(), key=lambda r:(r['graph'], r['noise'], r['split'], r['row']))
    keys = [r['row'] for r in changed_rows if r['hit_v10'] != r['hit_v11']]
    check(len(cases) == 45 and sorted(keys) == [519, 2499], 'changed outcomes')
    files = {name: write(name, values) for name, values in [
        ('versions.csv', versions), ('changed_cases.csv', changed_rows), ('main_v1.0.csv', archive_table)]}
    evidence = dict(reconstructed=True, events=events, archive_time=receipt['time'],
        archive_sha256=receipt['zip_sha'], unchanged_npz=136-len(changed),
        rewritten_npz=changed, timing_only=clocks_only, unchanged_thresholds=56,
        action_changes=len(cases), changed_hit_rows=keys, repair_logs=logs, files=files,
        note='Retrospective reconstruction only. Verified_before_open precedes the logged input opens. '
             'The latter describe archive access, not the exact instant S_half was decoded. '
             'The first table was reconstructed from archived by_scope.csv and results.csv.')
    publish('events.json', (json.dumps(evidence, ensure_ascii=False, indent=2)+'\n').encode('utf8'))
    return dict(changed_hit_rows=keys, comparison_rows=len(versions), events=len(events),
                changed_cases=len(cases), table_rows=len(archive_table))
