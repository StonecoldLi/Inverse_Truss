"""Read-only cross-version checks against native ZIP/NPZ, CSVs and process receipts.
No solver, submission, feedback implementation or holdout source is imported or run.
"""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_stream(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def csv_rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def export(out, name, rows):
    with (out / ('version_' + name + '.csv')).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def first_open(log, name, write):
    return min(r['time'] for r in log if r['event'] == 'open' and r['allowed'] == '1'
               and r['write'] == str(write) and r['path'].endswith('/' + name))


def audit_events(base, archive, receipt):
    registry = json.loads((base / 'validation/holdout_open.json').read_bytes())
    history = json.loads((base / 'feedback/verification.json').read_bytes())
    require(registry['events'] == history['events'] and
            len(registry['events']) == len(registry['receipts']) == 3, 'receipt count')
    entries = [('1.0', 'logs', 'identify_211831_516434', 'score_212142_857763'),
               ('1.1', 'logs', 'identify_212750_149747', 'score_212849_001869'),
               ('supplement', 'feedback/logs', 'fit_225854_182547', 'grade_230148_589183')]
    timeline, indices = [], []
    chain = None
    bound = ''
    for i, (ver, logs, fit, score) in enumerate(entries):
        ev = registry['events'][i]
        written = registry['receipts'][i]
        event_raw = (base / written).read_bytes()
        event = json.loads(event_raw)
        require(ev['version'] == ver and ev['score_log'] == score and
                event['previous_sha'] == chain, (ver, 'history'))
        chain = digest(event_raw)
        if i < 2:
            require(event['reconstructed'] and event['event'] == ev and ev['identify_log'] == fit, ver)
            written = 'validation/holdout_open.json'
            orig = archive.read(written) if not i else (base / 'feedback/original' / written).read_bytes()
            require(digest(orig) == ev['receipt_sha256'] and
                    json.loads(orig) == {k: ev[k] for k in ('submitted', 'verified_before_open', 'index_sha', 'files')}, ver)
        else:
            require(all(ev[k] == v for k, v in event.items()), 'supplement event')
        def raw(name):
            require('..' not in Path(name).parts and not Path(name).is_absolute(), name)
            if i == 0 and name in receipt['files']:
                return archive.read(name)
            if name == 'score.py':
                return (base / 'feedback/original/score.py').read_bytes()
            if name == 'feedback/assess.py':
                return (base / 'feedback/original/assess_first.py').read_bytes()
            return (base / name).read_bytes()
        idx = ('submitted' if i < 2 else 'feedback/predictions') + '/index.json'
        index = json.loads(raw(idx))
        indices.append(index)
        batches = [k for k in index['files'] if k.endswith('.npz')]
        require(len(batches) == ev['files'] == (136 if i < 2 else 72), (ver, 'batches'))
        for hashes in (index['files'], index['source' if i < 2 else 'code']):
            for file, expected in hashes.items():
                require(digest(raw(file)) == expected, (ver, file))
        if i:
            require(index['previous' if i == 1 else 'original'] == timeline[-1]['index_sha'], (ver, 'parent'))
        if i == 2:
            require(index['observations'] == digest(raw('feedback/observed/index.json')), 'observations digest')
        fit_log, score_log = [json.loads((base / logs / (p + '.json')).read_bytes()) for p in (fit, score)]
        before, after = [csv_rows(base / logs / (p + '.csv')) for p in (fit, score)]
        for job in (fit_log, score_log):
            for file, h in job['code'].items():
                require(digest(raw(file)) == h, (ver, 'executed file', file))
        require(fit_log['ok'] and ev['submitted'] == index['submitted'] and
                digest(raw(idx)) == ev['index_sha'] == fit_log['result']['submitted' if i < 2 else 'index'], ver)
        forbidden = ('/private/', '/analysis/', '/cases.csv', '/main_x.npz', '/holdout/', 'S_half')
        require(not any(r['allowed'] == '1' and any(k in r['path'] for k in forbidden)
                        for r in before), (ver, 'fitting event'))
        identified = first_open(before, idx, 1)
        authorised = first_open(after, written, 1)
        seen = {g: first_open(after, 'dev_' + g + '_S1_01/main_x.npz', 0) for g in ('C2', 'F1')}
        require(seen == ev['first_logged_input_open'] and
                bound < fit_log['started'] <= ev['submitted'] <= identified <= fit_log['finished']
                <= score_log['started'] <= ev['verified_before_open'] <= authorised
                < seen['C2'] < seen['F1'] < score_log['finished'], (ver, 'chronology'))
        # Verify every declared submission was read before the first logged archive access.
        found = {r['path'].split('/T02-B/')[-1] for r in after if r['event'] == 'open'
                 and r['allowed'] == '1' and r['write'] == '0' and r['time'] < authorised}
        require(set(batches) <= found, (ver, set(batches) - found))
        if i < 2:
            require(ev['receipt_written'] == authorised and score_log['ok'] and
                    ev['score_end'] == score_log['finished'] and
                    score_log['result']['submission'] == ev['index_sha'], ver)
            case_sha = receipt['files']['cases.csv'] if i == 0 else digest(raw('cases.csv'))
            require(case_sha == ev['cases_sha256'] == score_log['result']['cases'] and
                    ev['case_count'] == score_log['result']['rows'] == 409636, (ver, 'score digest'))
        else:
            denied = [r for r in after if r['allowed'] == '0']
            require(not score_log['ok'] and 'after' not in score_log and
                    len(denied) == score_log['blocked'] == 1 and denied[0]['write'] == '1' and
                    denied[0]['path'].endswith('/feedback/holdout/checks.csv') and
                    first_open(after, 'feedback/cases.csv.gz', 1) < denied[0]['time'] and
                    'PermissionError' in score_log['error'], 'supplement failure')
            case_sha = digest(raw('feedback/cases.csv.gz'))
            require(case_sha == history['cases'], 'later ledger digest')
        bound = score_log['finished']
        timeline.append(dict(version=ver, submitted=ev['submitted'], index_write=identified,
                             index_sha=ev['index_sha'], batches_read_before_receipt=len(batches),
                             approved=ev['verified_before_open'], receipt_write=authorised,
                             C2_logged_open=seen['C2'], F1_logged_open=seen['F1'], ended=bound,
                             score_success=int(score_log['ok']), end_threads_recorded=int('after' in score_log),
                             receipt_chain_sha=chain, cases_sha=case_sha,
                             digest_source='score' if i < 2 else 'later verification',
                             fit_log=logs+'/'+fit, score_log=logs+'/'+score))
    require(chain == registry['last_sha'] == history['last_sha'] and
            timeline[0]['ended'] < receipt['time'] < timeline[1]['submitted'], 'final chain')
    return indices, timeline


def unpack(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as b:
        return dict(b)


def check_thresholds(base, archive):
    f = 'submitted/calibration.json'
    cals = json.loads(archive.read(f))
    require(archive.read(f) == (base / f).read_bytes() and len(cals) == 56, 'calibration')
    results = []
    for key, target in sorted(cals.items()):
        graph, noise, method = key.split('_', 2)
        file = 'submitted/' + graph + '_' + noise + '_cal_' + method + '.npz'
        checks = []
        for contents in (archive.read(file), (base / file).read_bytes()):
            with np.load(io.BytesIO(contents), allow_pickle=False) as b:
                values = np.sort(b['score'])
            require(values.shape == (512,) and values[487] == target, (file, target))
            checks.append(float(values[487]))
        results.append(dict(key=key, n=512, rank=488, v10=checks[0], v11=checks[1], cut=target))
    return results

def compare_batches(base, archive, indices):
    early, late = [i['files'] for i in indices[:2]]
    require(early.keys() == late.keys(), 'file set')
    records, fields, changes = [], [], {}
    for file in sorted(early):
        if not file.endswith('.npz'):
            continue
        item = dict(batch=file, v10=early[file], v11=late[file], status='identical', changed_actions=0)
        records.append(item)
        if early[file] == late[file]:
            continue
        require(file.endswith('_pick.npz'), file)
        label = Path(file).stem.rsplit('_', 1)[0]
        graph, noise, split = label.split('_')
        both = [archive.read, lambda p: (base / p).read_bytes()]
        data = [unpack(f(file)) for f in both]
        ids = np.load(base / ('registry/' + graph + '.npz'), allow_pickle=False)
        with ids:
            members = ids['member_ids']
        count = len(data[0]['action'])
        changed = data[0]['action'] != data[1]['action']
        item['changed_actions'] = int(changed.sum())
        item['status'] = 'actions' if changed.any() else 'timing'
        require(data[0].keys() == data[1].keys(), file)
        masks = {}
        for key in sorted(data[0]):
            a, b = [d[key] for d in data]
            require(a.dtype == b.dtype and a.shape == b.shape and len(a) == count, (label, key))
            diff = (a != b).reshape(count, -1)
            masks[key] = diff.any(axis=1)
            outside = int((masks[key] & ~changed).sum())
            require(key == 'ms' or outside == 0, (file, key, 'unexplained'))
            fields.append(dict(batch=label, field=key, n=count, n_values=a.size,
                               changed_values=int(diff.sum()), changed_rows=int(masks[key].sum()),
                               changed_outside_actions=outside))
        reqs, replies = [], []
        for get, sub in zip(both, data):
            req = unpack(get('requests/' + label + '.npz'))['action']
            reqs.append(req)
            require(np.array_equal(req[:, 0], sub['action']), (label, 'request'))
            for n, method in enumerate(('pick','random','repeat')):
                obs = unpack(get('visible/' + label + '_' + method + '.npz'))
                require(np.array_equal(obs['ix'], np.flatnonzero(sub['action'] >= 0)) and
                        np.array_equal(req[obs['ix'], n], obs['action']), (label, method))
                if n == 0:
                    replies.append(obs)
        require(np.array_equal(reqs[0][:, 1:], reqs[1][:, 1:]), (label, 'changed control'))
        require(np.array_equal(replies[0]['ix'], replies[1]['ix']), (label, 'trigger'))
        same = ~changed[replies[0]['ix']]
        for key in replies[0]:
            require(np.array_equal(replies[0][key][same], replies[1][key][same]), (label, key))
        for met in ('random', 'repeat'):
            p = 'visible/' + label + '_' + met + '.npz'
            x, y = [unpack(f(p)) for f in both]
            require(x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x), (p, 'control'))
        actions = []
        for j in np.flatnonzero(changed):
            a, b = [int(d['action'][j]) for d in data]
            actions.append(dict(index0=int(j), old=a, new=b))
            record = dict(graph=graph, noise=noise, split=split, row=int(j)+1,
                          index0=int(j), changed_proposal_set=int(set(data[0]['top'][j]) != set(data[1]['top'][j])),
                          npz_differences='|'.join(k for k in masks if k != 'ms' and masks[k][j]),
                          scope='calibration', member='', role='', d='', rep='', ledger_differences='')
            for ver, d in zip(('v10','v11'), data):
                for k in ('action','alarm','score'):
                    record[k+'_'+ver] = d[k][j].item()
                for k in ('best','top','estimate','hit','top_hit','err05','err1e6','wrong','l1','improved',
                          'predicted_total_error_mm','predicted_delta_error_mm'):
                    record[k+'_'+ver] = ''
                if split == 'eval' and d['alarm'][j] and not d['refuse'][j]:
                    valid = d['top'][j] >= 0
                    record['top_'+ver] = '|'.join(members[d['top'][j][valid]])
                    if d['group'][j] == 1:
                        record['best_'+ver] = members[d['top'][j,0]]
                        record['estimate_'+ver] = str(float(d['d'][j,0]))
            changes[label, int(j)+1] = record
        require(actions == indices[1]['action_changes'][label], label)
    counts = Counter(r['status'] for r in records)
    require(counts == {'identical':128, 'actions':4, 'timing':4} and len(changes)==45, counts)
    return records, fields, changes


def check_ledgers(base, archive, changes):
    seen = set()
    time_only, rows, equal = 0, 0, 0
    differences = Counter()
    with archive.open('cases.csv') as first, (base / 'cases.csv').open('rb') as second:
        header = first.readline()
        require(header == second.readline(), 'schema')
        keys = next(csv.reader([header.decode('utf-8-sig')]))
        for raw1, raw2 in zip_longest(first, second):
            rows += 1
            require(raw1 and raw2, 'unpaired row')
            if raw1 == raw2:
                equal += 1
                continue
            a,b = [dict(zip(keys, next(csv.reader([line.decode('utf-8')])))) for line in (raw1,raw2)]
            diff = [k for k in keys if k != 'ms' and a[k] != b[k]]
            require(a['method'] == b['method'] == 'pick', rows)
            if not diff:
                time_only += 1
                continue
            differences.update(diff)
            idx = (a['graph']+'_'+a['noise']+'_eval', int(a['row']))
            require(idx not in seen and idx in changes and 'action' in diff, idx)
            seen.add(idx)
            rec = changes[idx]
            rec['ledger_differences'] = '|'.join(diff)
            for k in ('graph','points','noise','method','row','member','role','d','rep','scope','trigger'):
                require(a[k] == b[k], (idx, k))
                if k in ('member','role','d','rep','scope'):
                    rec[k] = a[k]
            for row, tag in ((a,'_v10'),(b,'_v11')):
                for k in ('action','alarm','score','best','top','estimate'):
                    require(str(rec[k+tag]) == row[k], (idx, tag, k))
                h = float(row['estimate'] or 0)
                d = float(row['d'])
                hit = int(bool(row['member']) and row['best'] == row['member'])
                top = int(bool(row['member']) and row['member'] in row['top'].split('|'))
                loss = abs(h-d) if hit else d+h
                require(int(row['hit']) == hit and int(row['top_hit']) == top and
                        int(row['wrong']) == int(bool(row['best']))-hit and float(row['l1']) == loss and
                        int(row['err05']) == int(hit and abs(h-d) <= .05) and
                        int(row['err1e6']) == int(hit and abs(h-d) <= 1e-6), (idx,tag,'metrics'))
                for k in ('hit','top_hit','err05','err1e6','wrong','l1','improved',
                          'predicted_total_error_mm','predicted_delta_error_mm'):
                    rec[k+tag] = row[k]
    require(rows == 409636 and len(seen) == 43 and
            seen == {key for key in changes if key[0].endswith('_eval')}, 'all changed rows')
    prior = csv_rows(base / 'feedback/changed_cases.csv')
    expected = {(r['graph']+'_'+r['noise']+'_'+r['split'],int(r['row'])):r for r in prior}
    require(len(expected) == len(prior) == len(changes) and changes.keys() == expected.keys(), 'keys')
    for key, row in expected.items():
        for k,v in row.items():
            require(str(changes[key][k]) == v, (key, k, 'record mismatch'))
    hits = sorted((k, r['member'], r['best_v10'], r['best_v11']) for k,r in changes.items()
                  if r['hit_v10'] != r['hit_v11'])
    require(hits == [(('F1_main_eval',519),'203','203','205'),(('F1_main_eval',2499),'207','207','205')],
            'changed first choices')
    require(not any(differences[k] for k in ('alarm','improved','top_hit','refusal','failed')), 'unexpected outcome')
    return dict(ledger_rows=rows, rows_identical=equal, rows_only_time=time_only,
                eval_action_changes=len(seen), cal_action_changes=len(changes)-len(seen),
                changed_hit_rows=[key[1] for key, *_ in hits],
                changed_proposal_sets=sum(r['changed_proposal_set'] for r in changes.values()),
                ledger_changes=dict(differences))


def main(base, out):
    base, out = Path(base), Path(out)
    receipt = json.loads((base / 'history/receipt.json').read_bytes())
    path = base / 'history/first.zip'
    with path.open('rb') as f:
        require(hash_stream(f) == receipt['zip_sha'], 'archive hash')
    with zipfile.ZipFile(path) as archive:
        require(len(archive.namelist()) == len(receipt['files']) == receipt['count'] == 219 and
                set(archive.namelist()) == set(receipt['files']), 'archive contents')
        for name, expected in receipt['files'].items():
            with archive.open(name) as f:
                require(hash_stream(f) == expected, name)
        indices, timeline = audit_events(base, archive, receipt)
        thresholds = check_thresholds(base, archive)
        batches, fields, changes = compare_batches(base, archive, indices)
        metrics = check_ledgers(base, archive, changes)
    for name, rows in [('events',timeline), ('thresholds',thresholds), ('batches',batches),
                       ('fields',fields), ('changes',[changes[k] for k in sorted(changes)])]:
        export(out, name, rows)
    return dict(archive_files=receipt['count'], events=len(timeline), thresholds=len(thresholds),
                batches=dict(Counter(r['status'] for r in batches)), rewritten_batch_field_checks=len(fields),
                historical_grade_exit='error_after_ledger', **metrics)
