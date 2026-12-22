"""Read-only evidence checks. 'index' additionally writes a new local inventory once."""
import csv, datetime, hashlib, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
if not __debug__ or len(sys.argv)!=2 or sys.argv[1] not in ('check','index','verify'):
    raise SystemExit('python -I -B handoff.py check|index|verify')
D=Path(__file__).resolve().parent
os.chdir(D)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def obj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def records(file):
    with open(file,encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def valid(p):
    path=(D/p).resolve()
    assert D in path.parents,p
    return path
def compare(paths):
    for p,v in paths.items():assert sha(valid(p))==v,p
def audit_cases(active=False):
    prefix='action/run01/' if active else ''
    k=lambda r:r['arm'] if active else (r['condition'],r['method'])
    folds={r['g']:int(r['fold']) for r in records('split.csv')}
    assert Counter(folds.values())=={0:10,1:10,2:10}
    cuts={(k(r),int(r['fold'])):r for r in records(prefix+'thresholds.csv')}
    assert len(cuts)==(30 if active else 279)
    keys=set()
    h=defaultdict(list)
    groups=defaultdict(Counter)
    counts=defaultdict(Counter)
    for r in records(prefix+'cases.csv'):
        a=k(r)
        g,row=r['g'],r['row']
        f=folds[g]
        assert f==int(r['fold']) and (a,g,row) not in keys
        keys.add((a,g,row))
        s=r['scope']
        groups[a,g][s]+=1
        cut=float(cuts[a,f]['cut'])
        above=float(r['score'])>cut
        alarm=above and r['tol_ok']=='1'
        assert r['failed']=='0' and float(r['cut'])==cut
        assert int(r['above'])==above and int(r['alarm'])==alarm
        if s=='healthy':
            h[a,(f+2)%3].append(float(r['score']))
            counts[a]['fp']+=alarm
        elif s=='primary':
            truth=set([r['member']])
            proposal=set(r['top'].split('|')) if r['top'] else set()
            raw=truth<=proposal and len(proposal)<=3
            success=raw and alarm and r['refusal']=='0'
            unique=success and r['first']==r['member'] and int(r['group_n'])==1
            assert (raw,success,unique)==tuple(int(r[j]) for j in ('raw_top','top_hit','hit'))
            counts[a].update(alarm=alarm,raw=raw,success=success,unique=unique)
        if active:
            assert r['read_add']==('0' if a=='base' else r['trigger'])
            counts[a]['triggered']+=int(r['trigger'])
            counts[a]['added']+=int(r['read_add'])
    assert len(keys)==(12000 if active else 111600)
    assert len(groups)==len(cuts)*10 and all(v==dict(healthy=12,primary=12,strong=12,pair=4) for v in groups.values())
    for key,r in cuts.items():
        assert int(r['cal_fold'])==(key[1]+1)%3 and int(r['unused'])==(key[1]+2)%3
        assert len(h[key])==int(r['n'])==120 and int(r['rank'])==115
        assert sorted(h[key])[114]==float(r['cut'])
    b=counts['base' if active else ('geo10','A0')]
    assert [b[i] for i in ('fp','alarm','raw','success','unique')]==[17,26,14,6,4]
    assert all(c['success']<288 or c['fp']>18 for c in counts.values())
    if active:
        assert all(c['triggered']==971 for c in counts.values())
        assert sum(c['added'] for c in counts.values())==8739
        assert all(c['added']==971 for k,c in counts.items() if k!='base')
    else:
        for name,want in [('geo',[0,4,6,11,22,40]),('rand',[1,1,7,13,19,40])]:
            assert [counts[name+v,'A0']['success'] for v in ('01','05','10','25','50','100')]==want
        for r in records('results.csv'):
            if r['scope']=='primary':
                c=counts[k(r)]
                assert [int(r[i]) for i in ('false_alarm','alarm','raw_top','top_hit','hit')]==[c[i] for i in ('fp','alarm','raw','success','unique')]
    assert not list(records(prefix+'failures.csv'))
    return dict(arms=len(counts),cases=len(keys),cuts=len(cuts),base=b)
def checks():
    assert sha('config.json')=='56ad5ac502b47c8d704b79fbb401857c1fa43724c9f60ea28306838a18b66158'
    cfg=obj('config.json')
    compare(cfg['local'])
    for p,v in cfg['inputs'].items():assert sha(D.parents[1]/p)==v,p
    modal=obj('modal/logs/20261222_193354_951974/receipt.json')
    for f in ('states.csv','modes.csv'):
        p='T02-A/modal/'+f
        assert sha(D.parent/p)==modal['inputs'][p]
    ref=obj('baseline.json')
    assert ref['passed'] and ref['scores']==7200 and not any(ref['maxdiff'].values())
    compare(ref['sha'])
    assert not list(records('replay_mismatch.csv'))
    score=obj('score.json')
    compare({'cases.csv':score['sha'],'freeze.json':score['submission']})
    compare(obj('freeze.json'))
    for p in ('results.csv','failures.csv'):assert sha(p)==sha('stat/'+p)
    assert sum(1 for _ in records('results.csv'))==651
    assert sum(1 for _ in records('stat/paired.csv'))==1575
    log=obj('logs/audit_20261222_194908_644128.json')
    assert log['ok'] and not log['blocked']
    for p in ['stat/check_20261222T194247_316794.json','action/run01/verify.json','action/audit01/receipt.json','modal/logs/qa_20261222_193622_166913/receipt.json']:
        assert obj(p)['ok'],p
    assert sum(int(r['valid']) for r in records('modal/audit/pairs.csv'))==5897
    assert sum(int(r['match']) for r in records('static_checks.csv'))==5580
    assert sum(int(r['changed']) for r in records('same_inputs.csv'))==25
    assert sum(int(r['changed_hit']) for r in records('same_inputs.csv'))==0
    return dict(inputs=len(cfg['inputs']),modal_references=2,main=audit_cases(),action=audit_cases(True))
mode=sys.argv[1]
if mode=='verify':
    receipt=obj('handoff.json')
    assert sha('manifest.csv')==receipt['manifest']
    frozen=list(records('manifest.csv'))
    assert len(frozen)==receipt['files']==len(set(r['file'] for r in frozen))
    compare({r['file']:r['sha256'] for r in frozen})
summary=checks()
if mode=='index':
    assert not Path('handoff.json').exists() and not Path('manifest.csv').exists()
    paths=sorted(p.as_posix() for p in Path('.').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    with open('manifest.csv','x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['file','bytes','sha256'])
        for p in paths:w.writerow([p,valid(p).stat().st_size,sha(p)])
    receipt=dict(time=datetime.datetime.now().astimezone().isoformat(),files=len(paths),manifest=sha('manifest.csv'),summary=summary)
    with open('handoff.json','x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
if mode!='check':
    assert receipt['summary']==summary
    print('files',receipt['files'],'manifest',receipt['manifest'])
print('PASS',summary)
