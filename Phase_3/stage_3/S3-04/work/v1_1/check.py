"""Check frozen files, and derive overlaps from one-based member keys only. Read-only by default."""
import json,csv,hashlib,sys,re,collections
from pathlib import Path
A=Path(__file__).resolve().parent
D=A.parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def get(p):return json.loads(p.read_text('utf8'))
def rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(base,files):
    for rel,v in files.items():
        p=(base/rel).resolve()
        assert p.is_relative_to(base) and sha(p)==v,rel
def make(b):
    a=rows(b/'mid_hits.csv')
    assert len({(r['mode'],r['score'],r['g'],r['member1']) for r in a})==len(a)
    d=collections.defaultdict(set)
    for r in a:
        assert float(r['response_um'])>=float(r['cut_um'])
        d[(r['score'],int(r['g']),int(r['member1']))].add(r['mode'])
    for r in rows(b/'mid_by_graph.csv'):
        assert sum(r['mode'] in v for (s,g,i),v in d.items() if (s,g)==(r['score'],int(r['g'])))==int(r['new'])
        assert int(r['low'])==sum(int(r[k]) for k in ('enter','leave','stay','neither'))
    groups={(int(r['g']),int(r['member1'])):int(r['group1']) for r in rows(b/'mirror_groups.csv')}
    result=[]
    for (key,g,i),values in sorted(d.items()):
        assert ('strict' in values)==('gt' in values)
        modes=[int(x in values) for x in ['ge','half_mid','gt']]
        result.append([key,g,i,groups.get((g,i),''),*modes,sum(modes)])
    return [['score','g','member1','end_web_group1','ge','half_mid','gt','n_rules']]+result
def audit(b):
    pre=get(b/'preregister.json')
    check(A,pre['code'])
    sub=get(b/'submission.json')
    check(b,sub['files'])
    assert get(b/'summary.json')['submission']==sha(b/'submission.json')
    assert not rows(b/'failures.csv')
    assert all(r['ok']=='True' for r in rows(b/'comparison.csv'))
    assert len(rows(b/'comparison.csv'))==236
    assert all(r['time']>=sub['time'] for r in rows(b/'access.csv') if r['phase']=='evaluation')
    x=get(b/'library.json')
    old=get(D/'library.json')
    assert x['source_library_sha256']==sha(D/'library.json')
    assert x['design_load_ids']==old['design_load_ids'] and 'AX' not in x['design_load_ids']
    assert len(x['graphs'])==len(old['graphs'])==10 and x['budget']==old['budget']
    for oldrow,item in zip(old['graphs'],x['graphs']):
        assert item.keys()-oldrow.keys()=={'nominal_scale'}
        assert (b/item['file']).resolve()==(D/oldrow['file']).resolve()
        assert all(item[k]==v for k,v in oldrow.items() if k!='file')
    return make(b)
if __name__=='__main__':
    assert __debug__
    old=get(D/'delivery.json')
    assert len(old['files'])==95 and sha(D/'delivery.json')==get(A/'preregister.json')['baseline']
    check(D,old['files'])
    data=audit(A)
    if sys.argv[1:]==['--derive']:
        with (A/'stability.csv').open('x',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(data)
    with (A/'stability.csv').open(encoding='utf-8-sig',newline='') as f:
        assert list(csv.reader(f))==[list(map(str,r)) for r in data]
    if len(sys.argv)==2 and sys.argv[1].isidentifier():
        b=A/sys.argv[1]
        assert audit(b)==data
        assert get(b/'submission.json')['nominal_arrays']==get(A/'submission.json')['nominal_arrays']
        for f in ('mid_hits','mid_summary','mid_by_graph','mid_nodes','mirror_groups','mirror_field',
                  'matching','comparison','load_scale','quantiles','icc','twins','wx_components'):
            assert sha(A/(f+'.csv'))==sha(b/(f+'.csv')),f
        print('Replay matched the nominal array digest, 13 tables and keyed intersections.')
    if (A/'delivery.json').exists():
        check(A,get(A/'delivery.json')['files'])
        for path in (A/'README.md',A/'mechanism.md'):
            for u in re.findall(r'\]\(([^)]+)\)',path.read_text('utf8')):
                tgt=(A/u.split('#')[0]).resolve()
                assert tgt.is_relative_to(D.parent) and tgt.is_file(),u
    for s in ['S5','drop2','WY','AY','AX']:
        t=[r for r in data if r[0]==s]
        stable=[r for r in t if r[-1]==3]
        print(s,len(t),len(stable),'end web',sum(r[3]!='' for r in stable),'groups',len(set((r[1],r[3]) for r in stable if r[3]!='')))
    print('OK. Original 95 hashes, 10 design packages, 236 comparisons and member-level stability.')
