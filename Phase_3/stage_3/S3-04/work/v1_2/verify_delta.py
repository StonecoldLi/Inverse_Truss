"""Read-only integrity and coverage check for the K3-04 execution supplement."""
import csv,hashlib,json,re,sys
from pathlib import Path
A=Path(__file__).resolve().parent
D=A.parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def obj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify(root,files):
    for k,h in files.items():
        p=(root/k).resolve()
        assert p.is_relative_to(root) and sha(p)==h,k
def validate(out):
    pre=obj(out/'preregister.json')
    sub=obj(out/'submission.json')
    verify(A,pre['code'])
    assert sub['plan_sha256']==sha(out/'preregister.json')
    log=rows(out/'access.csv')
    assert all(a['status']!='failed' for a in log)
    assert all(a['time']>=sub['time'] for a in log if a['phase']=='evaluation')
    assert {a['path']:a['sha256'] for a in log if a['phase']=='nominal'}==sub['source_hashes']
    assert len(sub['source_hashes'])==32
    assert [r['g'] for r in sub['timing']]==[25,32,33,26,27,28,29,30,31,34]
    assert not rows(out/'exceptions.csv')
    r=obj(out/'resource.json')
    assert r['before']==r['after'] and all(x['num_threads']==1 for x in r['after'])
    q=obj(out/'checks.json')
    assert set(q)=={'A','B','CD','G33','denominators','coverage'}
    ranks=rows(out/'g33_rank.csv')
    assert len(ranks)==9 and ranks[4]['member1']=='1576' and float(ranks[4]['rank_1based'])==1279
    assert all(r['high_S5']=='False' and r['high_WY']=='True' for r in ranks)
    assert [r['member1'] for r in ranks]==['3119','1589','3104','3117','1576','3106','3115','3108','1578']
    assert all(abs(float(r['percentile_pct'])-100*float(r['rank_1based'])/3128)<1.e-12 for r in ranks)
    assert q['B']['stability']['drop2']['original_U']==33 and q['B']['stability']['drop2']['outside_U']==10
    assert q['A']['controls']['lower_chord']['no_supported_candidate']==500
    assert q['CD']['D']['scalars']==18900
    counts=rows(out/'coverage.csv')
    assert len(counts)==55 and all(int(r['graphs'])==10 and int(r['graph_mismatches'])==int(r['total_mismatches'])==0 for r in counts)
    delta=rows(out/'high_response_max3.csv')
    assert len(set((r['g'],r['member1']) for r in delta))==len(delta)==44
    assert sum(r['old']=='True' for r in delta)==36
    assert sum(int(r['full_key_count']) for r in rows(out/'export_index.csv'))==692
    return sub['nominal']
if __name__=='__main__':
    assert __debug__
    pre=obj(A/'preregister.json')
    pinned={x['path']:x['sha256'] for x in pre['sources']}
    for base,n in [(D,95),(D/'v1_1',54)]:
        key=(base/'delivery.json').relative_to(D.parents[2]).as_posix()
        assert sha(base/'delivery.json')==pinned[key]
        items=obj(base/'delivery.json')['files']
        assert len(items)==n
        verify(base,items)
    if (A/'delivery.json').exists():
        verify(A,obj(A/'delivery.json')['files'])
        for doc in ['README.md','mechanism.md']:
            for k in re.findall(r'\]\(([^)]+)\)',(A/doc).read_text('utf8')):
                p=(A/k.split('#')[0]).resolve()
                assert p.is_relative_to(D.parent) and p.is_file(),k
    replay='replay' if len(sys.argv)==1 else sys.argv[1]
    assert replay.isidentifier()
    assert validate(A)==validate(A/replay)
    for name in ['checks.json','coverage.csv','export_index.csv','g33_rank.csv','stable_origins.csv','high_response_max3.csv','exceptions.csv']:
        assert sha(A/name)==sha(A/replay/name),name
    print('Passed: source packages 95+54, A-D, G33, 550 x 13, 55 x 13, supplementary 44 keys, replay.')
