from base06 import *
from run06 import stages

def merge():
    files={'representation.csv':[],'recovery_checks.csv':[],'envelopes.csv':[]}
    for stage in stages:
        path=Path('batches')/stage
        gate=js(path/'checked.json')
        assert gate['passed']
        for name,h in gate['files'].items():
            assert sha(ROOT/path/name)==h
            files[name].extend(read(path/name))
    a=files['representation.csv'];v=files['recovery_checks.csv']
    assert len(files['envelopes.csv'])==27*3*2*2
    ids=keyed(a,'tag','key');pairs=keyed(v,'tag','key','seed')
    assert len(ids)==930 and len(pairs)==2790 and all(r['common']=='1' for r in v)
    assert {(*p,str(s)) for p in ids for s in seeds}==set(pairs)
    assert all(sum(r['group']==g for r in a)==n for g,n in groups.items())
    assert all(sum(r['group']==g for r in v)==3*n for g,n in groups.items())
    for k,count in [('dev_score_diff',1980),('growth_parent_diff',2430),('physics_diff',24)]:
        values=[float(r[k]) for r in v if r[k]!='']
        assert len(values)==count and max(values)<=1.e-10,(k,len(values))
    for name,records in files.items():table(name,records)
    print('Merged',len(ids),len(pairs))
if __name__=='__main__':merge()
