"""Read-only verification for A. 'record' creates the first A-only file inventory."""
from base06 import *
import re
from collections import Counter

def verify():
    p=js('plan.json')
    assert all(sha(ROOT/path)==h for path,h in p['input_sha'].items())
    for a in read('baseline.csv'):
        assert a['preferred']=='1' and a['distribution']=='S' and a['model']=='B11' and a['mode']=='fixed'
        assert sha(D/a['weights'])==a['weights_sha'] and sha(D/a['orders'])==a['order_sha']
    graph=keyed(read('roster.csv'),'group','tag')
    by_load=keyed(read('representation.csv'),'tag','key')
    check=keyed(read('recovery_checks.csv'),'tag','key','seed')
    indep=keyed(read('independent.csv'),'tag','key')
    expect={(t,k) for (g,t) in graph for k in (templates if g.endswith('template') else inner)}
    assert len(expect)==930 and set(by_load)==set(indep)==expect
    assert {(*k,str(s)) for k in expect for s in seeds}==set(check) and len(check)==2790
    assert all(a['common']=='1' and a['new_fail']=='0' for a in check.values())
    # Recompute each comparison and the exclusions without reading the recorded decision flags.
    summary=keyed(read('bound_summary.csv'),'group','channel')
    means=keyed((a for a in read('compare_summary.csv') if a['subset']=='all' and a['seed']=='mean'),'group','method')
    for g,n in groups.items():
        sub=[a for a in by_load.values() if a['group']==g]
        raw=[r for r in check.values() if r['group']==g]
        assert len(sub)==n and len(raw)==3*n
        for q in 'uNRJ':
            votes=0
            for a in sub:
                ref=indep[a['tag'],a['key']]
                k=q+'_'
                ranks=[int(a[k+v]) for v in ('rank10','rank12','rank14','alt_rank10','alt_rank12','alt_rank14','bal_rank12')]
                ranks.append(int(ref[k+'gelsy_rank']))
                losses=[float(a[k+v]) for v in ('sq10','sq12','sq14','alt_sq10','alt_sq12','alt_sq14','bal_sq12')]
                losses.append(float(ref[k+'gelsy_sq']))
                stable=(len(set(ranks))==1 and np.ptp(losses)<=1.e-9)
                assert stable==bool(int(a[k+'reliable']))
                hit=stable and not int(a[k+'near']) and min(losses)>.000400001
                assert hit==bool(int(a[k+'over2']))
                votes+=int(hit)
                for s in seeds:
                    r=check[a['tag'],a['key'],str(s)]
                    value=float(r['direct_'+q])**2 if q in Q else sum(float(r['recovered_'+j])**2 for j in Q)/3
                    assert value+1e-9>=max(losses) and abs(value-float(a[k+f'actual_sq_{s}']))<1e-12
            assert votes==int(summary[g,q]['reliable_over'])
        for arm in ('direct','recovered'):
            for q in ('E','MS','u','N','R','equil','critical_MAE'):
                assert np.isclose(np.mean([float(r[arm+'_'+q]) for r in raw]),float(means[g,arm][q]),rtol=1.e-12,atol=1.e-15)
    old=keyed((a for a in read(A/'envelopes.csv') if a['arm']=='B11' and a['mode']=='fixed' and a['cohort']=='ID'),'tag','seed','sign')
    assert len(old)==108
    for a in read('envelopes.csv'):
        if a['method']=='direct' and a['group']=='dev_template':
            y=old.pop((a['tag'],a['seed'],a['sign']))
            assert all(a[k]==y[k] for k in ('bars','eligible','control_hits'))
            assert a['tied']==y['ties'] and abs(float(a['MAE_N'])-float(y['MAE']))<1e-7
    assert not old
    expected={f'fields/{g}/{t}/{s}_{arm}_{typ}.csv.gz' for g,t in graph for s in seeds
              for arm in ('direct','recovered') for typ in (['critical','env'] if g.endswith('template') else ['critical'])}
    assert len(expected)==504 and expected=={p.relative_to(ROOT).as_posix() for p in (ROOT/'fields').rglob('*.gz')}
    assert js('audit_A.json')['implementation_verified'] and not js('audit_A.json')['started_B']
    print('A-only coverage verified',len(expect),len(check),len(expected),'files of member details, 108 old envelope rows')
    if sys.argv[1:]==['check']:return
    for p in ('RESULTS.md','method_A.md'):
        for ref in re.findall(r'\]\(([^)]+)\)',(ROOT/p).read_text(encoding='utf-8-sig')):
            assert (ROOT/ref.split('#')[0]).exists(),ref
    manifest=ROOT/'manifest_A.csv'
    if sys.argv[1:]==['record'] and not manifest.exists():
        files=sorted(f for f in ROOT.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f!=manifest)
        assert not any(f.suffix in ('.part','.tmp') for f in files)
        table('manifest_A.csv',[dict(path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in files])
    items=read('manifest_A.csv')
    assert len(keyed(items,'path'))==len(items)
    for a in items:
        f=dest(a['path'])
        if a['path']=='RESULTS.md':
            old=f.read_bytes()[:int(a['bytes'])]
            assert hashlib.sha256(old).hexdigest()==a['sha256']
        else:assert f.stat().st_size==int(a['bytes']) and sha(f)==a['sha256'],f
    print('A manifest verified',len(items),sha(manifest))
if __name__=='__main__':verify()
