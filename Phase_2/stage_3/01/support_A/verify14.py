"""Read-only 01.4A verification. 'record' writes the initial A-only manifest."""
from cross14 import *
from collections import Counter
import re

def verify():
    history()
    old=read(HERE/'prior_manifest.csv')
    now=read(R/'manifest.csv')
    assert len(now)==len(old)==73
    for a,c in zip(old,now):
        assert a['path']==c['path']
        if a['path']!='RESULTS.md':assert a==c
        p=R/c['path']
        assert sha(p)==c['sha256'] and p.stat().st_size==int(c['bytes'])
    src=js(HERE/'inputs.json')
    for path,h in src['hashes'].items():
        assert sha(R/path)==h,path
    m=js(HERE/'audit.json')
    assert m['completed_A'] and not m['completed_B'] and not m['training_steps'] and not m['FE_solves']
    reg=read(C/'roster.csv')
    cells=index(read(R/'support_cross.csv'),'tag','seed','cell')
    ref=index((x for x in read(D/'condition_pairs.csv') if x['condition']=='support' and x['phase']=='fixed' and x['key']=='C06'),'tag','seed')
    prior=index(read(HERE/'original.csv'),'tag','seed')
    pairs=index(read(HERE/'effects.csv'),'tag','seed','contrast')
    inter=index(read(HERE/'interactions.csv'),'tag','seed')
    tests=index(read(HERE/'checks.csv'),'tag','seed')
    assert len(cells)==len(pairs)==108 and len(prior)==len(inter)==len(ref)==len(tests)==27
    unique=set();duplicates=0
    for item in reg:
        t=item['tag']
        for s in map(str,SEEDS):
            block={k:cells.pop((t,s,k)) for k in CELLS}
            n=block['NN']; a=ref[t,s]
            assert a['support_node']==item['node_id']==n['node_id']
            assert abs(float(prior[t,s]['E'])-float(a['original_E']))<1e-10
            assert compare_ref({k:float(n[k]) for k in ('E','u','N','R','equil','reaction','constitutive')},a)<1e-10
            assert abs(float(n['support_pred_Rz_N'])-float(a['support_pred_Rz']))<1e-6
            assert float(n['support_FE_Rz_N'])==float(a['support_FE_Rz'])
            assert all(float(tests[t,s][h])<1e-10 for h in ('replay_relative','score_max_abs'))
            for k,r in block.items():
                assert r['valid']==r['common']=='1' and r['new_fail']=='0' and r['key']=='C06'
                assert r['type_code']==item['kind' if k[0]=='O' else 'plus_kind']
                assert r['U_factor']==item['prefactor' if k[1]=='O' else 'plus_prefactor']
                assert r['duplicate_of']==('NN' if item['family']!='F1' and k!='NN' else '')
                unique.add((t,s,r['type_code'],r['U_factor']))
                duplicates+=bool(r['duplicate_of'])
                for q,f in zip(Q,FLOORS):
                    assert np.isclose(float(r[q+'_abs'])/max(float(r[q+'_norm']),f),float(r[q]),rtol=1e-13,atol=1e-15)
                assert abs(sum(float(r[q]) for q in Q)/3-float(r['E']))<1e-12
                if item['family']!='F1':
                    assert all(r[h]==n[h] for h in ('u','N','R','E','equil','support_pred_Rz_N','global_gate_sha','local_gate_sha'))
            for factor in 'NO':
                assert all(block[factor+'O'][h]==block[factor+'N'][h] for h in ('N','R','support_pred_Rz_N','global_gate_sha','local_gate_sha'))
                for gate in ('global_gate_sha','local_gate_sha'):
                    assert (block['O'+factor][gate]!=block['N'+factor][gate])==(item['family']=='F1')
            for name,i,j in [('type_at_new_factor','NN','ON'),('type_at_old_factor','NO','OO'),
                             ('factor_at_new_type','NN','NO'),('factor_at_old_type','ON','OO')]:
                e=pairs.pop((t,s,name))
                assert (e['reference'],e['candidate'])==(i,j)
                for k in ('E','u','N','R','equil','support_abs_error_N'):
                    assert float(block[i][k])-float(block[j][k])==float(e['delta_'+k])
            assert abs(float(inter[t,s]['E'])-sum(sign*float(block[k]['E']) for k,sign in zip(CELLS,[1,-1,-1,1])))<1e-12
    assert not cells and not pairs and duplicates==54 and len(unique)==54
    for p in (HERE/'diagnosis.md',R/'RESULTS.md'):
        content=p.read_text(encoding='utf-8-sig')
        if p.parent==R:content=content.split('## 01.4A',1)[1]
        for k in re.findall(r'\]\(([^)]+)\)',content):assert (p.parent/k.split('#')[0]).exists(),k
    mf=R/'manifest_A.csv'
    if sys.argv[1:]==['record'] and not mf.exists():
        names=[R/'RESULTS.md',R/'support_cross.csv']+sorted(f for f in HERE.iterdir() if f.is_file())
        assert not any(f.suffix in ('.part','.tmp') for f in names)
        table(HERE/'manifest_A.csv',[dict(path=f.relative_to(R).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in names])
        (HERE/'manifest_A.csv').rename(mf)
    archive=read(mf)
    assert len(index(archive,'path'))==len(archive)
    for a in archive:
        f=(R/a['path']).resolve();assert f.is_relative_to(R)
        data=f.read_bytes()
        if f.name=='RESULTS.md':data=data[:int(a['bytes'])]
        assert len(data)==int(a['bytes']) and hashlib.sha256(data).hexdigest()==a['sha256'],f
    print('01.4A verified: 108 logical cells, 54 distinct, 27 original references, 73 historical entries,',len(archive),'A files')
if __name__=='__main__':verify()
