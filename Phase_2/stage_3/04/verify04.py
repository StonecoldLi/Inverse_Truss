"""Check the frozen 04 release. No training, model selection, new FE solves or test access."""
from base04 import *
import re
def check():
    assert js(R/'train_plan.json')['gate']==sha(R/'gate04.json')
    for p,h in js(R/'gate04.json')['files'].items():assert sha(R/p)==h,p
    for p,h in js(R/'order_pass.json')['sha'].items():assert sha(R/p)==h,p
    assert js(R/'s_replay.json')['manifest_03_sha256']==sha(S/'03/manifest.csv')
    assert js(R/'gate04.json')['steps_trained']==0 and js(R/'gate04.json')['passed']
    targets={'scale_split':130,'slot_checks':130,'m_slots':6500,'mapdl':12,'stability':52,'equilibrium':2600,
             'denials':72,'exposure':390,'exposure_slots':19500,'s_replay':4860,'runs':6,'learning':1200,
             'selection_replay':1200,'direct_heads':6,'same_key':9720,'scale_pairs':5712,'scale_parents':3780,
             'parent_audit':60,'D_by_seed':4,'aux_checks':1440}
    for name,n in targets.items():assert len(read(R/(name+'.csv')))==n,name
    for row in read(R/'direct_heads.csv'):
        assert row['weights_sha']==sha(R/row['weights']) and int(row['index0'])==199 and row['mode']=='fixed'
        assert row['preferred']==str(int(row['distribution']=='S'))
    for row in read(R/'runs.csv'):
        assert row['steps']==row['fixed']=='20000' and row['reused']==str(int(row['distribution']=='S'))
    assert not js(R/'score_coverage.json')['failures']
    d=js(R/'D.json')
    assert d['failed']==['ID_template_E'] and not d['D'] and d['preferred_06']=='S' and d['ci_low_pp']>0
    assert d['coverage']['large_inner']['common']==144 and d['coverage']['ID_template']['common']==1620
    assert js(R/'m_check.json')['common']==3060 and js(R/'m_check.json')['verified']
    assert len(list((R/'runs').glob('*.npz')))==3 and len(list((R/'work').glob('*/accepted.json')))==52
    for name in ('decision.md','RESULTS.md'):
        for link in re.findall(r'\]\(([^)]+)\)',(R/name).read_text(encoding='utf-8-sig')):
            assert (R/link).exists() or link=='manifest.csv',link
    # Manifest records the first release only. Later independent notes outside the list are ignored.
    manifest=R/'manifest.csv'
    if not manifest.exists():
        assert sys.argv[1:]==['record'],'record is required for an initial release'
        paths=sorted(p for p in R.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=manifest)
        assert not any(p.suffix in ('.tmp','.part') for p in paths)
        table('manifest.csv',[dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in paths])
    files=read(manifest)
    assert len(index(files,'path'))==len(files)
    for row in files:
        p=target(row['path'])
        assert p.stat().st_size==int(row['bytes']) and sha(p)==row['sha256'],p
    print('04 release verified',len(files),sum(int(row['bytes']) for row in files),'bytes',sha(manifest))
if __name__=='__main__':check()
