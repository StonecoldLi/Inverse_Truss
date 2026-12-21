"""01.4B. Lock two ID-ordered bars from unaltered development inputs before solving."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT, ST = HERE.parent, HERE.parents[1]
D = ST/'04'
C = D/'condition'
sys.path.insert(0, str(ST/'03'))
import model03 as b
import numpy as np
from numpy.linalg import norm

SEEDS = (11, 29, 47)
FAC = dict(LH=[.85, 1.15], HL=[1.15, .85])
HIST = '81e0ad02086db61029b1fa915bc3e950bee596523682f53c12453f91910d3d09'
BASE = '060c5f4e451902d96e4d804a8dfbb5c303f6bebda244e4a7e59b17aa71aea874'
FOUR = 'e1a1bb4c2d0d16359a1fa73e156a4473b1a8b4048594a590a902a524ccdd9bf3'
Q = 'uNR'

def heads():
    rows = [r for r in b.rows(D/'direct_heads.csv') if r['preferred']=='1']
    assert sorted(int(r['seed']) for r in rows)==list(SEEDS)
    for r in rows:
        assert [r[k] for k in ('distribution','model','slots','state','mode','step','index0')]==[
            'S','B11','H+','H','fixed','20000','199']
        p = (D/r['weights']).resolve()
        assert p==ST/'03'/f"runs/B11_{r['seed']}.npz" and b.sha(p)==r['weights_sha']
    return rows

def inputs(t):
    assert t in b.dv and t.startswith('dev_')
    x = b.dev.inputs(t, ['C06'])
    F = x.pop('F')
    return x, F, b.dev.ids(t)

def registry():
    assert b.sha(D/'manifest.csv')==FOUR
    hashes = {r['path']:r['sha256'] for r in b.rows(D/'manifest.csv')}
    files = ['direct_heads.csv','condition_pairs.csv']+['condition/'+k for k in
             ('roster.csv','plan.json','plan_addendum.json','variants.csv','fe43.py','data43.py')]
    for k in files:
        assert b.sha(D/k)==hashes[k], k
    plan, note = (b.read(C/name) for name in ('plan.json','plan_addendum.json'))
    assert note['plan_sha256']==b.sha(C/'plan.json') and note['data43_py_sha256']==b.sha(C/'data43.py')
    assert note['section']['tolerance_m']==1e-12 and 'midpoint' in plan['section']
    for path in ('../03/model03.py','../../stage_2/03/ops.py','condition/roster.csv','direct_heads.csv'):
        assert b.sha(D/path)==plan['source'][path]
    roster = b.rows(C/'roster.csv')
    tags = [r['tag'] for r in roster]
    assert tags==plan['tags'] and len(set(r['parent'] for r in roster))==len(tags)==9
    assert set(tags)=={f'dev_{f}_{s}_01' for f in ('F1','C1','C2') for s in ('S1','S3','S5')}
    old = [r for r in b.rows(C/'variants.csv') if r['condition']=='section']
    oldkeys = [(r['tag'],int(r['seed'])) for r in b.rows(D/'condition_pairs.csv')
               if r['condition']=='section' and r['phase']=='fixed' and r['key']=='C06']
    assert sorted(r['tag'] for r in old)==sorted(tags)
    assert sorted(oldkeys)==sorted((t,s) for t in tags for s in SEEDS)
    result = []
    for r in roster:
        t = r['tag']
        x,F,ids = inputs(t)
        assert b.digest(F[0])==r['force_C06'] and norm(F[:,x['fixed']])>0
        nums = list(map(int,ids['member_ids']))
        assert len(set(nums))==len(nums)==len(x['area_m2'])
        order = sorted(range(len(nums)),key=nums.__getitem__)
        # Search by numeric IDs. Equal E follows from the constant material in every parent.
        assert np.ptp(x['E_Pa'])==0
        A,role = x['area_m2'], x['member_role']
        pair = next(((i,j) for z,i in enumerate(order) for j in order[z+1:]
                     if role[i]==role[j] and A[i]==A[j]),None)
        row = {k:r[k] for k in ('tag','parent','family','scale','cohort','force_C06')}
        row.update(bars=len(nums),F_N=norm(F),Fc_N=norm(F[:,x['fixed']]),
                   eligible=int(pair is not None),reason='' if pair else 'no same role and nominal area')
        if pair:
            i,j = pair
            row.update(role=role[i],nominal_m2=A[i],E_Pa=x['E_Pa'][i],nominal_EA_N=A[i]*x['E_Pa'][i])
            for z,h in enumerate(pair,1):
                a,c = x['connectivity'][h]
                row.update({f'id{z}':nums[h],f'row{z}_0':h,f'start{z}':ids['node_ids'][a],
                            f'end{z}':ids['node_ids'][c],f'L{z}_m':x['length_m'][h]})
        result.append(row)
    cfg = dict(task='01.4B',trigger='Phase_2 paper outline A4, same load and exchanged sections',
               design='First ascending numeric member ID pair with equal role and nominal area. No response selection.',
               factors=FAC,force='original complete C06 including constrained force, fixed; no gravity rebuild',
               healthy='H__A and H__E equal current A and E for each setting',
               delta='HL minus LH, denominator max(norm(FE_HL-FE_LH), floor) by channel',
               floors=b.o.FLOOR,seeds=SEEDS,heads=heads(),tags=tags,updates=0,
               separate_04=dict(original=plan['section'],clarification=note['section'],
                                regional_designs=len(old),fixed_C06_seed_keys=len(oldkeys)),
               manifest04=FOUR,inputs04={k:hashes[k] for k in files},
               source={str(k):b.sha(ST/k) for k in ('03/model03.py','03/score03.py','02/view02.py',
                       '../stage_2/03/ops.py','01/section_B/plan14b.py')},
               inputs02={t:{k:b.digest(v) for k,v in dict(**x,F=F,**ids).items()}
                         for t in tags for x,F,ids in [inputs(t)]})
    return result,cfg

def locked():
    expected = b.read(HERE/'plan.json')
    rows, cfg = registry()
    assert b.sha(HERE/'selection.csv')==expected.pop('selection_sha256')
    import json
    assert expected==json.loads(json.dumps(cfg,default=lambda x:x.tolist()))
    assert all(r['eligible'] for r in rows)
    return rows

if __name__=='__main__':
    for name,sha in [('RESULTS.md',BASE),('manifest.csv',HIST)]:
        p = HERE/('prior_'+name)
        if not p.exists():
            assert b.sha(ROOT/name)==sha
            b.save(p,(ROOT/name).read_bytes())
        assert b.sha(p)==sha
    rows,cfg = registry()
    b.table(HERE/'selection.csv',rows)
    assert all(r['eligible'] for r in rows), 'No eligible pair, see selection.csv'
    b.dump(HERE/'plan.json',dict(**cfg,selection_sha256=b.sha(HERE/'selection.csv')))
    for r in locked():
        print(r['tag'],r['role'],r['id1'],r['id2'],r['L1_m'],r['L2_m'])
    print('Locked',b.sha(HERE/'plan.json'))
