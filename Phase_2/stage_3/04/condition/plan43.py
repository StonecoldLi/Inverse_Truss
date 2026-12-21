"""04.3 only. Freeze choices before scoring. Do not fit, run A4 or open held responses."""
from pathlib import Path
import sys,inspect
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from base04 import *
sys.path.insert(0,str(S/'03'))
import model03 as b
from view02 import GEOM, IDS
TRIALS=('spacing','support','section')
LOADS=('C06','S350')
POINTS=[r for r in read(S/'01/point_keys.csv') if r['load']=='P01']
TAGS=sorted(p['tag'] for p in POINTS)
SEEDS=(11,29,47)
assert TAGS==sorted(f'dev_{f}_S{i}_01' for f in families for i in (1,3,5))
assert len(set(p['parent'] for p in POINTS))==9 and set(TAGS)<=set(b.dv)
assert set(LOADS)<=set(old.dv) and old.dv['S350']['ratio']==.35
assert all(old.records[t]['role'] in ('select18','diagnose12') for t in TAGS)
def original(t):
    assert t in TAGS
    x=b.dev.inputs(t,LOADS)
    x.update(b.dev.ids(t))
    # Nominal masses for rebuilding only. No prior variant inputs or responses.
    raw=old.lib['dev'].inputs(t)
    for k in GEOM+IDS:assert np.array_equal(x[k],raw[k]),(t,k)
    for k in ('density_kg_m3','gravity_m_s2','ball_mass_kg','other_mass_kg'):x[k]=raw[k]
    return x
def weights():
    heads=[a for a in read(R/'direct_heads.csv') if a['preferred']=='1']
    assert [int(a['seed']) for a in heads]==list(SEEDS)
    out={}
    for a in heads:
        assert (a['distribution'],a['model'],a['slots'],a['state'],a['mode'])==('S','B11','H+','H','fixed')
        assert int(a['step'])==20000 and int(a['index0'])==199 and sha(R/a['weights'])==a['weights_sha']
        with np.load(R/a['weights'],allow_pickle=False) as z:
            assert int(z['step'])==20000
            out[int(a['seed'])]=[z[f'w{i}'][199].copy() for i in range(9)]
    return out
def freeze():
    priorm=HERE/'prior_manifest.csv';prior=HERE/'prior_RESULTS.md'
    if not priorm.exists():write(priorm,(R/'manifest.csv').read_bytes())
    assert sha(priorm)=='21bd53cb7ce902de8b3d9e05e5e54143a12e711f20ed9c6609ea56d0d8bfb0ca'
    baseline=index(read(priorm),'path')
    if not prior.exists():write(prior,(R/'RESULTS.md').read_bytes())
    assert sha(prior)==baseline['RESULTS.md']['sha256']
    assert js(R/'gate04.json')['passed'] and js(R/'D.json')['preferred_06']=='S'
    assert len(read(R/'scale_split.csv'))==130
    assert all(r['state']=='H' for r in read(R/'slot_checks.csv'))
    assert all(sha(R/k)==v for k,v in js(R/'gate04.json')['files'].items())
    assert set(weights())==set(SEEDS)
    code=inspect.getsource(b.o.graph)
    assert 'return o.graph(' in inspect.getsource(b.graph)
    assert 'sz==4,sx==1,sz>4 and sx>1' in code and '.12*kind[0]+.016*(1-kind[0])' in code
    roster=[]
    for t in TAGS:
        x=original(t);a=old.records[t];pt=next(r for r in POINTS if r['tag']==t)
        h=int(pt['node0']);j=3*h+2
        assert str(x['node_ids'][h])==pt['node_id'] and pt['parent']==a['parent'] and int(pt['dof0'])==j
        assert j in x['free'] and h in x['connectivity'][x['member_role']=='upper_chord']
        P=x['xyz_m'][:,:2]
        assert np.all((P[h]>P.min(0))&(P[h]<P.max(0)))
        sx,sy,sz=map(int,np.bincount(x['fixed']%3,minlength=3))
        kind=lambda z:[int(z==4),int(sx==1),int(z>4 and sx>1)]
        assert np.array_equal(b.graph(x)['g'][1:4],kind(sz))
        def factor(z):return .12 if kind(z)[0] else .016
        roster.append(dict(tag=t,parent=a['parent'],family=a['family'],scale=a['scale'],cohort=a['role'],
            node_id=pt['node_id'],node0=h,added_dof0=j,sx=sx,sy=sy,sz=sz,kind=''.join(map(str,kind(sz))),
            plus_kind=''.join(map(str,kind(sz+1))),prefactor=factor(sz),plus_prefactor=factor(sz+1),
            force_C06=hasharr(x['F'][0]),force_S350=hasharr(x['F'][1])))
    assert [a['tag'] for a in roster if a['kind']!=a['plus_kind']]==[t for t in TAGS if '_F1_' in t]
    table(HERE/'roster.csv',roster)
    refs=['../01/point_keys.csv','../00/split_plan.csv','../02/load_plan.csv','../02/held_design.csv',
        '../03/model03.py','../03/engine03.py','../../stage_2/03/ops.py','direct_heads.csv','gate04.json','D.json','condition/roster.csv']
    dump(HERE/'plan.json',dict(task='04.3',trigger='B11 global support encoding discontinuity on F1 at fixed geometry: sz 4 -> 5, kind 100 -> 001, U prefactor .12 -> .016',
        previous_accuracy_claim=False,condition_claim=False,distribution='S',weights='B11 H+ fixed 20000',seeds=SEEDS,
        tags=TAGS,loads=LOADS,order=TRIALS,spacing='y about plan centre x1.10, x and z held',support='01.2 P01 upper interior +Z restraint',
        section='area ratio .85 if member midpoint x < midspan, 1.15 otherwise, same density and E',
        force='first same full force; rebuild and deduplicate per tag/condition/key if relative L2<=1e-10',
        scores='native free/fixed totals; changes in original ordered full DOF space, zero constrained u and free R',
        main='fixed force; median over seeds of relative change of equal parent/load mean E; also parent and load-level medians',
        secondary='changed forces only, separate denominator; report rebuild vs fixed and original',
        intervals='one parent per family/scale: raw rows only',followup='strict >0.20, report only',updates=0,
        source={p:sha(R/p) for p in refs}))
    print('Frozen',len(roster),'development parents and 3 fixed S heads; three F1 encoding jumps.')
if __name__=='__main__':freeze()
