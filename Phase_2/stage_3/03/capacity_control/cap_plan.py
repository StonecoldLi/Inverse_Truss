"""Lock a single nearest-width H+ global control using only P0 evidence and parameter shapes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine03 import *
from fit03 import guard
P=Path('capacity_control')
name='B01W'
winds=keys[2:6]
prior_sha='60e668b589dab170d374b73baa37db2866d066d49ff8648db1eef7b9703b3748'
def audit_prior():
    assert sha(P/'prior_manifest.csv')==prior_sha
    files=rows(P/'prior_manifest.csv')
    assert len(files)==595
    for r in files:
        f=P/'prior_RESULTS.md' if r['path']=='RESULTS.md' else Path(r['path'])
        assert sha(f)==r['sha256'],f
    assert (R/'RESULTS.md').read_bytes().startswith((R/P/'prior_RESULTS.md').read_bytes())
    pf=read('preflight.json')
    assert pf['go'] and pf['plan_sha']==sha(OLD/'plan.json')
    assert pf['stage01']==73 and pf['stage02']==2143
    assert read('validation.json')['view_sha']==sha(S/'02/evidence.sha256')
    for k,v in read(OLD/'plan.json')['code'].items():assert sha(OLD/k)==v
    gate0=read('bounds_gate.json');src=Path(gate0['source'])
    assert gate0['applicable'] and gate0['h']==4 and sha(src)==gate0['csv'] and sha(src.with_suffix('.py'))==gate0['script']
    assert guard()==20000 and sum(int(v['actual']) for v in rows('far_bounds.csv'))==150
    assert len(tr)==130 and len(sel)==18 and len(dv)==30 and not set(tr)&set(dv)
    assert all(list(select.keys(t))==templates+inner for t in sel)
    assert all(list(dev.keys(t))==evalkeys for t in dv)
    assert len(rows('learning.csv'))==2400 and len(rows('runs.csv'))==12
    assert read('pair_status.json')['gate']=='complete' and read('D.json')['fixed_intersection']==4500

def flat(w):return digest(np.concatenate([m.ravel() for m in w]))
def widened(seed,G,n):
    base=init(seed,G,False)
    assert base[0].shape[1]==48 and len(base)==5 and n>48
    rng=np.random.default_rng(np.random.SeedSequence([3103,331,seed]))
    expanded=[];novel=[]
    for j,(a,sd) in enumerate(zip(base,[.18,.28,.004,.004,.004])):
        dim=1 if j<2 else 0
        shape=list(a.shape);shape[dim]=n-48
        x=rng.normal(0,sd,shape)
        expanded.append(np.concatenate([a,x],axis=dim))
        novel.append(x)
    shared=[v[:,:48] if j<2 else v[:48] for j,v in enumerate(expanded)]
    assert all(np.array_equal(a,b) for a,b in zip(shared,base))
    return expanded,dict(init_shared=flat(shared),init_extra=flat(novel),init_full=flat(expanded))

def design():
    audit_prior()
    archive={r['arm']:r for r in rows('arms.csv')}
    ref=[r for r in rows('paired_effects.csv') if r['scope']=='ID' and r['group']=='inner'
         and r['seed'] in [str(s) for s in seeds]+['mean'] and r['q']=='E' and r['contrast']=='B01-B11']
    assert len(ref)==4 and all(float(r['delta'])>0 for r in ref)
    assert archive['B01']['library']==archive['B11']['library']=='H+'
    x=train.inputs(tr[0]);G=graph(x)
    common=init(11,G,False);full=init(11,G,True)
    unit=sum(v.shape[0] if j<2 else v.shape[1] for j,v in enumerate(common))
    n0=sum(a.size for a in common);target=sum(a.size for a in full)
    assert n0==int(archive['B01']['params'])==48*unit and target==int(archive['B11']['params'])>n0
    # The parameter count is strictly linear, so these bracket the real-valued optimum.
    lower=target//unit
    n=min([lower,lower+1],key=lambda w:(abs(w*unit-target),w))
    table(P/'widths.csv',[dict(hidden=w,params=w*unit,difference=w*unit-target,chosen=int(w==n)) for w in (48,lower,lower+1)])
    table(P/'arms.csv',[dict(archive[a],global_hidden=48) for a in ('B00','B01','B11')]+[
        dict(archive['B01'],arm=name,params=n*unit,global_hidden=n)])
    slots=rows('healthy_slots.csv')
    assert len(slots)==6500 and len(set(r['parent'] for r in slots))==130
    for i,t in enumerate(tr):
        xi=train.inputs(t);stiff=digest(xi['E_Pa']*xi['area_m2']/xi['length_m'])
        assert list(train.keys(t))==keys
        for j,r in enumerate(slots[50*i:50*i+50]):
            assert r['tag']==t and r['state']=='H' and int(r['slot'])==j and r['key']==keys[j]
            assert r['stiffness_sha']==stiff and r['force_sha']==digest(xi['F'][j])
    init_log=[];batches=[]
    for s in seeds:
        w,record=widened(s,G,n)
        assert sum(v.size for v in w)==n*unit
        # Zeroing just the added readout rows must restore the exact original function.
        off=[z.copy() for z in w]
        for z in off[2:]:z[48:]=0
        f=x['F']
        orig=prediction(x,G,f,init(s,G,False));off_p=prediction(x,G,f,off)
        err=max(check(b,a,'zero extra readout') for a,b in zip(orig,off_p))
        idx=load(f'orders/{s}.npz')
        I=idx['Hplus_index']
        assert I.shape==(20000,16) and np.array_equal(I,idx['parent']*50+idx['slot'])
        assert np.array_equal(I,order(130,s,20000,tr)[1])
        for a in ['B01','B11']:
            v=read(f'runs/{a}_{s}.json')
            assert record['init_shared']==v['init_global'] and v['order_sha']==sha(f'orders/{s}.npz')
            assert v['steps']==v['measured_steps']==20000 and v['source']=='fit'
        init_log.append(dict(seed=s,**record,restore_error=err))
        count=np.bincount(I.ravel(),minlength=6500)
        assert (count>0).all()
        for i,r in enumerate(slots):
            batches.append(dict(seed=s,tag=r['tag'],parent=r['parent'],slot=i%50,index=i,key=r['key'],
                state=r['state'],B01=int(count[i]),B01W=int(count[i]),B11=int(count[i])))
    table(P/'batch_pairs.csv',batches)
    table(P/'initialization.csv',init_log)
    cfg=read('budget.json')
    dump(P/'plan.json',dict(arm=name,objective='Test whether a parameter-matched global H+ control accounts for the B11 vs B01 gain',
        trigger_B01_minus_B11_pp={r['seed']:float(r['delta_pp']) for r in ref},previous=prior_sha,
        target=target,params=unit*n,per_hidden=unit,global_hidden=n,difference=n*unit-target,
        basis='0a-H unchanged',library='H+',local=False,extra_rng='SeedSequence([3103,331,seed])',
        seeds=seeds,steps=cfg['steps'],lr=cfg['lr'],batch=cfg['batch'],selection=cfg['selection'],
        original_D=sha('D.json'),D_ref='B00',diagnostic_D_pairs=['B01-B01W','B01W-B11','B01-B11'],
        endpoint='fixed 20k, 18 ID, inner',boot=2000,boot_seed=3104,
        orders={str(s):sha(f'orders/{s}.npz') for s in seeds},slots=sha('healthy_slots.csv'),
        evidence={k:sha(k) for k in ['model03.py','engine03.py','budget.json','bounds_gate.json','cost_probe.csv','batch_pairs.csv']},
        locked={k:sha(P/k) for k in ['cap_plan.py','cap_train.py','widths.csv','batch_pairs.csv','initialization.csv']}))
    print('Locked before fitting',name,n,n*unit,target,n*unit-target,flush=True)

if __name__=='__main__':design()
