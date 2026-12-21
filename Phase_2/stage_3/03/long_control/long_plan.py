from long_model import *
prior_sha='19f42d65e6cfe5d74d0ec17fac3fb38ed159ed601abe0a209978e628099e7c5d'
def audit_prior():
    assert sha(P/'prior_manifest.csv')==prior_sha
    files=rows(P/'prior_manifest.csv')
    assert len(files)==700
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

def trigger():
    audit_prior()
    orig=read('D.json')
    first=[r for r in rows('far_bounds.csv') if r['actual']=='1']
    witness=[]
    for v in first:
        ok=int(v['far'])>0 and int(v['h'])==4 and float(v['N_norm'])>1e-6 and int(v['stable'])==1 and min(float(v[k]) for k in ('b10','b12','b14','independent_qr'))>.02
        assert ok==bool(int(v['trigger'])) and float(v['far_local_max'])==0
        if ok:witness.append(v)
    assert len(witness)==read('bounds_gate.json')['A']
    # Verify one independent witness on permitted vectors, before the new run.
    if witness:
        from bounds03 import bounds
        best=max((v for v in witness if v['key']!='S_half'),key=lambda v:float(v['b12']))
        t=best['tag'];keys0=[best['key']]
        x=dev.inputs(t,keys0);N=dev.targets(t,keys0)['N'][0]
        mask=reach(x,x['F'][0])[1]>4
        rank,e,q,r=bounds(graph(x)['N'][mask],N[mask])
        assert mask.sum()==int(best['far']) and min(*e,q)/norm(N)>.02
        assert max(abs(a/norm(N)-float(best[k])) for a,k in zip(e+[q],['b10','b12','b14','independent_qr']))<1e-10
    b=Counter()
    for v in rows('condition_B.csv'):
        a,z,u,w,f=map(float,[v[k] for k in ['B01_near','B11_near','B01_far','B11_far','far_share']])
        ok=int(v['graphs'])>=6 and int(v['families'])==3 and a>1e-12 and u>1e-12 and 1-z/a>=.05 and w>=u and f>=.5
        assert ok==bool(int(v['condition']))
        b[v['q']]+=int(ok)
    A_on=bool(witness);B_on=any(n>=2 for n in b.values())
    assert (A_on,B_on)==(orig['condition_A'],orig['condition_B']) and (A_on or B_on)
    assert len(rows('distance_bins.csv'))==17496
    points=rows(S/'01/point_keys.csv')
    assert len(points)==216 and len(set((r['tag'],r['load']) for r in points))==216
    for t in read(S/'02/plan.json')['cross']:
        part=[r for r in points if r['tag']==t]
        assert len(part)==24 and {v['sha256'] for v in part}=={sha(S/'01'/part[0]['file'])}
    for s in seeds:
        r=read(f'runs/B11_{s}.json')
        assert r['source']=='fit' and r['measured_steps']==r['steps']==r['fixed']==20000
        assert sha(f'runs/B11_{s}.npz')==r['weights_sha']
    dump(P/'trigger.json',dict(previous=prior_sha,A=A_on,above=len(witness),planned=len(first),
        empty=sum(int(r['empty']) for r in first),by_key=Counter(v['key'] for v in witness),
        audited_witness=best if witness else None,B=B_on,seeds_meeting_B=b,
        B11_complete=True,phase='formal',earlier_long_pilot=False,round=1))
def plan():
    trigger()
    slots=rows('healthy_slots.csv')
    assert len(slots)==6500 and len(set(r['parent'] for r in slots))==130
    for i,t in enumerate(tr):
        x=train.inputs(t);kh=digest(x['E_Pa']*x['area_m2']/x['length_m'])
        assert list(train.keys(t))==keys
        for j,r in enumerate(slots[50*i:50*i+50]):
            assert r['tag']==t and r['state']=='H' and int(r['slot'])==j and r['key']==keys[j]
            assert r['stiffness_sha']==kh and r['force_sha']==digest(x['F'][j])
    log=[];pairs=[]
    for s in seeds:
        ref=read(f'runs/B11_{s}.json');w,record=long_init(s,graph(train.inputs(tr[0])))
        assert all(record[k]==ref[k] for k in ('init_local','init_global'))
        assert ref['order_sha']==sha(f'orders/{s}.npz')
        O=load(f'orders/{s}.npz');I=O['Hplus_index']
        assert I.shape==(20000,16) and np.array_equal(I,O['parent']*50+O['slot'])
        assert np.array_equal(I,order(130,s,20000,tr)[1])
        cnt=np.bincount(I.ravel());assert len(cnt)==6500 and min(cnt)>0
        for i,r in enumerate(slots):
            pairs.append(dict(seed=s,tag=r['tag'],parent=r['parent'],index=i,slot=i%50,key=r['key'],state='H',count=cnt[i],same_index=True))
        log.append(dict(seed=s,**record))
    table(P/'initialization.csv',log);table(P/'batch_pairs.csv',pairs)
    original=next(r for r in rows('arms.csv') if r['arm']=='B11')
    total=sum(a.size for a in w)
    assert total-int(original['params'])==extra*(H*19+3)
    table(P/'arms.csv',[dict(original,coarse=0),dict(original,arm=name,backbone='B1+coarse',coarse=extra,params=total)])
    cfg=read('budget.json')
    dump(P/'plan.json',dict(arm=name,round=1,target='B11',trigger=sha(P/'trigger.json'),params=total,
        restriction='bilinear transpose divided by column mass on normalized XY; free forces only',
        graph='5x5, four neighbors with inverse squared plan spacing, lazy symmetric diffusion I-0.8 L/max degree',
        taps=taps,heads=['horizontal','vertical','layer signed gradient of vertical','support distance modulated vector'],
        interpolation='bilinear, endpoint difference for axial, independent readouts',extra_rng=[3104,341,'seed'],
        library='H+',seeds=seeds,steps=cfg['steps'],lr=cfg['lr'],batch=cfg['batch'],selection=cfg['selection'],
        D_ref='B11',endpoint='fixed 20k ID inner',distance='same 01 points, bins 0-4/5-8/9+, both masks nonempty for near vs far, all nonempty far separately',
        boot=2000,boot_seed=3104,old_D=sha('D.json'),slots=sha('healthy_slots.csv'),
        orders={str(s):sha(f'orders/{s}.npz') for s in seeds},
        evidence={k:sha(k) for k in ['model03.py','engine03.py','budget.json','bounds_gate.json','cost_probe.csv','distance_bins.csv']},
        locked={k:sha(P/k) for k in ['long_model.py','long_plan.py','long_prepare.py','long_train.py','batch_pairs.csv','initialization.csv']}))
    print('formal one round',total,read(P/'trigger.json')['above'])
if __name__=='__main__':plan()
