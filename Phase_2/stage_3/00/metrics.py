"""00.3. Re-score saved healthy development vectors. No model calls or FE solves."""
from baseline import *
from numpy.linalg import norm
from math import ceil

FLOOR={'u':1e-12,'N':1e-6,'R':1.}
KEY=('source','parent','variant','load','position','method','seed','step','channel')
TAG='dev_F1_S1_01'
LOADS=['C%02d'%i for i in range(1,31)]
STEPS=dict(zip(SEEDS,(9900,10000,9600)))
ROWS=[]

def metric(q,t,p,ok=True):
    assert t.shape==p.shape and t.size and np.isfinite(t).all(), 'truth or shape'
    if not ok or not np.isfinite(p).all():
        return dict(valid=0,pass2=0,pass99=0,joint=0)
    d=norm(t)
    a=norm(p-t)
    floor=FLOOR[q]
    cen=norm(t-t.mean())
    r2=1-(a/cen)**2 if cen and not np.all(t==t[0]) else None
    hit=d>floor and a/d<=.02
    good=r2 is not None and r2>=.99
    return dict(valid=1,unit='m' if q=='u' else 'N',truth_norm=d,floor=floor,near=int(d<=floor),
                abs_error=a,e=a/max(d,floor),RMSE=a/np.sqrt(t.size),R2=r2,
                pass2=int(hit),pass99=int(good),joint=int(hit and good))

def exact_keys(plan,actual):
    assert len(plan)==len(set(plan)) and Counter(plan)==Counter(actual),'plan-key mismatch'

def reject(name,fn,msg):
    try: fn()
    except AssertionError as e:
        assert str(e)==msg,(name,e)
        ROWS.append(dict(test=name,status='caught',detail=msg))
    else: raise AssertionError('escaped '+name)

def nodal(x,U,F):
    # Reconstruct from extension, then sum signed bar-end forces.
    xyz=x['xyz_m']
    u=np.zeros_like(xyz)
    u.ravel()[x['free']]=U
    i,j=x['connectivity'].T
    vec=xyz[j]-xyz[i]
    length=norm(vec,axis=1)
    np.testing.assert_allclose(length,x['length_m'],rtol=1e-12)
    direction=vec/length[:,None]
    N=x['E_Pa']*x['area_m2']/length*np.sum((u[j]-u[i])*direction,axis=1)
    internal=np.zeros_like(xyz)
    np.add.at(internal,j,N[:,None]*direction)
    np.add.at(internal,i,-N[:,None]*direction)
    residual=(internal-F).ravel()
    free=x['free']
    balance=norm(residual[free])/max(norm(F.ravel()[free]),1e-12)
    return u,N,residual[x['fixed']],balance

def check_labels(x,t,F,ids):
    assert np.array_equal(ids,x['member_ids']),'member order'
    _,N,R,b=nodal(x,t['u'],F)
    assert b<1e-9,'balance'
    assert metric('N',N,t['N'])['e']<1e-9,'axial recovery'
    assert metric('R',R,t['R'])['e']<1e-9,'reaction recovery'
    return b

def peak(x,u,n):
    z=u[:,2]
    j=np.argmax(abs(z))
    a,b=np.argmax(n),np.argmin(n)
    return dict(z_m=z[j],node=x['node_ids'][j],tension_N=n[a],tension_id=x['member_ids'][a],
                compression_N=n[b],compression_id=x['member_ids'][b])

def envelope(x,t,p,s):
    for sign,name in [(1,'tension'),(-1,'compression')]:
        # Signed extrema. Skip bars without this sign in the truth.
        v=sign*t
        peak=v.max(axis=0)
        active=peak>0
        tol=np.maximum(1e-6,1e-8*abs(peak))
        close=v>=peak-tol
        win=np.argmax(sign*p,axis=0)
        hits=close[win,np.arange(len(win))] & ((sign*p).max(axis=0)>0)
        ROWS.append(dict(test='envelope',status='checked',seat_id=TAG,seed=s,step=STEPS[s],method='0aH_130',
                       channel='N',detail=name,planned=len(peak),eligible=int(active.sum()),control_hits=int(hits[active].sum()),
                       ties=int((close[:,active].sum(axis=0)>1).sum()),
                       envelope_MAE_N=np.mean(abs(peak-(sign*p).max(axis=0))[active])))
    # Sanity check the sign-specific control rule on the FE record itself.
        assert np.all(close[np.argmax(v,axis=0),np.arange(len(win))][active])
    assert np.isfinite(p).all()

def dev_check():
    assert TAG in dev
    meta=js('02/learning/dev/catalog.json')[TAG]
    assert meta['parent']==parents[TAG]['parent']
    def load(s,sha):
        raw=(OLD/'02/learning/dev'/TAG/('main_'+s+'.npz')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==meta[sha]
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            return {k:z[k] for k in z.files if '__' not in k or k.startswith('H__reconstructed_combo__')}
    x,y=load('x','inputs_sha'),load('y','labels_sha')
    assert np.array_equal(np.sort(np.r_[x['free'],x['fixed']]),np.arange(x['xyz_m'].size))
    assert list(x['member_ids'])==[str(i+1) for i in range(int(parents[TAG]['bars']))]
    with np.load(OLD/'04/dev/check_H.npz') as f: pred=dict(f)
    with np.load(OLD/('03/cases/'+TAG+'.npz')) as f: old={q:f['total_'+q] for q in
        'u N R E peak_mm FE_mm critical_id critical_kN FE_kN equil constitutive reaction rmse_u rmse_N rmse_R r2_u r2_N r2_R'.split()}
    assert str(pred['tag'])==TAG and str(pred['s'])=='H'
    idx=js('03/index.json')
    assert len(set(pred['keys']))==len(pred['keys']) and len(set(pred['models']))==len(pred['models'])
    prefix=('02/learning/dev',meta['parent'],'H')
    plan=[(*prefix,c,'template','0aH_130',s,STEPS[s],q) for s,c,q in product(SEEDS,LOADS,'uNR')]
    actual=[]
    maxdelta=0.
    compared=0
    for s in SEEDS:
        rid='0aH_130_'+s
        i=list(pred['models']).index(rid+'@'+str(STEPS[s]))
        oi=idx['methods'].index(dict(id=rid,step=STEPS[s],output='model'))
        T,P=[],[]
        for c in LOADS:
            key='H__reconstructed_combo__'+c
            j=list(pred['keys']).index(key)
            oj=idx['total'].index(key)
            F=x[key+'_F']
            assert hashlib.sha256(F.tobytes()).hexdigest()==pred['forces'][j] and pred['ok'][i,j]
            t={q:y[key+'_'+q] for q in 'uNR'}
            p={q:pred[q][i,j] for q in 'uNR'}
            T.append(t['N'])
            P.append(p['N'])
            balance=check_labels(x,t,F,x['member_ids'])
            U,N,R,b=nodal(x,p['u'],F)
            trueU=nodal(x,t['u'],F)[0]
            vp,vt=peak(x,U,p['N']),peak(x,trueU,t['N'])
            crit=np.argsort(-abs(t['N']),kind='stable')[:ceil(.05*len(N))]
            a=crit[0]
            scores={q:metric(q,t[q],p[q]) for q in 'uNR'}
            v={q:scores[q]['e'] for q in 'uNR'}
            v.update(E=np.mean(list(v.values())),equil=b,constitutive=metric('N',N,p['N'])['e'],
                     reaction=metric('R',R,p['R'])['e'],peak_mm=abs(vp['z_m'])*1000,FE_mm=abs(vt['z_m'])*1000,
                     critical_id=int(x['member_ids'][a]),critical_kN=p['N'][a]/1000,FE_kN=t['N'][a]/1000)
            for q in 'uNR':
                for k in ('RMSE','R2'): v[k.lower()+'_'+q]=scores[q][k]
            assert v.keys()==old.keys(), 'historical field mismatch'
            for k,value in v.items():
                ref=old[k][oi,oj]
                delta=abs(ref-value)/max(1,abs(ref))
                assert delta<1e-10,(k,value,ref)
                maxdelta=max(maxdelta,delta)
                compared+=1
            for q in 'uNR':
                full=(*prefix,key.split('__')[-1],'template',rid.rsplit('_',1)[0],s,STEPS[s],q)
                actual.append(full)
                rec=dict(test='dev_vector',status='checked',seat_id=TAG,**dict(zip(KEY,full)),**scores[q],E=v['E'])
                if q=='u':
                    rec.update(vp,**{'FE_'+k:w for k,w in vt.items()},equil=b,FE_equil=balance)
                if q=='N':
                    rec.update(constitutive=v['constitutive'],critical_ids='|'.join(x['member_ids'][crit]),
                               signed_errors_N='|'.join(map(str,(p['N']-t['N'])[crit].tolist())))
                if q=='R': rec.update(reaction=v['reaction'])
                ROWS.append(rec)
            if c=='C06' and s=='11':
                ids=x['member_ids']
                wrong=t['N'][::-1]
                fixed_load=F.ravel()[x['fixed']]
                print('C06',v,vt,vp,'fixed N',norm(fixed_load))
                reject('reversed_member_ids',lambda:check_labels(x,t,F,ids[::-1]),'member order')
                reject('reversed_values',lambda:check_labels(x,dict(t,N=wrong),F,ids),'axial recovery')
                reject('omit_Fc',lambda:check_labels(x,dict(t,R=t['R']+fixed_load),F,ids),'reaction recovery')
        envelope(x,np.stack(T),np.stack(P),s)
    exact_keys(plan,actual)
    reject('missing_row',lambda:exact_keys(plan,actual[:-1]),'plan-key mismatch')
    reject('duplicate_substitution',lambda:exact_keys(plan,actual[:-1]+actual[:1]),'plan-key mismatch')
    for n,q in enumerate(KEY):
        bad=list(actual[-1])
        bad[n]='wrong'
        reject('wrong_'+q,lambda:exact_keys(plan,actual[:-1]+[tuple(bad)]),'plan-key mismatch')
    assert compared==len(old)*len(SEEDS)*len(LOADS)
    print('fields per prediction',len(old),'comparisons',compared,'max scaled difference',maxdelta)
    vec=[r for r in ROWS if r['test']=='dev_vector']
    for seed in (*SEEDS,'pooled'):
        for q in 'uNR':
            z=[r for r in vec if r['channel']==q and (seed=='pooled' or r['seed']==seed)]
            err=[r['e'] for r in z]
            ROWS.append(dict(test='dev_summary',status='checked',seat_id=TAG,seed=seed,channel=q,planned=len(z),
                        valid=sum(r['valid'] for r in z),e=np.mean(err),median=np.median(err),P95=np.percentile(err,95),
                        RMSE=mean(z,'RMSE'),E=mean(z,'E'),**{k:sum(r[k] for r in z) for k in ('pass2','pass99','joint','near')}))

def boundaries():
    for q,f in FLOOR.items():
        for name,d in [('below',.5*f),('equal',f),('above',np.nextafter(f,np.inf))]:
            t=np.array([d,0.])
            out=metric(q,t,t*.99)
            assert out['pass2']==out['joint']==int(name=='above') and out['near']==int(name!='above')
            near(out['e'],.01*d/max(d,f))
            ROWS.append(dict(test='floor_'+name,channel=q,status='checked',**out))
        t=np.array([100.,0.])
        for name,p,ok,hit in [('at_2pct',t+[2.,0.],True,1),('over_2pct',t+[2.001,0.],True,0),
                              ('failed',t,False,0),('nan_prediction',t*np.nan,True,0)]:
            out=metric(q,t,p,ok)
            assert out['pass2']==hit
            ROWS.append(dict(test=name,channel=q,status='checked',**out))
        out=metric(q,np.ones(2)*5,np.ones(2)*5)
        assert out['R2'] is None and out['pass99']==out['joint']==0
        ROWS.append(dict(test='undefined_R2',channel=q,status='checked',**out))
        reject('bad_truth_'+q,lambda:metric(q,t*np.nan,t),'truth or shape')

def paired(plan,arms):
    """Each key represents one matched observation. A declared failure is None, never a missing row."""
    for arm in arms:
        exact_keys(plan,arm.keys())
        assert all(v is None or np.isfinite(v) for v in arm.values()),'unmarked failure'
    fail=[{k for k in plan if arm[k] is None} for arm in arms]
    common=sorted(set(plan)-set.union(*fail))
    new=[f-fail[0] for f in fail[1:]]
    return common,fail,new

def assess(plan,arms,stratum):
    """Use only required keys. Missing rows raise, explicit failures remain in the plan.

    This screen never awards a win. A common failure can leave paired scores
    comparable but invalidate a checkpoint. Include seed and task in stratum
    when these are required separately.
    """
    assert plan and len(arms)>=2, 'empty comparison'
    common,fail,new=paired(plan,arms)
    missing={stratum(k) for k in plan}-{stratum(k) for k in common}
    complete=[int(not failures) for failures in fail]
    status='pause' if missing else ('veto' if any(new) else 'eligible_only')
    result=dict(status=status,planned=len(plan),common=len(common),coverage=len(common)/len(plan),
                valid='|'.join(str(len(plan)-len(f)) for f in fail),
                failed_keys=json.dumps([sorted(f) for f in fail]),
                new_failures=json.dumps([sorted(f) for f in new]),
                layer_missing=int(bool(missing)),checkpoint_complete=int(all(complete[1:])),
                checkpoint_by_arm='|'.join(map(str,complete)))
    return common,result

def fixture():
    # Unit tests on one 18-parent stratum set. Synthetic candidates, no real D decision.
    old=[r for r in read('03/parents.csv') if r['method']=='0aH_130' and r['seed']=='11' and r['stage']=='best'
         and r['output']=='model' and r['region']=='ID']
    ref={k:float(r['E']) for k,r in index(old,'tag').items()}
    tags=sorted(subset(dev,'ID'))
    exact_keys(tags,ref.keys())
    hardest=max(tags,key=ref.get)
    others=[k for k in tags if k!=hardest and k[:-2]!=hardest[:-2]][::2]
    a,b,c=others[:3]
    def layer(t):
        return parents[t]['family'],parents[t]['scale']
    def compare(name,miss,n,expect_new,expected='veto'):
        factors=[1.,.8,.7,.4]
        arms=[{k:None if k in f else ref[k]*factors[i] for k in tags} for i,f in enumerate(miss)]
        common,decision=assess(tags,arms,layer)
        assert len(common)==n and set(common)==set(tags).difference(*miss)
        assert decision['status']==expected and decision['layer_missing']==int(expected=='pause')
        assert decision['checkpoint_complete']==0
        assert set().union(*json.loads(decision['new_failures']))==set(expect_new)
        rec=dict(test=name,source='synthetic_on_03/parents.csv',seed=11,step=9900,**decision)
        if decision['status']=='pause':
            ROWS.append(rec)
            return
        scores=np.array([[arm[t] for t in common] for arm in arms])
        base=np.mean([ref[t] for t in common])
        means=scores.mean(axis=1)
        np.testing.assert_allclose(means,base*np.array(factors[:len(arms)]))
        rec.update(ref_E=means[0],candidate_E=means[1],
                   ref_P95=np.percentile(scores[0],95),candidate_P95=np.percentile(scores[1],95),
                   delta_pp=100*(means[0]-means[1]))
        if len(arms)==4:
            m0,m1,m2,m3=means
            rec.update(load_effect=(m0-m1+m2-m3)/2,architecture_effect=(m0-m2+m1-m3)/2,interaction=m2+m1-m0-m3)
            near(rec['interaction'],.1*base)
        print(name,n,rec['failed_keys'],round(rec['delta_pp'],5),rec.get('interaction'))
        ROWS.append(rec)
    compare('hardest_fails',[[],[hardest]],17,[hardest])
    compare('equal_count_different_keys',[[a],[hardest]],16,[hardest])
    compare('fewer_but_new',[[a,b],[hardest]],15,[hardest])
    compare('four_way',[[a],[b],[c],[hardest]],14,[b,c,hardest])
    compare('same_failure',[[a],[a]],17,[],'eligible_only')
    pair=[t for t in tags if t[:-2]==hardest[:-2]]
    compare('missing_layer',[pair,pair],16,[],'pause')
    reject('implicit_failure',lambda:assess(tags,[ref,{k:v for k,v in ref.items() if k!=hardest}],layer),'plan-key mismatch')
    plan=list(product(tags,SEEDS,('main','protect')))
    def required(k):
        tag,seed,task=k
        return layer(tag),seed,task
    def check(name,ref_fail,cand_fail,n,status,complete,added):
        arms=[{k:None if k in failures else value for k in plan}
              for failures,value in ((ref_fail,1.),(cand_fail,.7))]
        common,result=assess(plan,arms,required)
        assert result['planned']==108 and result['common']==n
        assert set(common)==set(plan)-ref_fail-cand_fail
        assert result['status']==status and result['layer_missing']==int(status=='pause')
        assert result['checkpoint_complete']==complete
        assert json.loads(result['new_failures'])==[[list(k) for k in sorted(added)]]
        ROWS.append(dict(test=name,source='synthetic_main_protect',**result))
    key=(hardest,'47','protect')
    check('new_protection_failure',set(),{key},107,'veto',0,{key})
    check('complete_protection',set(),set(),108,'eligible_only',1,set())
    check('shared_protection_failure',{key},{key},107,'eligible_only',0,set())
    lost={k for k in plan if k[1]=='47'}
    check('failed_seed_both',lost,lost,72,'pause',0,set())
    reject('missing_seed',lambda:assess(plan,[dict.fromkeys(plan,1.),dict.fromkeys(set(plan)-lost,.7)],required),
           'plan-key mismatch')

if __name__=='__main__':
    dev_check()
    boundaries()
    fixture()
    print(Counter(r['status'] for r in ROWS))
    # Distinguish per-channel error from E even in case-insensitive CSV importers.
    records=[{('channel_error' if k=='e' else k):v for k,v in r.items()} for r in ROWS]
    numeric='channel_error truth_norm E abs_error RMSE equil constitutive reaction FE_equil P95 median candidate_P95 ref_P95 R2 delta_pp ref_E candidate_E interaction load_effect architecture_effect'.split()
    save('metric_tests.csv',records,numeric)
