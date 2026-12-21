"""06.2 P1. Compare only the fixed balance arm against the frozen hard λ=0 arm.
Reuse hard scores, envelopes and signed energy differences already verified in
06.1B and 06.2. No optimizer, FE solves, potential penalty or test-set reads.
"""
from pathlib import Path
import sys
from collections import defaultdict
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent), str(HERE.parent/'energy_062'), str(HERE.parent/'hard_B')]
from base06 import b, np, norm, ROOT, read, js, table, dump, sha, keyed, seeds, Q, floors, templates, inner
import evaluate062 as paired
import evaluate_b as old
from operators06 import get_batch, mechanics
from engineering06 import collect
from hard06 import WIDS

HB, ORIGINAL, OUT = ROOT/'hard_B', ROOT/'energy_062', HERE/'evaluation'
METHODS = ('hard','balance')
GROUPS = old.GROUPS
TOL = 1e-10

def archived():
    """Use only the hard-control fields from the old records, keyed by graph/load/seed."""
    for manifest,names in [
        ('manifest_B.csv',['physics_pairs.csv','hard_B/evaluate_b.py','hard_B/hard06.py',
                          'hard_B/evaluation/checked.json','hard_B/evaluation/envelopes.csv']),
        ('manifest_062.csv',['energy_062/'+name for name in (
            'evaluate062.py','plan.json','evaluation/checked.json','evaluation/summary.csv',
            'evaluation/physics_pairs.csv')])]:
        files = keyed(read(manifest),'path')
        for name in names:
            assert sha(ROOT/name)==files[name,]['sha256'],name
    base,src = js(HB/'evaluation/checked.json'),js(ORIGINAL/'evaluation/checked.json')
    roster,_,fits = old.prior()
    assert base['paired_sha']==src['previous']==sha(ROOT/'physics_pairs.csv')
    assert src['scores_sha']==sha(ORIGINAL/'evaluation/physics_pairs.csv')
    assert not base['failures'] and not src['failures']
    for s in seeds:
        assert sha(HB/f'runs/hard_{s}.npz')==base['weights'][str(s)]
    hard=keyed(read('physics_pairs.csv'),'tag','key','seed')
    records=keyed(read(ORIGINAL/'evaluation/physics_pairs.csv'),'tag','key','seed')
    assert records.keys()==hard.keys() and len(records)==1980
    keep = ['group','tag','parent','family','scale','key','seed','force_sha','step','index0',
            'distribution','slots','state','valid_hard','Fc_norm','shifted_R_norm',
            'J_max_all','J_sq10','J_sq12','J_sq14']
    keep += [q+s for q in Q for s in ('_norm','_den')]
    for k,z in records.items():
        h=hard[k]
        assert (h['distribution'],h['state'],h['slots'],h['step'],h['index0'])==('S','H','H+','20000','199')
        assert h['valid_hard']==z['valid_hard']=='1' and float(h['lambda_value'])==float(z['lambda_hard'])==0
        assert all(h[name]==z[name] for name in keep)
        assert all(z[name]==val for name,val in h.items() if name.startswith('hard_'))
        records[k]={name:val for name,val in z.items() if name in keep or name in
                    ('lambda_hard','free_force_N','Pi_FE_J','Pi_den_J') or
                    (name.startswith('hard_') and '_minus_' not in name)}
    return roster,records,fits

def trained():
    selection=js(HERE/'selection.json')
    assert selection['screen_sha']==sha(HERE/'screen.csv')
    lam=float(selection['selected'])
    assert lam in (.001,.01,.1)
    bank,hashes={},{}
    for s in seeds:
        stem=HERE/'runs'/f'balance_{s}'
        info=js(stem.with_suffix('.json'))
        assert int(info['seed'])==s and float(info['lambda_value'])==lam and int(info['steps'])==20000
        assert info['status']=='ok' and info['index0']==199
        assert info['log_sha']==sha(stem.with_suffix('.csv'))
        assert info['trace_sha']==sha(stem.with_name(stem.name+'_trace.npz'))
        assert info['fit_sha']==sha(HERE/'fit_balance.py')==selection['fit_sha']
        assert info['gate_sha']==sha(HERE/'gate.json')
        p=stem.with_suffix('.npz')
        assert info['weights_sha']==sha(p)
        with np.load(p,allow_pickle=False) as z:
            assert int(z['step'])==20000 and all(z[f'w{i}'].shape[0]==200 for i in WIDS)
            bank[s]=[z[f'w{i}'][199] for i in WIDS]
            assert all(w.dtype==np.float64 and np.isfinite(w).all() for w in bank[s])
        hashes[s]=sha(p)
    return bank,hashes,lam

def fields(meta,x,ids,keys,Y,P,envelopes):
    peaks,env,critical=collect(x,ids,keys,Y,P,meta)
    stem=OUT/'fields'/meta['group']/meta['tag']/str(meta['seed'])
    table(str(stem)+'_balance_critical.csv.gz',critical)
    gap=dict.fromkeys(keys,0.)
    for r in critical:
        if r['valid']:
            gap[r['key']]=max(gap[r['key']],abs(r['signed_error_N']-r['projected_error_N']))
    if env:
        table(str(stem)+'_balance_env.csv.gz',env)
        for sign in ('tension','compression'):
            item=[v for v in env if v['sign']==sign and v['eligible']]
            assert item
            hits=sum(v['control_hit'] for v in item)
            envelopes.append(dict(**meta,sign=sign,bars=len(env)//2,eligible=len(item),
                MAE_N=np.mean([v['abs_error_N'] for v in item]) if all(v['valid'] for v in item) else '',
                control_hits=hits,control_rate=hits/len(item),tied=sum(v['ties']>1 for v in item)))
    return peaks,gap

def evaluate(roster,controls,fits,bank,lam,lr,eps,floor_N2):
    rows=[]
    env=[r for r in read(HB/'evaluation/envelopes.csv') if r['method']=='hard']
    assert len(env)==108
    for p in roster:
        t,g=p['tag'],p['group']
        keys=templates if g=='dev_template' else inner
        assert t in b.dv and t not in b.tr
        x,ids,Y=get_batch(t,keys)
        F=x['F']
        G,L,ops=b.graph(x),b.features(x,F)[0],mechanics(x)
        Ff=F[:,x['free']]
        den2=np.maximum(np.sum(Ff*Ff,axis=1),floor_N2)
        meta={k:p[k] for k in ('group','tag','parent','family','scale')}
        for s in seeds:
            P,valid,metrics=old.score(x,G,F,Y,bank[s],L,ops)
            peaks,gap=fields(dict(**meta,seed=s,method='balance'),x,ids,keys,Y,P,env)
            # Potential is exclusively a post hoc diagnostic. Only the displacement is scored.
            Pi=paired.energies(x,ops,F,Y[0],dict(balance=P[0]),lr,eps)
            residual=norm((ops[3]@P[0].T).T-Ff,axis=1)
            for j,key in enumerate(keys):
                r=controls.pop((t,key,str(s)))
                assert all(r[k]==v for k,v in meta.items()) and r['force_sha']==b.digest(F[j])
                assert float(r['J_max_all'])==fits[t,key]['J_max_all']
                for field in ('Pi_FE_J','Pi_den_J','free_force_N'):
                    np.testing.assert_allclose(float(r[field]),Pi[field][j],rtol=TOL,atol=1e-12)
                ok=int(valid[j])
                assert peaks[j]['valid']==ok
                r.update(lambda_balance=lam,valid_balance=ok,common=ok,new_fail=1-ok,
                         reason='' if ok else 'nonfinite prediction, norm or residual',
                         balance_den_N2=den2[j],hard_equil_sq=float(r['hard_equil'])**2,
                         hard_residual_N=float(r['hard_equil'])*np.sqrt(den2[j]))
                if not ok:
                    for q in Q:
                        for stat in ('hit2','hit99','joint'):r[f'balance_{q}_{stat}']=0
                    rows.append(r)
                    continue
                vals=metrics[j]
                vals.update({k:v for k,v in peaks[j].items() if k not in meta and k not in ('method','valid','seed','key')})
                for q,y in zip(Q,Y):
                    assert vals[q+'_near']==int(r['hard_'+q+'_near'])
                    if not vals[q+'_undefined_R2']:
                        vals[q+'_R2']=1.-(vals[q+'_abs']/norm(y[j]-y[j].mean()))**2
                        assert int(vals[q+'_R2']>=.99)==vals[q+'_hit99']
                    else:vals[q+'_R2']=''
                for name in ('FE_z','FE_tension','FE_compression'):
                    assert float(r['hard_'+name])==vals[name] and r['hard_'+name+'_id']==str(vals[name+'_id'])
                vals['gap_all']=vals['MS']-float(r['J_max_all'])
                vals['axial_cross_abs_N']=gap[key]
                vals['equil_sq']=residual[j]**2/den2[j]
                vals['residual_N']=residual[j]
                assert np.isclose(vals['equil_sq'],vals['equil']**2,rtol=1e-12,atol=1e-20)
                assert vals['gap_all']>=-1e-9 and gap[key]<1e-5
                r.update({'balance_'+k:v for k,v in vals.items()})
                r.update({k:v[j] for k,v in Pi.items() if k.startswith('balance_')})
                for field in ('E','MS','u','N','R','equil','equil_sq','residual_N','critical_MAE',*paired.ENERGY):
                    r['hard_minus_balance_'+field]=float(r['hard_'+field])-float(r['balance_'+field])
                rows.append(r)
    assert not controls and len(rows)==1980 and len(env)==216
    return rows,env

def summarize(rows,roster):
    # Same class weighting, paired stratified 2000 parent draws and D as 06.2.
    summary,changes,D=paired.contrasts(rows,roster,'hard','balance')
    old_summary=keyed(read(ORIGINAL/'evaluation/summary.csv'),'group','subset','seed','method')
    groupings=defaultdict(list)
    for r in rows:
        if not r['common']:continue
        for label in ('all',r['family'],r['scale'],r['key'][0]):
            groupings[r['group'],label,int(r['seed'])].append(r)
    for r in summary:
        arm=r['method']
        if arm=='hard' and r['planned']==r['common']:
            ref=old_summary[r['group'],r['subset'],str(r['seed']),arm]
            for name in (*paired.cmp.EFFECTS,*paired.ENERGY,'all_joint'):
                np.testing.assert_allclose(r[name],float(ref[name]),rtol=TOL,atol=TOL)
        if not r['estimable']:continue
        # Square of each normalized residual, averaged over loads then classes then parents.
        extras=[]
        for s in (seeds if r['seed']=='mean' else [r['seed']]):
            a=groupings[r['group'],r['subset'],s]
            by_parent=defaultdict(lambda:defaultdict(list))
            for v in a:
                by_parent[v['parent']][v['key'][0]].append([float(v[arm+'_'+k]) for k in ('equil','equil_sq','residual_N')])
            means=np.array([np.mean([np.mean(z,axis=0) for z in cls.values()],axis=0) for cls in by_parent.values()])
            q50,q95=np.quantile([float(v[arm+'_equil']) for v in a],[.5,.95])
            extras.append([*means.mean(axis=0),q50,q95,np.quantile(means[:,0],.95)])
        result=np.mean(extras,axis=0)
        assert np.isclose(result[0],r['equil'],rtol=1e-12,atol=1e-12)
        r.update(dict(zip(('equil_sq','residual_N','equil_median','equil_P95','equil_parent95'),result[1:])))
    return summary,changes,{'balance_vs_hard':D}

def complete_env(rows):
    for a in rows:a['seed']=int(a['seed'])
    index=keyed(rows,'tag','seed','method','sign')
    for a in rows:
        group=[index[a['tag'],a['seed'],m,a['sign']] for m in METHODS]
        assert len({int(v['eligible']) for v in group})==len({int(v['tied']) for v in group})==1
        a['common']=int(all(v['MAE_N']!='' for v in group))
    out=[]
    for m in METHODS:
        for sign in ('tension','compression'):
            for s in (*seeds,'mean'):
                take=[v for v in rows if v['method']==m and v['sign']==sign and (s=='mean' or v['seed']==s)]
                assert len(take)==(54 if s=='mean' else 18)
                p=[v for v in take if v['common']]
                out.append(dict(method=m,sign=sign,seed=s,planned_graph_seeds=len(take),common=len(p),
                    eligible=sum(int(v['eligible']) for v in take),hits=sum(int(v['control_hits']) for v in take),
                    paired_MAE_N=np.mean([float(v['MAE_N']) for v in p]) if p else '',
                    paired_control_rate=np.mean([float(v['control_rate']) for v in p]) if p else ''))
    return out

def validation(rows,summary):
    tab=keyed(summary,'group','subset','seed','method')
    lookup=keyed(rows,'tag','key','seed')
    check={}
    for s in seeds:
        log=read(HERE/'runs'/f'balance_{s}.csv')
        assert [int(r['step']) for r in log]==list(range(100,20001,100))
        assert all(int(r['valid'])==612 for r in log)
        assert all(abs(.5*(float(r['template'])+float(r['primary']))-float(r['selection']))<TOL for r in log)
        t,p=[tab[g,'all',s,'balance'] for g in ('dev_template','ID_inner')]
        n=t['valid']+p['valid']
        check[s]=dict(valid=n,planned=612)
        if n==612:
            v=dict(template=t['E'],primary=p['E'],selection=.5*(t['E']+p['E']))
            err=max(abs(v[k]-float(log[-1][k])) for k in v)
            assert err<TOL
            with np.load(HERE/'runs'/f'balance_{s}_trace.npz',allow_pickle=False) as trace:
                assert list(trace['tags'])==b.sel and list(trace['keys'])==templates+inner
                assert ''.join(trace['channels'])==Q and trace['steps'][-1]==20000
                scored=np.array([[[float(lookup[t,k,str(s)]['balance_'+q]) for q in Q]
                                  for k in templates+inner] for t in b.sel])
                channel_err=float(abs(trace['errors'][-1]-scored).max())
                assert scored.shape==(18,34,3) and channel_err<TOL
            check[s].update(v,log_max_abs=err,channel_max_abs=channel_err)
    return check

def main():
    plan=js(HERE/'plan.json')
    assert plan['potential_weight']==0 and (plan['distribution'],plan['slots'],plan['state'])==('S','H+','H')
    assert all(sha(ROOT/f)==digest for f,digest in plan['manifests'].items())
    assert js(HERE/'gate.json')['passed']
    lr,eps,floor=plan['Lr_m'],plan['floor_J'],plan['floor_N2']
    assert (lr,eps,floor)==(45.,1e-12,1e-24)
    bank,hashes,lam=trained()
    roster,controls,fits=archived()
    rows,env=evaluate(roster,controls,fits,bank,lam,lr,eps,floor)
    summary,changes,D=summarize(rows,roster)
    logs=validation(rows,summary)
    env_summary=complete_env(env)
    for name,entries in [('physics_pairs',rows),('summary',summary),('paired_changes',changes),
                         ('envelopes',env),('envelope_summary',env_summary)]:
        table(OUT/(name+'.csv'),entries)
    dump(OUT/'D.json',D)
    common=[r for r in rows if r['common']]
    cols=['balance_'+k for k in ('u_explicit_rel','N_explicit_rel','R_explicit_rel','free_cross','endpoint_cross',
         'endpoint_N','endpoint_R','constitutive','reaction','axial_cross_abs_N','Pi_identity_rel')]
    receipt=dict(scope='06.2 balance P1',distribution='S',state='H',slots='H+',lambda_value=lam,
        reference='hard',candidate='balance',step=20000,index0=199,weights=hashes,previous=sha(ROOT/'physics_pairs.csv'),
        hard_Pi_source=sha(ORIGINAL/'evaluation/physics_pairs.csv'),selection=sha(HERE/'selection.json'),
        scores_sha=sha(OUT/'physics_pairs.csv'),validation=logs,denominator='max(||Ff||^2,1e-24 N^2)',floor_N2=floor,
        energy_use='diagnostic only',Lr_m=lr,Pi_floor_J=eps,dPi_ratio_FE_floor_J=1.e-20,
        FE='-0.5 Ff dot u_FE checked against signed Pi(u_FE)',direction='reference minus candidate',
        interval='2000 paired parents within family x scale, seed 6101',
        coverage={g:dict(planned=n*3,common=sum(r['group']==g for r in common),
            new_fail=sum(r['new_fail'] for r in rows if r['group']==g)) for g,n in GROUPS.items()},
        failures=[{k:r[k] for k in ('tag','seed','key','reason')} for r in rows if not r['common']],
        maxima={k:max(float(r[k]) for r in common) for k in cols} if common else {},
        minimum_joint_gap=min((r['balance_gap_all'] for r in common),default=None))
    dump(OUT/'checked.json',receipt)
    print(receipt['coverage'],receipt['minimum_joint_gap'])
    print(D['balance_vs_hard'])
    for r in summary:
        if r['seed']=='mean' and r['subset']=='all':
            print(r['group'],r['method'],[(k,r[k]) for k in ('E','N','equil','equil_sq','E_parent95','dPi_ratio_FE')])

if __name__=='__main__':main()

