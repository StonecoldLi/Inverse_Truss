"""Fixed 20k evaluation for 06.2. No tuning, parameter updates or new FE solves.

The archived B11 direct and lambda=0 heads supply scores. Their displacements
are replayed only to compute energies absent from the 06.1 tables. All three
methods use the same signed potential and the same displacement reference.
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent), str(HERE.parent/'hard_B')]
from base06 import (b, np, norm, ROOT, read, js, table, dump, sha, keyed, heads,
                    seeds, Q, floors, templates, inner)
from hard06 import predict, WIDS
import evaluate_b as old
import compare06 as cmp
from operators06 import get_batch, mechanics
from engineering06 import collect

HB = ROOT/'hard_B'
OUT = HERE/'evaluation'
METHODS = ('direct','hard','potential')
GROUPS = old.GROUPS
PAIRS = (('direct','hard'),('hard','potential'),('direct','potential'))
ENERGY = ('Pi_J','dPi_J','dPi_scaled','dPi_ratio_FE')
TOL = 1.e-10

def prior():
    registry = keyed(read('manifest_B.csv'),'path')
    for rel in ('physics_pairs.csv','weights.csv','hard_B/hard06.py','hard_B/evaluate_b.py',
                'hard_B/evaluation/summary.csv','hard_B/evaluation/D.json',
                'hard_B/evaluation/envelopes.csv','hard_B/evaluation/checked.json'):
        assert sha(ROOT/rel)==registry[rel,]['sha256']
    roster,_,fits = old.prior()
    controls = keyed(read('physics_pairs.csv'),'tag','key','seed')
    receipt = js(HB/'evaluation/checked.json')
    assert len(controls)==1980 and receipt['paired_sha']==sha(ROOT/'physics_pairs.csv')
    assert not receipt['failures']
    for r in controls.values():
        assert r['common']==r['valid_direct']==r['valid_hard']=='1'
        assert (r['step'],r['index0'],r['lambda_value'],r['distribution'])==('20000','199','0','S')
    baseline,_ = heads()
    hard,hashes = old.weights()
    assert all(hashes[s]==receipt['weights'][str(s)] for s in seeds)
    return roster,controls,fits,baseline,hard

def dot(a,c):
    return np.sum(a*c,axis=1)

def energies(x,ops,F,u,fields,lr,eps):
    """Evaluate signed Pi in joules and verify the difference two independent ways."""
    k,An,_,K = ops
    ff = F[:,x['free']]
    mean_EA = np.mean(x['E_Pa']*x['area_m2'])
    den = np.maximum(dot(ff,ff)*lr/mean_EA,eps)
    def Pi(v):
        return .5*dot(v,(K@v.T).T)-dot(v,ff)
    fe = -.5*dot(ff,u)
    assert np.max(abs(fe-Pi(u))/np.maximum(abs(fe),1.e-20))<TOL
    assert np.all(fe<0) and np.all(den>0)
    out = dict(Pi_FE_J=fe,Pi_den_J=den,free_force_N=norm(ff,axis=1))
    for arm,v in fields.items():
        raw = Pi(v)
        de = raw-fe
        du = v-u
        shifted = .5*dot(du,(K@du.T).T)
        # The quadratic form of the displacement error must agree with
        # half the sum of squared recovered axial-force errors over k.
        dN = (An@du.T).T
        axial = .5*np.sum(dN*dN/k[None,:],axis=1)
        measure = np.maximum.reduce((abs(fe),abs(de),den))
        err = np.maximum(abs(de-shifted),abs(de-axial))/measure
        ok = np.isfinite(v).all(axis=1)
        assert np.all(err[ok]<TOL) and np.all(shifted[ok]>=0)
        for key,value in zip(ENERGY+('Pi_identity_rel',),(raw,de,de/den,de/np.maximum(abs(fe),1.e-20),err)):
            out[arm+'_'+key] = value
    return out

def check_replay(rows,Y,arrays,ops,x,F):
    """Require replay to match stored direct/zero displacements and balance per key."""
    k,An,Kcf,Kff = ops
    f,c = x['free'],x['fixed']
    for arm,p in arrays.items():
        e = old.metrics(Y,p)
        res = (Kff@p[0].T).T-F[:,f]
        e['equil'] = norm(res,axis=1)/np.maximum(norm(F[:,f],axis=1),1e-12)
        for name in ('u','N','R','E','MS','equil'):
            ref = np.array([float(r[arm+'_'+name]) for r in rows])
            np.testing.assert_allclose(e[name],ref,rtol=TOL,atol=TOL)

def env_and_critical(meta,x,ids,keys,Y,P,envelopes):
    peaks,env,critical = collect(x,ids,keys,Y,P,meta)
    stem = OUT/'fields'/meta['group']/meta['tag']/str(meta['seed'])
    table(str(stem)+'_potential_critical.csv.gz',critical)
    gap = dict.fromkeys(keys,0.)
    for r in critical:
        if r['valid']:
            gap[r['key']] = max(gap[r['key']],abs(r['signed_error_N']-r['projected_error_N']))
    if env:
        table(str(stem)+'_potential_env.csv.gz',env)
        for sign in ('tension','compression'):
            rows = [v for v in env if v['sign']==sign and v['eligible']]
            assert rows
            hits = sum(v['control_hit'] for v in rows)
            complete = all(v['valid'] for v in rows)
            envelopes.append(dict(**meta,sign=sign,bars=len(env)//2,eligible=len(rows),
                  MAE_N=np.mean([v['abs_error_N'] for v in rows]) if complete else '',
                  control_hits=hits,control_rate=hits/len(rows),tied=sum(v['ties']>1 for v in rows)))
    return peaks,gap

def evaluate(roster,controls,fits,baseline,hard,bank,lam,lr,eps):
    keep = ['group','tag','parent','family','scale','key','seed','force_sha','step','index0',
            'distribution','slots','state','valid_direct','valid_hard','Fc_norm','shifted_R_norm',
            'J_max_all','J_sq10','J_sq12','J_sq14']
    keep += [q+s for q in Q for s in ('_norm','_den')]
    rows = []
    envelopes = [r for r in read(HB/'evaluation/envelopes.csv') if r['method'] in ('direct','hard')]
    assert len(envelopes)==216
    for p in roster:
        t,g = p['tag'],p['group']
        keys = templates if g=='dev_template' else inner
        x,ids,Y = get_batch(t,keys)
        F = x['F']
        G,L,ops = b.graph(x),b.features(x,F),mechanics(x)
        for s in seeds:
            stored = [controls.pop((t,key,str(s))) for key in keys]
            arrays = dict(direct=b.prediction(x,G,F,baseline[s],features0=L),
                          hard=predict(x,G,F,hard[s],L[0])[0])
            check_replay(stored,Y,arrays,ops,x,F)
            P,valid,metrics = old.score(x,G,F,Y,bank[s],L[0],ops)
            meta = {k:p[k] for k in ['group','tag','parent','family','scale']}
            peaks,gap = env_and_critical(dict(**meta,seed=s,method='potential'),x,ids,keys,Y,P,envelopes)
            Pi = energies(x,ops,F,Y[0],dict(direct=arrays['direct'][0],hard=arrays['hard'][0],
                                                 potential=P[0]),lr,eps)
            for j,(key,r) in enumerate(zip(keys,stored)):
                assert all(r[k]==v for k,v in meta.items()) and r['force_sha']==b.digest(F[j])
                assert float(r['J_max_all'])==fits[t,key]['J_max_all']
                ok = int(valid[j])
                assert peaks[j]['valid']==ok
                row = {k:r[k] for k in keep}
                row.update(lambda_hard=0.,lambda_potential=lam,valid_potential=ok,common=ok,new_fail=1-ok,
                           reason='' if ok else 'nonfinite prediction, norm or residual')
                row.update({k:v for k,v in r.items() if k.startswith(('direct_','hard_')) and '_minus_' not in k})
                row.update({k:v[j] for k,v in Pi.items() if ok or not k.startswith('potential_')})
                if ok:
                    vals = metrics[j]
                    vals.update({k:v for k,v in peaks[j].items() if k not in meta and k not in ('method','valid','seed','key')})
                    for q,y in zip(Q,Y):
                        assert vals[q+'_near']==int(r['hard_'+q+'_near'])
                        if not vals[q+'_undefined_R2']:
                            vals[q+'_R2'] = 1.-(vals[q+'_abs']/norm(y[j]-y[j].mean()))**2
                            assert int(vals[q+'_R2']>=.99)==vals[q+'_hit99']
                        else:
                            vals[q+'_R2'] = ''
                    for name in ('FE_z','FE_tension','FE_compression'):
                        assert float(r['hard_'+name])==vals[name] and r['hard_'+name+'_id']==str(vals[name+'_id'])
                    vals['gap_all'] = vals['MS']-float(row['J_max_all'])
                    vals['axial_cross_abs_N'] = gap[key]
                    assert vals['gap_all']>=-1e-9 and gap[key]<1e-5
                    row.update({'potential_'+k:v for k,v in vals.items()})
                else:
                    for q in Q:
                        for stat in ('hit2','hit99','joint'):
                            row['potential_'+q+'_'+stat] = 0
                for ref,arm in PAIRS:
                    if not ok and arm=='potential':
                        continue
                    for k in ('E','MS','u','N','R','equil','critical_MAE',*ENERGY):
                        row[f'{ref}_minus_{arm}_{k}'] = float(row[ref+'_'+k])-float(row[arm+'_'+k])
                rows.append(row)
    assert not controls and len(rows)==1980 and len(envelopes)==324
    return rows,envelopes

def annotate_energy(rows,parents,keys,arms,summary,pairs,draws):
    # Same paired sampling units and weights as compare06, with a signed mean
    # for the raw potential. Do not send signed quantities to its error parser.
    a = np.full((len(parents),len(seeds),len(keys),2,len(ENERGY)),np.nan)
    for i,p in enumerate(parents):
        for j,s in enumerate(seeds):
            for l,k in enumerate(keys):
                row = rows[p['tag'],str(s),k]
                if all(int(row['valid_'+arm]) for arm in arms):
                    a[i,j,l] = [[float(row[arm+'_'+m]) for m in ENERGY] for arm in arms]
    layers = []
    for c in sorted({k[0] for k in keys}):
        v = a[:,:,[k[0]==c for k in keys]]
        n = np.isfinite(v).sum(axis=2)
        layers.append(np.divide(np.nansum(v,axis=2),n,out=np.full_like(n,np.nan,dtype=float),where=n>0))
    group_means = np.mean(layers,axis=0)
    estimates = group_means.mean(axis=0)
    estimates = np.concatenate((estimates,estimates.mean(axis=0,keepdims=True)),axis=0)
    if draws is not None:
        changes = (group_means[:,:,0]-group_means[:,:,1])[draws].mean(axis=1)
        interval = np.quantile(np.concatenate((changes,changes.mean(axis=1,keepdims=True)),axis=1),[.025,.975],axis=0)
    order = (*seeds,'mean')
    for item in summary:
        j,m = order.index(item['seed']),cmp.ARMS.index(item['method'])
        for h,name in enumerate(ENERGY):
            item[name] = float(estimates[j,m,h]) if item['estimable'] else ''
            if name.startswith('dPi_') and item['estimable']:
                v = a[:,:,:,m,h]
                tails = np.array([np.quantile(w[np.isfinite(w)],.95) if np.isfinite(w).any() else np.nan
                                  for w in v.transpose(1,0,2)])
                item[name+'_P95'] = tails[j] if j<3 else np.mean(tails)
    for p in pairs:
        j = order.index(p['seed'])
        for h,name in enumerate(ENERGY):
            left,right = estimates[j,:,h]
            p['direct_'+name] = left if p['estimable'] else ''
            p['recovered_'+name] = right if p['estimable'] else ''
            p['delta_'+name] = left-right if p['estimable'] else ''
            p['lo_'+name],p['hi_'+name] = interval[:,j,h] if draws is not None and p['estimable'] else ('','')

def contrasts(rows,roster,ref,cand):
    # 06.1's two method slots are local aliases. Inputs use the pair's actual
    # success intersection; all keys and failures stay on their planned roster.
    lookup = keyed(rows,'tag','seed','key')
    data = {}
    for row in rows:
        key = row['group'],row['tag'],str(row['seed']),row['key']
        cur = {k:row[k] for k in ('parent','family','scale','step')}
        for alias,arm in zip(cmp.ARMS,(ref,cand)):
            cur['valid_'+alias] = int(row['valid_'+arm])
            if cur['valid_'+alias]:
                for name in cmp.METRICS+cmp.COUNTS:
                    cur[alias+'_'+name] = row[arm+'_'+name]
        cur['common'] = cur['valid_direct']*cur['valid_recovered']
        cur['new_fail'] = cur['valid_direct']-cur['common']
        data[key] = cur
    summary,pairs = [],[]
    for group,n in GROUPS.items():
        parents = sorted((p for p in roster if p['group']==group),key=lambda p:(p['family'],p['scale'],p['tag']))
        keys = templates if group=='dev_template' else inner
        assert len(parents)*len(keys)==n
        vals,counts,valid = cmp._block(data,parents,group,keys)
        splits = [('all',list(range(len(parents))),list(range(len(keys))))]
        if keys==inner:
            for typ in ('S','W'):
                splits.append((typ,splits[0][1],[j for j,k in enumerate(keys) if k.startswith(typ)]))
        for field in ('family','scale'):
            for value in sorted({p[field] for p in parents}):
                ids = [i for i,p in enumerate(parents) if p[field]==value]
                splits.append((value,ids,splits[0][2]))
        for label,ids,ix in splits:
            subset,loads = [parents[i] for i in ids],[keys[j] for j in ix]
            draws = cmp._draws(subset)
            block = valid[ids][:,:,ix]
            c = counts[ids][:,:,ix]
            s,p = cmp._summary(vals[ids][:,:,ix],c,block,draws,group,label,[k[0] for k in loads])
            annotate_energy(lookup,subset,loads,(ref,cand),s,p,draws)
            for r in s:
                m=cmp.ARMS.index(r['method'])
                r['method']=(ref,cand)[m]
                seed_ix=slice(None) if r['seed']=='mean' else seeds.index(r['seed'])
                for stat in ('hit2','hit99','joint'):
                    ids_stat = [cmp.COUNTS.index(q+'_'+stat) for q in Q]
                    hits = c[:,seed_ix,:,m,:][...,ids_stat].all(axis=-1)
                    r['all_'+stat] = int(hits.sum())
                del r['direct_valid'],r['recovered_valid'],r['direct_fail_only'],r['both_failed']
                summary.append(r)
            pairs.extend(p)
    assert not data
    dec = cmp._decision(pairs)
    dec.update(diagnostic_only=False,endpoint=f'S1-S3 ID_inner E, {ref} minus {cand}, fixed 20000',
               coverage={g:old.rename_slots(v,ref,cand) for g,v in dec['coverage'].items()})
    delta = [dict(reference=ref,candidate=cand,**old.rename_slots(r,'baseline','candidate')) for r in pairs]
    return summary,delta,dec

def summary_tables(rows,roster):
    # Direct and hard were jointly complete in 06.1B. Select each of their
    # comparisons with potential for the common three-arm descriptive table.
    by_method = {}
    changes,decisions = [],{}
    for ref,cand in PAIRS:
        tab,delta,D = contrasts(rows,roster,ref,cand)
        decisions[cand+'_vs_'+ref] = D
        changes.extend(delta)
        if cand=='hard':
            prior_D = js(HB/'evaluation/D.json')
            assert D['D']==prior_D['D'] and D['conditions']==prior_D['conditions']
            for k in ('median_gain','delta_pp','ci_low_pp','ci_high_pp'):
                assert abs(prior_D[k]-D[k])<TOL
        else:
            for arm in (ref,cand):
                entries = [r for r in tab if r['method']==arm]
                if arm in by_method:
                    assert by_method[arm]==entries
                by_method[arm]=entries
    summary = [r for arm in METHODS for r in by_method[arm]]
    base = keyed(read(HB/'evaluation/summary.csv'),'group','subset','seed','method')
    for r in summary:
        if r['method']!='potential' and r['common']==r['planned']:
            hist=base[r['group'],r['subset'],str(r['seed']),r['method']]
            for k in cmp.EFFECTS:
                assert abs(float(hist[k])-float(r[k]))<TOL
    return summary,changes,decisions

def complete_env(rows):
    # Use the existing three-method envelope logic with a temporary local
    # name for the new arm. Restore the trial label on both outputs.
    for r in rows:
        if r['method']=='potential':r['method']='recovered'
    out=old.complete_env(rows)
    for r in rows+out:
        if r['method']=='recovered':r['method']='potential'
    return out

def trained():
    selection=js(HERE/'selection.json')
    lam=float(selection['selected'])
    assert lam in (.001,.01,.1)
    bank,hashes={},{}
    for s in seeds:
        stem=HERE/'runs'/f'energy_{s}'
        info=js(stem.with_suffix('.json'))
        assert float(info['lambda_value'])==lam and int(info['steps'])==20000
        p=stem.with_suffix('.npz')
        assert info['weights_sha']==sha(p)
        with np.load(p,allow_pickle=False) as z:
            assert int(z['step'])==20000 and all(z[f'w{i}'].shape[0]==200 for i in WIDS)
            bank[s]=[z[f'w{i}'][199] for i in WIDS]
            assert all(w.dtype==np.float64 and np.isfinite(w).all() for w in bank[s])
        hashes[s]=sha(p)
    return bank,hashes,lam

def validation(scores):
    check={}
    tab=keyed(scores,'group','subset','seed','method')
    for s in seeds:
        log=read(HERE/'runs'/f'energy_{s}.csv')
        assert [int(v['step']) for v in log]==list(range(100,20001,100))
        assert all(int(v['valid'])==612 for v in log)
        assert all(abs(.5*(float(v['template'])+float(v['primary']))-float(v['selection']))<TOL for v in log)
        t,p=[tab[g,'all',s,'potential'] for g in ('dev_template','ID_inner')]
        n=t['valid']+p['valid']
        check[s]=dict(valid=n,planned=612)
        if n==612:
            v=dict(template=t['E'],primary=p['E'],selection=.5*(t['E']+p['E']))
            err=max(abs(v[k]-float(log[-1][k])) for k in v)
            assert err<TOL
            check[s].update(v,log_max_abs=err)
    return check

def main():
    plan=js(HERE/'plan.json')
    lr,eps=plan['Lr_m'],plan['floor_J']
    assert (lr,eps)==(45.,1.e-12)
    assert plan['manifest_B']==sha(ROOT/'manifest_B.csv') and not plan['balance_penalty']
    assert plan['distribution']=='S' and plan['formal_steps']==20000
    bank,hashes,lam=trained()
    rows,env=evaluate(*prior(),bank,lam,lr,eps)
    summary,changes,D=summary_tables(rows,read('roster.csv'))
    logs=validation(summary)
    env_summary=complete_env(env)
    table(OUT/'physics_pairs.csv',rows)
    table(OUT/'summary.csv',summary)
    table(OUT/'paired_changes.csv',changes)
    table(OUT/'envelopes.csv',env)
    table(OUT/'envelope_summary.csv',env_summary)
    dump(OUT/'D.json',D)
    common=[r for r in rows if r['common']]
    cols=['potential_'+k for k in ('u_explicit_rel','N_explicit_rel','R_explicit_rel','free_cross',
             'endpoint_cross','endpoint_N','endpoint_R','constitutive','reaction','axial_cross_abs_N')]
    cols.extend(arm+'_Pi_identity_rel' for arm in METHODS)
    receipt=dict(scope='06.2',distribution='S',state='H',slots='H+',lambda_value=lam,step=20000,index0=199,
        weights=hashes,previous=sha(ROOT/'physics_pairs.csv'),selection=sha(HERE/'selection.json'),
        scores_sha=sha(OUT/'physics_pairs.csv'),validation=logs,
        denominator='max(||Ff||^2 Lr / mean(EA), Pi_floor_J)',Lr_m=lr,Pi_floor_J=eps,
        FE='-0.5 Ff dot u_FE, checked vs signed Pi(u_FE)',dPi_ratio_FE_floor_J=1.e-20,
        direction='reference minus candidate',interval='2000 paired parents within family x scale, seed 6101',
        coverage={g:dict(planned=n*3,common=sum(r['group']==g for r in common),
                  new_fail=sum(r['new_fail'] for r in rows if r['group']==g)) for g,n in GROUPS.items()},
        failures=[{k:r[k] for k in ('tag','seed','key','reason')} for r in rows if not r['common']],
        maxima={k:max(r[k] for r in common) for k in cols} if common else {},
        minimum_joint_gap=min((r['potential_gap_all'] for r in common),default=None))
    dump(OUT/'checked.json',receipt)
    print(receipt['coverage'],receipt['minimum_joint_gap'])
    for name,d in D.items():print(name,d['D'],d['failed'])
    for r in summary:
        if r['seed']=='mean' and r['subset']=='all':
            print(r['group'],r['method'],[(k,r[k]) for k in ('E','N','equil','E_parent95','dPi_ratio_FE')])

if __name__=='__main__':main()

