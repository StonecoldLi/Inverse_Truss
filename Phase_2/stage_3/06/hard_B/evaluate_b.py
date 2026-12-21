"""06.1B. One fixed-step comparison on 660 development keys. No parameter updates.

The two controls come from A's aligned, verified outputs. For each seed and
structure we run only the hard predictor. Numeric checks use explicit gates,
an independently ordered endpoint operator, and A's three joint loss bounds.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from base06 import (b, np, norm, read, js, keyed, sha, table, dump, ROOT, ST,
                    seeds, Q, floors, inner, templates)
import compare06 as cmp
from operators06 import get_batch, mechanics, metrics, diff
from engineering06 import collect

OUT = HERE/'evaluation'
PAIRS = ROOT/'physics_pairs.csv'
GROUPS = dict(ID_inner=72, large_inner=48, dev_template=540)
METHODS = ('direct','recovered','hard')
BASES = METHODS[:2]
MODEL_IDS = (0,1,2,5,6)
TOL = 1e-10

def prior():
    archive = keyed(read('manifest_A.csv'),'path')
    for name in ('audit_A.json','recovery_checks.csv','roster.csv','envelopes.csv',
                 'representation.csv','independent.csv','compare06.py','operators06.py','engineering06.py',
                 'base06.py','plan.json','baseline.csv','compare_summary.csv'):
        assert sha(ROOT/name) == archive[name,]['sha256'], name
    a = js('audit_A.json')
    assert a['eligible_B'] and a['implementation_verified'] and a['failed']==0
    assert max(a['checks'][k] for k in ('space_max','FE_N','FE_R','FE_free')) < TOL
    plan = js('plan.json')
    assert all(sha(ROOT/f)==v for f,v in plan['input_sha'].items())
    roster = [r for r in read('roster.csv') if r['group'] in GROUPS]
    for g,n in GROUPS.items():
        p = [r for r in roster if r['group']==g]
        tags = set(b.dv)-set(b.sel) if g=='large_inner' else set(b.sel)
        assert {r['tag'] for r in p} == tags and len(p)==len({r['parent'] for r in p})
        assert sum(int(r['count']) for r in p)==n
    source = keyed((r for r in read('recovery_checks.csv') if r['group'] in GROUPS),'tag','key','seed')
    fits = keyed((r for r in read('representation.csv') if r['group'] in GROUPS),'tag','key')
    other = keyed((r for r in read('independent.csv') if r['group'] in GROUPS),'tag','key')
    assert len(source)==1980 and len(fits)==660 and set(other)==set(fits)
    for k,r in fits.items():
        vals = [float(r['J_'+q]) for q in ('sq10','sq12','sq14','alt_sq10','alt_sq12','alt_sq14','bal_sq12')]
        vals.append(float(other[k]['J_gelsy_sq']))
        assert np.ptp(vals)<1e-9 and r['J_reliable']=='1'
        r['J_max_all'] = max(vals)
    # The A controls are complete. Thus both pairwise common sets are exactly
    # the same as the three-way intersection, even if a hard prediction fails.
    assert all(r['common']==r['valid_direct']==r['valid_recovered']=='1'
               and r['step']=='20000' and float(r['dev_score_diff'])<TOL for r in source.values())
    return roster, source, fits

def weights():
    result, hashes = {}, {}
    gate = js(HERE/'gate_b.json')
    plan = js(HERE/'plan_b.json')
    assert gate['passed'] and all(sha(HERE/k)==v for k,v in gate['sha256'].items())
    assert plan['A_manifest']==sha(ROOT/'manifest_A.csv')
    assert (plan['distribution'],plan['lambda_'],plan['ntrain'],plan['slots'],plan['steps'])==('S',0,130,6500,20000)
    for s in seeds:
        p = HERE/'runs'/f'hard_{s}.npz'
        with np.load(p,allow_pickle=False) as z:
            assert int(z['step'])==20000
            assert all(z[f'w{i}'].shape[0]==200 for i in MODEL_IDS)
            W = [z[f'w{i}'][199].copy() for i in MODEL_IDS]
            assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in W)
        result[s] = W
        hashes[s] = sha(p)
    return result,hashes

def score(x,G,F,Y,W,L,ops):
    from hard06 import predict
    P,res = predict(x,G,F,W,L)
    assert len(P)==3 and all(u.shape==y.shape for u,y in zip(P,Y))
    assert res.shape==Y[0].shape
    k,An,Kcf,Kff = ops
    f,c = x['free'],x['fixed']
    valid = np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in [*P,res]])
    valid &= np.logical_and.reduce([np.isfinite(norm(v,axis=1)) for v in [*P,res]])
    if not valid.all():
        P = [np.where(valid[:,None],v,np.nan) for v in P]
    if not valid.any():
        return P,valid,{}
    # Direct evaluation of the actual forward path, independently using
    # explicit layer gates rather than the factored local gain.
    mask = valid
    g = G['g']
    h = b.o.encode(W,b.o.code(G,F[mask]),g)[0]
    gates = 1+.5*np.tanh(g@W[3]).reshape(4,16)
    local = b.features(x,F[mask],gates=gates)[0]
    u = (h@W[2])@G['U'].T + local@W[4]
    FF = F[mask]
    ref = [v[mask] for v in Y]
    output = [v[mask] for v in P]
    exp = [u, (An@u.T).T, (Kcf@u.T).T-FF[:,c]]
    # Check equilibrium via Kff and the endpoint force path. Do not confuse
    # exact compatibility of N/R with small equilibrium residual.
    free = (Kff@output[0].T).T-FF[:,f]
    alt,independent = b.o.recover(x,k,FF,output[0])
    scale = np.maximum(norm(FF[:,f],axis=1),1.e-12)
    d = np.maximum(norm(free,axis=1),scale)
    checks = {q+'_explicit_rel':diff(a,v,eps) for q,a,v,eps in zip(Q,exp,output,floors)}
    checks.update(free_cross=norm(free-res[mask],axis=1)/d,
                  endpoint_cross=norm(free-independent,axis=1)/d,
                  endpoint_N=diff(alt[1],output[1],floors[1]),
                  endpoint_R=diff(alt[2],output[2],floors[2]))
    assert all(np.isfinite(v).all() and v.max()<TOL for v in checks.values()), {k:v.max() for k,v in checks.items()}
    a = metrics(ref,output)
    a.update(equil=norm(free,axis=1)/scale,
             constitutive=diff(output[1],(An@output[0].T).T,floors[1]),
             reaction=diff(output[2],(Kcf@output[0].T).T-FF[:,c],floors[2]))
    assert all(np.isfinite(v).all() for v in a.values())
    assert max(a['constitutive'].max(),a['reaction'].max()) < TOL
    return P,valid,{i:{k:v[j] for k,v in {**a,**checks}.items()} for j,i in enumerate(np.flatnonzero(mask))}

def record(row,source,fit,measures,peak,physics):
    t,key,s = row['tag'], row['key'], row['seed']
    old = source.pop((t,key,str(s)))
    assert all(row[k]==old[k]==fit[k] for k in ('group','tag','parent','family','scale','key'))
    ok = int(peak['valid'])
    row.update(step=20000,index0=199,distribution='S',slots='H+',state='H',lambda_value=0,
               valid_direct=1,valid_recovered=1,valid_hard=ok,common=ok,new_fail=1-ok,
               reason='' if ok else 'nonfinite prediction, norm or residual',
               Fc_norm=fit['Fc_norm'],shifted_R_norm=fit['shifted_R_norm'])
    for q in Q:
        row[q+'_norm'] = fit[q+'_norm']
        row[q+'_den'] = fit[q+'_den']
    row.update({k:v for k,v in old.items() if k.startswith(('direct_','recovered_'))})
    row.update({'hard_'+k:v for k,v in peak.items() if k not in row and k not in ('method','valid')})
    row.update({'hard_'+k:v for k,v in measures.items()})
    if ok:
        for q in Q:
            assert int(row['hard_'+q+'_near'])==int(fit[q+'_near'])
        for suffix in ('z','tension','compression'):
            k = 'FE_'+suffix
            assert row['hard_'+k]==float(old['direct_'+k]) and str(row['hard_'+k+'_id'])==old['direct_'+k+'_id']
        row['hard_axial_cross_abs_N'] = physics
        assert physics<1.e-5
        for ref in BASES:
            for q in ('E','MS','u','N','R','equil','critical_MAE'):
                row[ref+'_minus_hard_'+q] = float(old[ref+'_'+q])-row['hard_'+q]
        row['J_max_all'] = fit['J_max_all']
        row['hard_gap_all'] = measures['MS']-float(fit['J_max_all'])
        assert row['hard_gap_all']>=-1e-9, (t,key,s)
        for cutoff in (10,12,14):
            k = f'J_sq{cutoff}'
            row[k] = fit[k]
            row['hard_gap'+str(cutoff)] = measures['MS']-float(fit[k])
            assert row['hard_gap'+str(cutoff)]>=-1e-9, (t,key,s,cutoff)
    else:
        for q in Q:
            for suffix in ('hit2','hit99','joint'):
                row['hard_'+q+'_'+suffix]=0
    return row

def evaluate(roster,source,fits,bank):
    rows = []
    loads = keyed(read(ST/'02/loads.csv'),'tag','key')
    envelopes = [r for r in read('envelopes.csv') if r['group']=='dev_template']
    assert len(envelopes)==216
    for r in roster:
        t,g = r['tag'],r['group']
        assert t in b.dv
        keys = templates if g=='dev_template' else inner
        x,ids,Y = get_batch(t,keys)
        F = x['F']
        for j,key in enumerate(keys):
            load = loads[t,key]
            assert load['parent']==r['parent'] and load['state']=='H' and load['sha256']==b.digest(F[j])
            for q,y in zip(Q,Y):
                assert np.isclose(norm(y[j]),float(fits[t,key][q+'_norm']),rtol=1e-12,atol=1e-15)
            assert np.isclose(norm(F[j,x['fixed']]),float(fits[t,key]['Fc_norm']),rtol=1e-12,atol=1e-15)
        G,L,ops = b.graph(x),b.features(x,F)[0],mechanics(x)
        meta = {k:r[k] for k in ('group','tag','parent','family','scale')}
        for s in seeds:
            P,valid,measures = score(x,G,F,Y,bank[s],L,ops)
            label = dict(**meta,seed=s,method='hard')
            peaks,env,crit = collect(x,ids,keys,Y,P,label)
            stem = OUT/'fields'/g/t
            table(stem/f'{s}_hard_critical.csv.gz',crit)
            mech = {key:0. for key in keys}
            for a in crit:
                if a['valid']:
                    er = abs(a['signed_error_N']-a['projected_error_N'])
                    mech[a['key']] = max(mech[a['key']],er)
            if env:
                table(stem/f'{s}_hard_env.csv.gz',env)
                for sign in ('tension','compression'):
                    active = [a for a in env if a['sign']==sign and a['eligible']]
                    assert active
                    all_ok = bool(valid.all())
                    hits = sum(a['control_hit'] for a in active)
                    envelopes.append(dict(**label,sign=sign,bars=len(env)//2,eligible=len(active),
                        MAE_N=np.mean([a['abs_error_N'] for a in active]) if all_ok else '',
                        control_hits=hits,control_rate=hits/len(active),tied=sum(a['ties']>1 for a in active)))
            for j,key in enumerate(keys):
                assert int(valid[j])==peaks[j]['valid']
                info = dict(**meta,key=key,seed=s,force_sha=loads[t,key]['sha256'])
                rec = record(info,source,fits[t,key],measures.get(j,{}),peaks[j],mech[key])
                for q,y in zip(Q,Y):
                    centered = norm(y[j]-y[j].mean())
                    for arm in METHODS:
                        if not int(rec['valid_'+arm]):
                            continue
                        p = arm+'_'+q
                        undefined = not(centered>0 and np.ptp(y[j])>0)
                        assert int(rec[p+'_undefined_R2'])==int(undefined)
                        r2 = '' if undefined else 1-(float(rec[p+'_abs'])/centered)**2
                        assert int(rec[p+'_hit99'])==int(not undefined and r2>=.99)
                        rec[p+'_R2'] = r2
                rows.append(rec)
    assert not source and len(rows)==1980 and len(envelopes)==324
    return rows,envelopes

def paired_input(rows,reference):
    # compare06's two-arm implementation is reused without changing any A
    # globals or files. Its first and second slots temporarily hold the
    # requested reference and the hard candidate respectively.
    data = {}
    for a in rows:
        k = (a['group'],a['tag'],str(a['seed']),a['key'])
        assert k not in data
        z = {f:a[f] for f in ('parent','family','scale','step','common','new_fail')}
        for slot,arm in zip(cmp.ARMS,(reference,'hard')):
            z['valid_'+slot] = a['valid_'+arm]
            if int(a['valid_'+arm]):
                for m in cmp.METRICS+cmp.COUNTS:
                    z[slot+'_'+m] = a[arm+'_'+m]
        data[k] = z
    return data

def rename_slots(values,first='baseline',second='hard'):
    return {(first+k[6:] if k.startswith('direct_') else second+k[9:] if k.startswith('recovered_') else k):v
            for k,v in values.items()}

def contrasts(rows,roster,reference):
    data = paired_input(rows,reference)
    summary,pairs = [],[]
    for group,n in GROUPS.items():
        parents = sorted((p for p in roster if p['group']==group),key=lambda p:(p['family'],p['scale'],p['tag']))
        keys = templates if group=='dev_template' else inner
        assert len(parents)*len(keys)==n
        vals,counts,valid = cmp._block(data,parents,group,keys)
        # Allocate the resamples after sorting parents, identically for both
        # reference comparisons. Never resample individual loads or seeds.
        splits = [('all',list(range(len(parents))),list(range(len(keys))))]
        if keys==inner:
            for typ in ('S','W'):
                splits.append((typ,splits[0][1],[j for j,k in enumerate(keys) if k.startswith(typ)]))
        for field in ('family','scale'):
            for v in sorted(set(p[field] for p in parents)):
                ids = [i for i,p in enumerate(parents) if p[field]==v]
                splits.append((v,ids,splits[0][2]))
        for label,ids,ix in splits:
            draws = cmp._draws([parents[i] for i in ids])
            a,p = cmp._summary(vals[ids][:,:,ix], counts[ids][:,:,ix],valid[ids][:,:,ix],draws,group,label,
                              [keys[j][0] for j in ix])
            for r in a:
                if r['method']=='direct':
                    r['method']=reference
                else:
                    r['method']='hard'
                del r['direct_valid'],r['recovered_valid'],r['direct_fail_only'],r['both_failed']
                tags,keys0 = {parents[i]['tag'] for i in ids},{keys[j] for j in ix}
                take = [x for x in rows if x['group']==group and x['tag'] in tags
                        and x['key'] in keys0 and str(r['seed']) in ('mean',str(x['seed']))]
                assert len(take)==r['planned']
                for stat in ('hit2','hit99','joint'):
                    r['all_'+stat] = sum(all(int(x[r['method']+'_'+q+'_'+stat]) for q in Q) for x in take)
                summary.append(r)
            pairs.extend(p)
    assert not data
    # Only direct vs hard decides D. The other pair is descriptive.
    decision = cmp._decision(pairs) if reference=='direct' else None
    if decision:
        decision.update(diagnostic_only=False,endpoint='S1-S3 ID_inner E, direct minus hard lambda=0 fixed 20000',
                        coverage={k:rename_slots(v,'direct') for k,v in decision['coverage'].items()})
    delta = [dict(reference=reference,candidate='hard',**rename_slots(r)) for r in pairs]
    return summary,delta,decision

def summary_tables(rows,roster):
    tab,pairs,D = contrasts(rows,roster,'direct')
    other,changes,_ = contrasts(rows,roster,'recovered')
    assert [r for r in tab if r['method']=='hard']==[r for r in other if r['method']=='hard']
    tab.extend(r for r in other if r['method']=='recovered')
    pairs.extend(changes)
    a0 = keyed(read('compare_summary.csv'),'group','subset','seed','method')
    for r in tab:
        if r['method'] in BASES and r['subset'] in ('all','S','W') and r['common']==r['planned']:
            prev=a0[r['group'],r['subset'],str(r['seed']),r['method']]
            for k in cmp.EFFECTS:
                assert abs(float(prev[k])-r[k]) < TOL
    by_key = keyed(tab,'group','subset','seed','method')
    D['fixed_validation'] = {}
    for s in seeds:
        temp,main = [by_key[g,'all',s,'hard'] for g in ('dev_template','ID_inner')]
        count = temp['valid']+main['valid']
        D['fixed_validation'][s] = dict(valid=count,required=612,template=temp['E'],primary=main['E'],
                            selection=.5*(temp['E']+main['E']) if count==612 else None)
    return tab,pairs,D

def complete_env(env):
    # Entire fixed 30-key envelope is unavailable on a failed combination.
    # Retain all eligible members on the planned denominator for control hits.
    for a in env:
        a['seed'] = int(a['seed'])
    by_member_set = keyed(env,'tag','seed','method','sign')
    for a in env:
        group = [by_member_set[a['tag'],a['seed'],m,a['sign']] for m in METHODS]
        assert len({int(r['eligible']) for r in group})==len({int(r['tied']) for r in group})==1
        a['common']=int(all(r['MAE_N']!='' for r in group))
    out = []
    for m in METHODS:
        for sign in ('tension','compression'):
            for s in (*seeds,'mean'):
                take = [a for a in env if a['method']==m and a['sign']==sign and (s=='mean' or int(a['seed'])==s)]
                p = [r for r in take if r['common']]
                assert len(take)==(54 if s=='mean' else 18)
                out.append(dict(method=m,sign=sign,seed=s,planned_graph_seeds=len(take),common=len(p),
                                eligible=sum(int(r['eligible']) for r in take),
                                hits=sum(int(r['control_hits']) for r in take),
                                paired_MAE_N=np.mean([float(r['MAE_N']) for r in p]) if p else '',
                                paired_control_rate=np.mean([float(r['control_rate']) for r in p]) if p else ''))
    return out

def log_check(decision):
    for s in seeds:
        log = read(HERE/'runs'/f'hard_{s}.csv')
        assert [int(a['step']) for a in log]==list(range(100,20001,100))
        assert all(int(r['valid'])==612 and np.isfinite(float(r['loss'])) for r in log)
        assert all(abs(.5*(float(r['template'])+float(r['primary']))-float(r['selection']))<TOL for r in log)
        end = decision['fixed_validation'][s]
        if end['valid']==612:
            err = max(abs(end[k]-float(log[-1][k])) for k in ('template','primary','selection'))
            assert err<TOL,(s,err)
            end['log_max_abs']=err

def receipt(rows,hashes):
    valid = [r for r in rows if int(r['common'])]
    counts = {g:dict(planned=n*3,common=sum(r['group']==g for r in valid),
                     new_fail=sum(int(r['new_fail']) for r in rows if r['group']==g)) for g,n in GROUPS.items()}
    assert sum(v['planned'] for v in counts.values())==len(rows)==1980
    failures = [{k:r[k] for k in ('tag','seed','key','reason')} for r in rows if not int(r['common'])]
    lo = min(float(r['hard_gap_all']) for r in valid) if valid else None
    fields = ('u_explicit_rel','N_explicit_rel','R_explicit_rel','free_cross','endpoint_cross',
              'endpoint_N','endpoint_R','constitutive','reaction','axial_cross_abs_N')
    return dict(task='06.1B',arm='B11 S H+ lambda=0',step=20000,index0=199,weights=hashes,
                controls_sha=sha(ROOT/'recovery_checks.csv'),lower_bounds_sha=sha(ROOT/'representation.csv'),
                paired_sha=sha(PAIRS),coverage=counts,failures=failures,minimum_joint_gap=lo,
                maxima={k:max(float(r['hard_'+k]) for r in valid) for k in fields} if valid else {},
                direction='reference minus hard',interval='2,000 paired parent resamples within family and size, seed 6101, seeds fixed')

def main():
    roster,prior_scores,fits = prior()
    bank,hashes = weights()
    rows,env = evaluate(roster,prior_scores,fits,bank)
    scores,changes,decision = summary_tables(rows,roster)
    log_check(decision)
    env_scores = complete_env(env)
    table(PAIRS,rows)
    table(OUT/'summary.csv',scores)
    table(OUT/'paired_changes.csv',changes)
    table(OUT/'envelopes.csv',env)
    table(OUT/'envelope_summary.csv',env_scores)
    dump(OUT/'D.json',decision)
    audit = receipt(rows,hashes)
    dump(OUT/'checked.json',audit)
    print(audit['coverage'], 'minimum joint gap',audit['minimum_joint_gap'])
    print('D',decision['D'],decision['failed'])
    for r in scores:
        if r['subset']=='all' and r['seed']=='mean':
            print(r['group'],r['method'],*[(k,r[k]) for k in ('E','MS','N','equil','E_parent95')])

if __name__=='__main__':
    main()

