"""04.2 paired S-minus-M summaries, using original 03 definitions and resampling."""
from collections import Counter
from scale_eval import (HERE,R,S,np,Q,o,MODES,ARMS,seeds,dv,sel,evalkeys,groups,meta,
                        resample,product,rows,table,dump,SPEC)

CORE = ['E','u','N','R']
OTHER = ['equil','constitutive','reaction','critical_mean_signed','critical_MAE','critical_max_abs']
PEAKS = ['z','tension','compression']
SIGN = ('tension','compression')
ENV = ['eligible','control_hits','ties','MAE','bars']
COUNTS = ['near','hit2','hit99','joint','undefined_R2']
COL = CORE+OTHER+[k+'_peak_MAE' for k in PEAKS]+[q+'_'+k for q in Q for k in ['RMSE',*COUNTS]]
LARGE = [t for t in dv if t not in sel]
COUNT = [i for i,c in enumerate(COL) if any(c.endswith('_'+s) for s in COUNTS)]


def gather(records):
    # mode, parent, seed, arm, load. Missing and explicitly failed rows stay distinct.
    size = (2,len(dv),len(seeds),2,len(evalkeys))
    seen = np.zeros(size,bool)
    ok = np.zeros_like(seen)
    X = np.full((*size,len(COL)),np.nan)
    env = np.full((*size[:-1],2,len(ENV)),np.nan)
    reasons = {}
    for a,root in enumerate((R,HERE)):
        arm = ARMS[a]
        label = ('B11','M')[a]
        def pos(r):
            mode,t,seed = r['mode'],r['tag'],int(r['seed'])
            assert int(r['step'])==records[arm,seed][mode]
            assert all(r[k]==v for k,v in meta(t).items())
            return MODES.index(mode),dv.index(t),seeds.index(seed),a
        for t in dv:
            p = root/'scores'/(t+'.csv')
            for r in rows(p) if p.exists() else []:
                if r['arm']!=label or r['mode'] not in MODES:
                    continue
                key = r['key']
                assert t==r['tag'] and all(r[c]==SPEC[key][c] for c in ('group','kind','side'))
                loc = (*pos(r),evalkeys.index(key))
                assert not seen[loc],loc
                seen[loc] = True
                if r['valid']!='1':
                    reasons[loc] = r.get('reason') or 'failed'
                    continue
                for q,floor in zip(Q,o.FLOOR):
                    d = float(r[q+'_norm'])
                    near = d<=floor
                    h2 = int(not near and float(r[q])<=.02)
                    h99 = int(bool(r[q+'_R2']) and float(r[q+'_R2'])>=.99)
                    assert [int(r[q+'_'+k]) for k in COUNTS[:4]]==[near,h2,h99,h2*h99]
                    r[q+'_undefined_R2'] = int(not r[q+'_R2'])
                for k in PEAKS:
                    r[k+'_peak_MAE'] = abs(float(r['pred_'+k])-float(r['FE_'+k]))
                X[loc] = [float(r[c]) for c in COL]
                if not np.isfinite(X[loc]).all():
                    reasons[loc] = 'nonfinite_score'
                    continue
                assert abs(X[loc][0]-X[loc][1:4].mean())<1e-12
                ok[loc] = True
        p = root/'envelopes.csv'
        for r in rows(p) if p.exists() else []:
            if r['arm']==label and r['mode'] in MODES:
                loc = (*pos(r),SIGN.index(r['sign']))
                assert np.isnan(env[loc]).all()
                env[loc] = [float(r[c]) if r[c] else np.nan for c in ENV]
    joint = ok.all(axis=3)
    bad = []
    for loc in map(tuple,np.argwhere(~ok)):
        m,t,s,a,k = loc
        bad.append(dict(mode=MODES[m],tag=dv[t],seed=seeds[s],arm=ARMS[a],key=evalkeys[k],
                        step=records[ARMS[a],seeds[s]][MODES[m]],present=int(seen[loc]),
                        reason=reasons.get(loc,'missing_row'),new_vs_S=int(a and ok[m,t,s,0,k])))
    coverage = []
    paired = []
    for m,mode in enumerate(MODES):
        for part,sl in [('evaluation',slice(0,50)),('aux',slice(50,54))]:
            valid = ok[m,...,sl]
            coverage.append(dict(mode=mode,part=part,planned_per_arm=joint[m,...,sl].size,
                valid_S=valid[:,:,0].sum(),valid_M=valid[:,:,1].sum(),common=joint[m,...,sl].sum(),
                new_fail=(valid[:,:,0]&~valid[:,:,1]).sum(),missing=(~seen[m,...,sl]).sum()))
        for t,s,k in np.ndindex(joint[m].shape):
            v = ok[m,t,s,:,k]
            r = dict(mode=mode,tag=dv[t],seed=seeds[s],key=evalkeys[k],group=SPEC[evalkeys[k]]['group'],
                     S_step=records['S',seeds[s]][mode],M_step=records['M',seeds[s]][mode],
                     S_valid=int(v[0]),M_valid=int(v[1]),common=int(v.all()),new_fail=int(v[0] and not v[1]))
            if v.all():
                for j,q in enumerate(CORE+OTHER):
                    u,w = X[m,t,s,:,k,j]
                    r['S_'+q],r['M_'+q],r['delta_'+q] = u,w,u-w
            paired.append(r)
    dump(HERE/'score_coverage.json',dict(coverage=coverage,failures=bad))
    table(HERE/'same_key.csv',paired)
    if bad:
        # Do not reweight the surviving parents or substitute another checkpoint.
        raise ValueError('Incomplete intersection. Inspect score_coverage.json and same_key.csv before D.')
    assert np.isfinite(env).all() and np.all(env[...,0]>0)
    assert np.array_equal(env[:,:,:,0,:,[0,2,4]],env[:,:,:,1,:,[0,2,4]])
    return X,env,ok


def grid_scopes():
    roster = rows(HERE/'scale_split.csv')
    exp = rows(HERE/'exposure.csv')
    devrows = {r['seat_id']:r for r in rows(S/'00/split_plan.csv')
               if r['kind']=='parent' and r['role'] in ('select18','diagnose12')}
    assert set(devrows)==set(dv) and len({r['parent'] for r in devrows.values()})==30
    # Exposure is based on actual slots in each seed, across all families with ordered (m,n).
    for a,s in product(ARMS,seeds):
        actual = {r[a+'_tag'] for r in exp if int(r['seed'])==s and int(r['count'])>0}
        assert actual=={r[a+'_tag'] for r in roster} and len(actual)==130
    info = {}
    for t in dv:
        r = devrows[t]
        row = dict(**meta(t),parent=r['parent'],m=r['m'],n=r['n'])
        for a in ARMS:
            matched = [v for v in roster if all(r[k]==v[a+'_'+k] for k in ('m','n'))]
            row[a+'_grid'] = int(bool(matched))
            row[a+'_grid_count'] = len(matched)
            row[a+'_same_family_count'] = sum(v[a+'_family']==r['family'] for v in matched)
        info[t] = row
    table(HERE/'dev_grid.csv',info.values())
    scopes = dict(large=LARGE,ID=sel,all=dv)
    for scale in ('S1','S2','S3','S4','S5'):
        scopes[scale] = [t for t in dv if info[t]['scale']==scale]
    for f in ('F1','C1','C2'):
        for name in ['all','ID','large','S1','S2','S3','S4','S5']:
            scopes[name+'_'+f] = [t for t in scopes[name] if info[t]['family']==f]
    for i,j in product((0,1),repeat=2):
        tags = [t for t in dv if (info[t]['S_grid'],info[t]['M_grid'])==(i,j)]
        if tags:
            scopes[f'grid_S{i}_M{j}'] = tags
    return scopes,info


def measure(block,env,template):
    # [parents,seeds,arms,keys,fields]. All 03 load subgroups have equal class counts.
    per_parent = block.mean(axis=3)
    avg = per_parent.mean(axis=0)
    avg[:,:,COUNT] = block.sum(axis=(0,3))[:,:,COUNT]
    vals = {q:avg[:,:,i] for i,q in enumerate(COL)}
    for suffix,cube in [('median',np.median(block[...,:4],axis=(0,3))),
                        ('P95',np.quantile(block[...,:4],.95,axis=(0,3))),
                        ('parent95',np.quantile(per_parent[...,:4],.95,axis=0))]:
        for j,q in enumerate(CORE):
            vals[q+'_'+suffix] = cube[:,:,j]
    counts = {COL[i] for i in COUNT}
    if template:
        for i,sign in enumerate(SIGN):
            x = env[:,:,:,i,:]
            vals[sign+'_MAE'] = x[...,3].mean(0)
            vals[sign+'_ctrl_rate'] = (x[...,1]/x[...,0]).mean(0)
            for j in (0,1,2,4):
                k = sign+'_'+ENV[j]
                counts.add(k)
                vals[k] = x[...,j].sum(0)
    return vals,counts,per_parent


def build_tables(X,env,ok):
    scopes,info = grid_scopes()
    pairs,parents = [],[]
    for name,tags in scopes.items():
        cells = Counter(tuple(t.split('_')[1:3]) for t in tags)
        if min(cells.values())<2:
            continue  # raw parent rows retained below, no intervals on underfilled cells
        idx = [dv.index(t) for t in tags]
        boot = resample(tags)
        assert boot.shape==(2000,len(tags))
        for m,mode in enumerate(MODES):
            Z = X[m,idx]
            for group,keys in groups.items():
                block = Z[:,:,:,list(keys),:]
                valid = ok[m,idx][:,:,:,list(keys)]
                common = valid.all(axis=2)
                assert common.all()  # gather() stops before inference on incomplete coverage
                vals,counts,p = measure(block,env[m,idx],group=='template')
                fields = CORE+OTHER[:5]
                if name=='all':
                    for i,t in enumerate(tags):
                        for j,s in enumerate(seeds):
                            row = dict(**info[t],mode=mode,group=group,seed=s,common=int(common[i,j].sum()))
                            for k,c in enumerate(fields):
                                row['S_'+c],row['M_'+c] = p[i,j,:,k]
                                row['delta_'+c] = p[i,j,0,k]-p[i,j,1,k]
                            parents.append(row)
                d = p[:,:,0,:len(fields)]-p[:,:,1,:len(fields)]
                d = np.concatenate([d,d.mean(1,keepdims=True)],axis=1)
                draws = (boot@d.reshape(len(tags),-1)).reshape(2000,4,-1)
                ci = np.quantile(draws,[.025,.975],axis=0)
                for j,s in enumerate((*seeds,'mean')):
                    v = valid[:,j:j+1] if j<3 else valid
                    both = v.all(axis=2)
                    row = dict(mode=mode,scope=name,group=group,seed=s,graphs=len(tags),
                               planned=both.size,S_valid=int(v[:,:,0].sum()),M_valid=int(v[:,:,1].sum()),
                               common=int(both.sum()),new_fail=int((v[:,:,0]&~v[:,:,1]).sum()))
                    for c,arr in vals.items():
                        a,b = arr[j] if j<3 else arr.sum(0) if c in counts else arr.mean(0)
                        if c in counts:
                            row['S_'+c],row['M_'+c] = int(a),int(b)
                        else:
                            row['S_'+c],row['M_'+c] = a,b
                        if c in fields:
                            row['delta_'+c] = a-b
                            row['gain_'+c] = (a-b)/a if a>1e-12 and c!='critical_mean_signed' else ''
                            if c in CORE:
                                row['delta_'+c+'_pp'] = 100*(a-b)
                            row['lo_'+c],row['hi_'+c] = ci[:,j,fields.index(c)]
                    pairs.append(row)
    table(HERE/'scale_pairs.csv',pairs)
    table(HERE/'scale_parents.csv',parents)
    return {(r['mode'],r['scope'],r['group'],r['seed']):r for r in pairs}


def decide(lookup,records,history):
    checks = []
    for mode,arm,seed in product(MODES,ARMS,seeds):
        step = records[arm,seed][mode]
        r = history[arm,seed,step]
        for k,field in [('inner','primary'),('template','template')]:
            pair = lookup[mode,'ID',k,seed]
            score = pair[arm+'_E']
            gap = score-float(r[field])
            assert abs(gap)<1e-10
            checks.append(dict(mode=mode,arm=arm,seed=seed,step=step,group=k,common=pair['common'],
                               vector=score,logged=r[field],diff=gap))
    table(HERE/'selection_checks.csv',checks)
    criteria = dict(primary=('large','inner','E'),template_E=('large','template','E'),
                    template_N=('large','template','N'),parent_P95=('large','inner','E_parent95'),
                    ID_template_E=('ID','template','E'),ID_inner_E=('ID','inner','E'),
                    primary_N=('large','inner','N'),primary_equil=('large','inner','equil'))
    byseed = []
    for seed in (*seeds,'mean'):
        item = dict(seed=seed)
        for name,(scope,group,q) in criteria.items():
            r = lookup['fixed',scope,group,seed]
            a,b = r['S_'+q],r['M_'+q]
            assert a>1e-12
            item.update({'S_'+name:a,'M_'+name:b,'gain_'+name:(a-b)/a})
        byseed.append(item)
    table(HERE/'D_by_seed.csv',byseed)
    gains = np.array([r['gain_primary'] for r in byseed[:3]])
    guards = {k:-byseed[-1]['gain_'+k] for k in list(criteria)[1:6]}
    effect = lookup['fixed','large','inner','mean']
    lo,hi = effect['lo_E'],effect['hi_E']
    denominators = {}
    for scope,count in [('large',12),('ID',18)]:
        for group,n in [('inner',4),('template',30)]:
            r = lookup['fixed',scope,group,'mean']
            assert r['planned']==r['common']==count*n*3 and r['new_fail']==0
            denominators[scope+'_'+group] = {k:r[k] for k in ['planned','S_valid','M_valid','common','new_fail']}
    conditions = dict(median_gain=bool(np.median(gains)>=.05),improved=bool((gains>0).sum()>=2),
                      **{k:bool(v<=.05) for k,v in guards.items()},interval=bool(lo>0))
    prefer = all(conditions.values())
    d = dict(endpoint='fixed 20000 large inner E',seeds=seeds,coverage=denominators,
             gain=gains,median_gain=np.median(gains),improved=int((gains>0).sum()),means=byseed[-1],
             degradation=guards,delta_pp=effect['delta_E_pp'],ci_low_pp=100*lo,ci_high_pp=100*hi,
             bootstrap=dict(seed=3104,draws=2000,unit='paired parent within family x scale'),
             conditions=conditions,failed=[k for k,v in conditions.items() if not v],
             D=all(v for k,v in conditions.items() if k!='interval'),
             preferred_06='M' if prefer else 'S',retain_07=['S','M'])
    dump(HERE/'D.json',d)
    print('04.2 D',d['D'],d['failed'],d['preferred_06'],d['delta_pp'],d['ci_low_pp'],d['ci_high_pp'])


def summarize(records,history):
    X,env,ok = gather(records)
    lookup = build_tables(X,env,ok)
    decide(lookup,records,history)
