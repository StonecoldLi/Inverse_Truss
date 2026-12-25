"""Physical-key replay, eligibility, sensitivity and native-code comparison. Run through run.py."""
pairs=['H_M','H_B','H_BM','M_B','M_BM','B_BM']
bundles={'two_sides':channels[3:],'mean_diff':channels[-2:],'increments':channels[:2]+channels[3:],'with_direct':channels}
allcols=channels+list(bundles)
common=['member','load','family','d','ratio','N']
def coord(v):return {k:v[k] for k in common}
def index(q):
    m,d,r,ld=key(q)
    return {h:(m,x,y,ld) for h,x,y in [('H',0,0),('M',d,0),('B',0,r),('BM',d,r)]}
def collect(v,cols):return {k:int(v[k]) for k in cols}
def mark(G):return {**G,**{s:int(any(G[c] for c in cols)) for s,cols in bundles.items()}}
def aggregate(PA):return {s:int(all(v[s] for v in PA)) for s in ['valid']+allcols}
def load_states():
    models={}
    for name in ['original']+kinds:
        if name=='original':
            cv={(key(x),x['contrast']):x for f in ['pilot','expanded'] for x in rows(P/(f+'_convergence.csv'))}
            lst=[]
            for x in base:
                v=dict(x,inside=int(x['domain']=='inside'),converged=1)
                for c in channels:v['grid_'+c]=sum(float(cv[key(x),tag][c+'_end']) for tag in ['mesh8_16','step8_16'])
                lst.append(v)
        else:lst=rows(R/(name+'_states.csv'))
        z={}
        for x in lst:
            v={k:(val if val=='' or k in ['member','mechanism','load','family','domain'] else float(val)) for k,val in x.items()}
            v['ok']=int(v['inside'] and v['converged'])
            z[key(x)]=v
        assert len(z)==len(lst)==1320 and z.keys()==kir.keys()
        models[name]=z
    return models
def margin(a,b,c):return instrument[c]+a['grid_'+c]+b['grid_'+c]
def replay_review(models,qs,pp):
    t=json.loads((U/'audit_summary.json').read_bytes())
    old=rows(P/'results.csv')
    new=rows(U/'recomputed_main_table.csv')
    assert old==new and len(old)==266
    assert len(set(tuple(row[k] for k in ['family','test','pair','axis','level']) for row in old))==266
    calls={p:bool(re.search(r'(?m)^\s*sys\.addaudithook\(', (P/p).read_text(encoding='utf8'))) for p in ['register.py','present.py','delivery.py','run.py','ansys/operate.py']}
    assert t['logs_timing_threads']['present_py_has_audit_hook']==calls['present.py']
    x=t['independent_physics_and_shear']
    summary=dict(archive_files=len(old_archive()),review_files=len(pins)-1,main_table_rows=len(old),identical_cells=len(old)*len(old[0]),
        identical_bytes=sha(P/'results.csv')==sha(U/'recomputed_main_table.csv'),audit_hooks=calls,
        reviewer_kirchhoff_max_abs=x['max_kirch_err'])
    changes=[]
    qc=Counter()
    count=0
    for q in qs:
        if not int(q['valid']):continue
        idx=index(q)
        count+=1
        decision=defaultdict(list)
        for pair in pairs:
            i,j=[idx[v] for v in pair.split('_')]
            a,b=models['original'][i],models['original'][j]
            u,v=models['review'][i],models['review'][j]
            ref=pp[key(q),pair]
            assert int(ref['valid'])==1
            flags=defaultdict(dict)
            for c in channels:
                bound=margin(a,b,c)
                assert abs(bound-float(ref[c+'_bound']))<1.e-10
                db=abs(a[c]-b[c]);ds=abs(u[c]-v[c])
                gap=abs(u[c]-a[c])+abs(v[c]-b[c])
                assert int(ref[c])==int(db>bound)
                for rule,hit in [('shear',ds>bound),('guarded',db>bound+gap)]:
                    flags[rule][c]=int(hit)
                    if int(hit)!=int(ref[c]):
                        changes.append(dict(rule=rule,**coord(q),pair=pair,channel=c,base_delta=db,shear_delta=ds,bound=bound,
                            model_gap=gap,base_ok=int(ref[c]),revised_ok=int(hit)))
            for rule,vv in flags.items():decision[rule].append(mark(vv))
        for rule,pts in decision.items():
            for c in bundles:
                qc[rule]+=int(int(q[c])!=int(all(p[c] for p in pts)))
    def fk(v):return (key(v),v['pair'],v['channel'])
    summary.update(all_quartets=len(qs),reviewed_quartets=count,skipped=len(qs)-count,reviewed_pairs=count*6,reviewed_channels=count*6*7)
    for rule in ['shear','guarded']:
        these=[v for v in changes if v['rule']==rule]
        shown=x[rule+'_pair_channel_flips']
        assert all((str(s['member']),float(s['d']),float(s['ratio']),s['load']) in kir for s in shown)
        assert set(fk(dict(v,member=str(v['member']))) for v in shown)<=set(map(fk,these))
        assert len(these)==x[rule+'_pair_channel_flips_count'] and qc[rule]==x[rule+'_quartet_flips_count']
        summary[rule]=dict(channel_changes=len(these),combined_quartet_changes=qc[rule],matched_review_keys=len(shown))
    dump(R/'review_check.json',summary)
    table(R/'review_changes.csv',changes)
    print(summary['shear'],summary['guarded'])
def old_archive():return rows(P/'manifest.csv')
def compare(models,qs,pp):
    counts=[];contrast=[];dec=[];flips=[];maximum=[]
    for name,m in models.items():
        if name!='original':
            for pop in ['actual','controlled']:
                for rod in source:
                    for group in ['all','both_inside']:
                        sub=[(models['original'][i],v) for i,v in m.items() if v['member']==rod and v['family']==pop and (group=='all' or (v['ok'] and models['original'][i]['ok']))]
                        for c in channels:
                            x,y=max(sub,key=lambda row:abs(row[0][c]-row[1][c]))
                            maximum.append(dict(model=name,scope=group,channel=c,total=len(sub),**coord(y),inside=y['ok'],original=x[c],value=y[c],
                                max_abs=abs(y[c]-x[c]),above_instrument=sum(abs(a[c]-b[c])>instrument[c] for a,b in sub)))
        for q in qs:
            idx=index(q)
            scores=[]
            for pair in pairs:
                a,b=[m[idx[w]] for w in pair.split('_')]
                ref=pp[key(q),pair]
                valid=a['ok']*b['ok']
                vals={}
                meta={}
                for c in channels:
                    gap=abs(a[c]-b[c]);lim=margin(a,b,c)
                    vals[c]=int(valid and gap>lim)
                    meta[c+'_slack']=gap-lim
                    if name=='original':
                        assert abs(lim-float(ref[c+'_bound']))<1e-10
                        assert abs(b[c]-a[c]-float(ref[c+'_delta']))<1e-10
                row=dict(model=name,**coord(q),pair=pair,valid=valid,**mark(vals),**meta)
                contrast.append(row);scores.append(row)
                for c in ['valid']+allcols:
                    if row[c]!=int(ref[c]):
                        assert name!='original'
                        flips.append(dict(model=name,**coord(q),pair=pair,channel=c,was=ref[c],now=row[c],old_valid=ref['valid'],new_valid=valid))
            full=dict(model=name,**coord(q),**aggregate(scores))
            for c in ['valid']+allcols:
                if full[c]!=int(q[c]):
                    assert name!='original'
                    flips.append(dict(model=name,**coord(q),pair='quartet',channel=c,was=q[c],now=full[c],old_valid=q['valid'],new_valid=full['valid']))
            dec.append(full)
    assert len(contrast)==19200 and len(dec)==3200
    table(R/'mechanism_pairs.csv',contrast)
    table(R/'mechanism_quartets.csv',dec)
    table(R/'changes.csv',flips)
    table(R/'max_gaps.csv',maximum)
    combined=[]
    for name in models:
        for pop in ['actual','controlled']:
            for pair in ['quartet']+pairs:
                sub=[v for v in (dec if pair=='quartet' else contrast) if v['model']==name and v['family']==pop and v.get('pair','quartet')==pair]
                for group in ['all','0.1','0.25',*source]:
                    group_rows=[v for v in sub if group=='all' or group==v['member'] or group==v['d']]
                    counts.append(dict(model=name,family=pop,pair=pair,group=group,n=len(group_rows),
                        **{c:sum(v[c] for v in group_rows) for c in ['valid']+allcols}))
                if pair!='quartet':continue
                for v in sub:
                    assert math.isclose(controlled(source[v['member']],v['load']),float(v['N']),rel_tol=1.e-14)
                for orient in ['label_signed','label_unsigned','force_unsigned']:
                    seen={}
                    for v in sub:
                        m,d,r,ld=key(v)
                        tag=(m,d,r if orient=='label_signed' else abs(r),round(float(v['N']),6) if orient=='force_unsigned' else ld)
                        if tag in seen:assert all(v[c]==seen[tag][c] for c in ['valid']+list(bundles))
                        else:seen[tag]=v
                    if orient=='force_unsigned':
                        for v in seen.values():
                            combined.append(dict(model=name,**coord(v),valid=v['valid'],**{c:v[c] for c in bundles}))
    table(R/'counts.csv',counts)
    table(R/'unsigned_by_force.csv',combined)
    return contrast,dec

def physical_counts(contrast,dec):
    out=[];positive=[]
    for pop in ['actual','controlled']:
        for name in ['original','section']:
            for p in ['quartet']+pairs:
                vs=[v for v in (dec if p=='quartet' else contrast) if v['model']==name and v['family']==pop and v.get('pair','quartet')==p]
                for stage in ['rows','physical','unsigned','force_unsigned']:
                    bins=defaultdict(list)
                    for v in vs:
                        m,d,r,ld=key(v)
                        if stage!='rows':
                            if p=='H_B':d=0.
                            if p=='H_M':r=0.
                        if stage in ['unsigned','force_unsigned']:r=abs(r)
                        if stage=='force_unsigned':ld=round(float(v['N']),6)
                        bins[m,d,r,ld].append(v)
                    keep=['valid','dx_mm','dy_mm','mid_mm','mean_ue','diff_ue',*bundles]
                    for k,grp in bins.items():
                        assert all(len({v[col] for v in grp})==1 for col in keep)
                        if stage=='force_unsigned' and p=='quartet' and grp[0]['increments']:
                            positive.append(dict(model=name,family=pop,member=k[0],d=k[1],ratio=k[2],N_rounded=k[3],
                                labels='|'.join(sorted({v['load'] for v in grp})),source_rows=len(grp)))
                    out.append(dict(model=name,family=pop,pair=p,unit=stage,n=len(bins),rods=len({i[0] for i in bins}),
                        success_rods=len({i[0] for i,grp in bins.items() if grp[0]['increments']}),
                        **{c:sum(g[0][c] for g in bins.values()) for c in keep}))
    table(R/'denominators.csv',out)
    table(R/'positive_by_force.csv',positive)

def native(models,qs):
    by={(key(v),v['segments']):v for v in fields}
    assert len(by)==60 and all(v['reaction_ok']==1 for v in fields)
    dif=[];comp=[];maxima=[]
    keep=[c for c in channels if c!='mid_mm']
    for v in fields:
        i=key(v)
        for c in keep:
            delta=lambda name:abs(v[c]-models[name][i][c])
            sd=cfg['single_read_sd'][c]
            n=v['segments']
            dif.append(dict(case=v['case'],member=v['member'],load=v['load'],mechanism=v['mechanism'],segments=n,d=v['d'],
                ratio=v['ratio'],channel=c,native=v[c],**{j:models[j][i][c] for j in models},**{j+'_abs':delta(j) for j in models}))
            if n==32:continue
            q=by[i,n//2]
            gap=abs(v[c]-q[c])
            rel=gap/abs(v[c]) if abs(v[c])>sd else ''
            comp.append(dict(case=v['case'],from_n=n//2,to_n=n,member=v['member'],load=v['load'],mechanism=v['mechanism'],
                channel=c,abs_delta=gap,relative=rel,limit_abs=.1*sd,ok=int(gap<.1*sd and (rel=='' or rel<.01))))
    for n in (32,64,128):
        for c in keep:
            sub=[v for v in dif if v['segments']==n and v['channel']==c]
            for name in models:
                col=name+'_abs'
                high=max(sub,key=lambda v:v[col])
                maxima.append(dict(model=name,n=n,channel=c,rows=len(sub),max_abs=high[col],case=high['case'],
                    mean_abs=sum(v[col] for v in sub)/len(sub),within_tenth_sd=sum(v[col]<.1*cfg['single_read_sd'][c] for v in sub)))
    table(R/'mapdl_diff.csv',dif)
    table(R/'mapdl_comparison.csv',maxima)
    table(R/'mapdl_convergence.csv',comp)
    cv={(v['case'],v['channel']):v for v in comp}
    points=[];assessed=[]
    for j in range(5):
        a=fields[j*12+8:j*12+12]
        q=next(q for q in qs if key(q)==key(a[-1]))
        assert int(q['valid']) and set(index(q).values())==set(map(key,a))
        mm={v['mechanism']:dict(v,mid_mm=v['dy_mm']+1000*v['ratio']*v['L']) for v in a}
        for rule in ['measurement','include_64_128','include_model_gap']:
            collective=[]
            for pair in pairs:
                x,y=[mm[v] for v in pair.split('_')]
                bits={}
                for c in channels:
                    g=lambda vv:cv[vv['case'],'dy_mm' if c=='mid_mm' else c]
                    gap=abs(x[c]-y[c])
                    bound=instrument[c]
                    if rule!='measurement':bound+=g(x)['abs_delta']+g(y)['abs_delta']
                    if rule=='include_model_gap':bound+=sum(abs(v[c]-models['section'][key(v)][c]) for v in (x,y))
                    bits[c]=int(gap>bound)
                    points.append(dict(group=j+1,**coord(q),rule=rule,pair=pair,channel=c,native_gap=gap,bound=bound,hit=bits[c],
                        mesh_ok=int(g(x)['ok'] and g(y)['ok'])))
                collective.append(dict(valid=1,**mark(bits)))
            assessed.append(dict(group=j+1,**coord(q),rule=rule,**aggregate(collective)))
    table(R/'mapdl_decisions.csv',assessed)
    table(R/'mapdl_channel_margins.csv',points)
    print('mapdl mesh',Counter((v['to_n'],v['ok']) for v in comp))

def projected(v,c):
    o=v['ref_fibre_offset']
    p=(v['center_ue']+c*v['flex_ue'])/(1-c*o)
    m=(v['center_ue']-c*v['flex_ue'])/(1+c*o)
    if c==1:
        assert abs(p-v['plus_ue'])<1.e-8 and abs(m-v['minus_ue'])<1.e-8
    # Integrals of centre and flexure, same material segment. Conservative numerical margin.
    def d(r):return ((1+r)*(1-o)*v['grid_plus_ue']+(1-r)*(1+o)*v['grid_minus_ue'])/(2*(1-r*o))
    dp,dm=d(c),d(-c)
    return np.array([v['dx_mm'],c*v['dy_mm'],c*v['mid_mm'],p,m,(p+m)/2,p-m]),np.array([v['grid_dx_mm'],c*v['grid_dy_mm'],c*v['grid_mid_mm'],dp,dm,(dp+dm)/2,dp+dm])
def angle_grid(z,qs):
    out=[];condition=[]
    groups={'opposed_only':[3,4,5,6], 'axial_end_and_transverse':[0,1], 'increments':[0,1,3,4,5,6], 'with_direct':list(range(7))}
    # Same radial axis for displacement and paired strain. Second orthogonal axis adds both readouts.
    for angle in range(0,91,15):
        C=[round(math.cos(math.radians(angle)),14),round(math.sin(math.radians(angle)),14)]
        obs={i:np.array([projected(v,c) for c in C]) for i,v in z.items()}
        for q in qs:
            u=index(q)
            A=np.array([obs[u[p.split('_')[0]]] for p in pairs])
            B=np.array([obs[u[p.split('_')[1]]] for p in pairs])
            avail=int(all(z[t]['ok'] for t in u.values()))
            eff=np.abs(A[:,:,0]-B[:,:,0])-A[:,:,1]-B[:,:,1]
            ratio=eff/np.array([instrument[c] for c in channels])
            for n in (1,2):
                rec=dict(angle_deg=angle,axes=n,**coord(q),valid=avail)
                for group,which in groups.items():
                    s=np.min(np.max(ratio[:,:n,which],axis=(1,2)))
                    rec[group+'_sd_limit']=s
                out.append(rec)
    table(R/'alignment.csv',out)
    for pop in ['actual','controlled']:
        for n,angle in itertools.product([1,2],range(0,91,15)):
            sub=[v for v in out if (v['family'],v['axes'],v['angle_deg'])==(pop,n,angle)]
            for f in (.5,1.,2.):
                rec=dict(family=pop,axes=n,angle_deg=angle,sd_scale=f,total=len(sub),inside=sum(v['valid'] for v in sub))
                for group in groups:rec[group]=sum(int(v['valid'] and v[group+'_sd_limit']>f) for v in sub)
                condition.append(rec)
    table(R/'alignment_summary.csv',condition)
    print('angles',[(v['axes'],v['angle_deg'],v['increments']) for v in condition if v['family']=='actual' and v['sd_scale']==1])
def cross_amplitude(z):
    # Known rod only. Competing mechanisms may have a different reduction or signed initial amplitude.
    # An invalid competitor is excluded with count retained. An invalid target can never pass.
    families={'actual':cfg['loads'][:4],'controlled':cfg['loads'][4:]}
    obs={'end_only':['dx_mm'],'opposed':['plus_ue','minus_ue','mean_ue','diff_ue'],
         'increments':bundles['increments'],'with_direct':channels}
    loadsets=[(f,[ld]) for f,ids in families.items() for ld in ids]+[('two_actual',['C06','WX']),('four_actual',families['actual'])]
    allstates=[(d,r) for d in cfg['d'] for r in cfg['ratios']['pilot']+cfg['ratios']['expanded']]
    result=[];summary=[]
    for case,loads in loadsets:
        for m in source:
            V=[[z[m,d,r,ld] for ld in loads] for d,r in allstates]
            good=np.array([all(x['ok'] for x in vs) for vs in V])
            mechanisms=[vs[0]['mechanism'] for vs in V]
            Y=np.array([[[v[c] for c in channels] for v in vs] for vs in V])
            G=np.array([[[v['grid_'+c] for c in channels] for v in vs] for vs in V])
            W=np.array([instrument[c] for c in channels])
            normalized=(np.abs(Y[:,None,:,:]-Y[None,:,:,:])-G[:,None,:,:]-G[None,:,:,:])/W
            effective=normalized.max(axis=2)
            for j,(d,r) in enumerate(allstates):
                candidates=[h for h,k in enumerate(mechanisms) if k!=mechanisms[j]]
                left=[h for h in candidates if good[h]]
                assert len(left)>0
                rec=dict(scope=case,loads='|'.join(loads),member=m,d=d,ratio=r,mechanism=mechanisms[j],inside=int(good[j]),
                    alt_total=len(candidates),alt_eligible=len(left))
                for group,cols in obs.items():
                    score=effective[j][:,[channels.index(c) for c in cols]].max(axis=1)
                    h=min(left,key=lambda idx:score[idx])
                    rec[group]=int(good[j] and score[h]>1)
                    rec[group+'_limit']=score[h] if good[j] else ''
                    rec[group+'_closest']='%s,%g,%g'%(mechanisms[h],*allstates[h]) if good[j] else ''
                result.append(rec)
    for scope in ['actual','controlled','two_actual','four_actual']:
        for mech in ['all','H','M','B','BM']:
            g=[v for v in result if v['scope']==scope and (mech=='all' or v['mechanism']==mech)]
            summary.append(dict(scope=scope,mechanism=mech,total=len(g),inside=sum(v['inside'] for v in g),
                alt_outside=sum(v['alt_total']-v['alt_eligible'] for v in g if v['inside']),**{n:sum(v[n] for v in g) for n in obs}))
    table(R/'across_amplitudes.csv',result)
    table(R/'across_summary.csv',summary)
    # Tighten the original quartet criterion: for every member of a quartet, check the entire
    # finite set of admissible amplitudes of each different mechanism at the same load.
    by={(v['member'],float(v['d']),float(v['ratio']),v['loads']):v for v in result if v['scope'] in families}
    extra=[]
    for q in rows(P/'quartets.csv'):
        idx=index(q)
        rec=coord(q)
        for g in obs:
            miss=[h for h,i in idx.items() if not by[i][g]]
            rec[g]=int(not miss)
            rec[g+'_fails']='|'.join(miss)
        rec['inside']=int(all(by[i]['inside'] for i in idx.values()))
        extra.append(rec)
    table(R/'across_quartets.csv',extra)
    print('cross',[(g,sum(v['increments'] for v in extra if v['family']==g),sum(v['with_direct'] for v in extra if v['family']==g)) for g in families])
def analyse():
    models=load_states()
    qs=rows(P/'quartets.csv')
    pp={(key(v),v['pair']):v for v in rows(P/'contrasts.csv')}
    assert len(qs)==len(set(map(key,qs)))==800 and len(pp)==4800
    replay_review(models,qs,pp)
    contrast,dec=compare(models,qs,pp)
    physical_counts(contrast,dec)
    native(models,qs)
    angle_grid(models['section'],qs)
    cross_amplitude(models['section'])
