"""Run with -B. No project imports except the local v1.1 nominal module."""
from reconcile import (np,pd,scipy,Path,sys,os,platform,psutil,time,traceback,A,D,P,R,ORDER,
    LABELS,STAR,sha,now,table,write,jread,save,Files,snap,package,mirrors,midfields,twin,library)
def pairs(h,f):
    feats=h[['length_m','area_m2','angle_deg','near_support_m']].to_numpy()
    scale=feats.std(axis=0)
    scale[np.ptp(feats,axis=0)==0]=0.
    inside=np.flatnonzero((h.role=='web')&~h.end_x)
    rows=[]
    gap=h.x_gap_m.to_numpy()
    low=h.low.to_numpy()
    for m in f.itertuples():
        delta=np.divide(feats[m.end_member0]-feats[inside],scale,out=np.zeros_like(feats[inside]),where=scale>0)
        d2=(delta*delta).sum(1)
        options=inside[d2==d2.min()]
        sel=int(options[0])
        assert sel==m.control_member0 and len(options)==m.ties and m.supported
        rows.append(dict(g=m.g,member1=m.end_member1,chosen1=sel+1,options=len(options),
            zero=bool(d2.min()==0),chosen_low=int(low[sel]),mean_low=low[options].mean(),
            chosen_gap_m=gap[sel],mean_gap_m=gap[options].mean(),min_gap_m=gap[options].min(),
            first_in_ties=gap[sel]<=gap[options].min()+1.e-8,
            first_in_graph=gap[sel]<=gap[inside].min()+1.e-8,
            candidates1=' '.join(map(str,options+1))))
    return rows
def icc(m,key):
    x=m[key].astype(float)
    t=x.groupby(m.g)
    sizes=t.size()
    k=len(sizes)
    n=len(m)
    between=float((sizes*(t.mean()-x.mean())**2).sum()/(k-1))
    within=float(((x-t.transform('mean'))**2).sum()/(n-k))
    n0=(n-(sizes**2).sum()/n)/(k-1)
    raw=(between-within)/n0
    return raw/(raw+within),max(raw,0)/(max(raw,0)+within)

def pipeline(out,log,holds):
    code={p:sha(A/p) for p in ('plan.md','evaluate.py','reconcile.py')}
    for p in [D/'plan.md',D/'mechanism.md',D/'README.md',D/'candidates.py',D/'pairing.py',
              D/'diagnostics/check.py',R/'review.md',R/'independent_audit.py',
              P/'stage_3/astra_phase3_stage3_todo_v1.0_20261225.md']:
        log.read(p,'scope','scope and methods, digest')
    reg=table(log.read(D/'access.csv','baseline','nominal input versions')).set_index('path')
    lib=jread(log.read(D/'library.json','nominal','original index'))
    write(out/'preregister.json',dict(time=now(),code=code,order=ORDER,baseline=sha(D/'delivery.json')))
    scales=[]; packets=[]; stores={}; geo={}; timings=[]
    for g in ORDER:
        tic=time.perf_counter()
        x,row=package(g,lib,log)
        scales.append(row)
        op=f'stage_2/S2-03/work/artifacts/design/g{g}/operator.npz'
        with np.load(log.read(P/op,'nominal','G',reg.loc[op,'sha256']),allow_pickle=False) as z:
            V=z['G']*.001
        packet,scores=midfields(g,x,V)
        orbits,nodes,coorderr=mirrors(g,x)
        packet['max_node_error_m']=coorderr
        packets.append(packet)
        if g==26:
            tw=twin(x,V,nodes,orbits)
        stores[g]=scores
        geo[g]=orbits
        del V
        timings.append(dict(g=g,seconds=time.perf_counter()-tic,stage='nominal',members=len(orbits)))
    totals=library(out,lib,scales)
    save(out,'mid_nodes',packets)
    save(out,'mirror_field',[tw])
    save(out,'timing',timings)
    # Bind all arrays in memory before joining to existing results.
    import hashlib
    def fingerprint():
        h=hashlib.sha256()
        for g in ORDER:
            h.update(geo[g].tobytes())
            for mode,maps in stores[g].items():
                for k,y in maps.items():
                    h.update(f'{g}/{mode}/{k}'.encode())
                    h.update(y.tobytes())
        return h.hexdigest()
    sig=fingerprint()
    write(out/'submission.json',dict(time=now(),nominal_arrays=sig,
            files={p:sha(out/p) for p in ['preregister.json','load_scale.csv','library.json',
                                            'mid_nodes.csv','mirror_field.csv','timing.csv']}))
    review=jread(log.read(R/'independent_audit.json','evaluation','part1.matching,part2 A-D'))
    audit=review['part2_quantiles_sensitivity_and_library']
    m=table(log.read(D/'members.csv','evaluation','members: geometry, nominal outcomes'))
    f=table(log.read(D/'matched.csv','evaluation','original inner-web controls'))
    records=[]; hits=[]; match=[]; geom=[]; forces=[]; checks=[]; quants=[]
    def check(label,key,actual,expected,tol=0):
        ok=abs(float(actual)-float(expected))<=tol
        checks.append(dict(group=label,key=key,actual=actual,reference=expected,tol=tol,ok=ok))
        if not ok:holds.append(dict(step=label,key=key,error=f'{actual} vs {expected}'))
    for g in ORDER:
        h=m[m.g==g].sort_values('member0').reset_index(drop=True)
        orbits=geo[g]
        ids=np.flatnonzero((h.role=='web')&h.end_x)
        for key,tol in [('length_m',1e-8),('area_m2',1e-12)]:
            a=h[key].to_numpy()
            check('mirror',f'{g}/{key}',np.ptp(a[orbits[ids]],axis=1).max(),0,tol)
        for j in ids:
            o=orbits[j]
            assert len(set(o))==4 and set(o).issubset(set(ids))
            geom.append(dict(g=g,member1=j+1,X1=o[1]+1,Y1=o[2]+1,XY1=o[3]+1,group1=min(o)+1,
                  low=int(h.low[j]),blind_U=int(h.blind_U[j]),drop2=int(h.blind_drop2[j]),S5=int(h.blind_S5[j])))
        match.extend(pairs(h,f[(f.g==g)&(f.control=='inner_web')]))
        regpath=f'stage_1/T03-A/registry/{g}.npz'
        with np.load(log.read(P/regpath,'evaluation','force[1] WX',reg.loc[regpath,'sha256']),allow_pickle=False) as z:
            wx=z['force'][1]
        scale=next(k for k in scales if k['g']==g)
        summed=wx.sum(0)
        free_sum=np.array([scale['WX_'+c+'_N'] for c in 'xyz'])
        diff=summed-free_sum
        forces.append(dict(g=g,WX_full_x_N=summed[0],WX_full_y_N=summed[1],WX_full_z_N=summed[2],
                           WX_fixed_x_N=diff[0],WX_fixed_y_N=diff[1],WX_fixed_z_N=diff[2]))
        ref=audit['load_geometry_and_resultants']['G'+str(g)]
        for col,c in [('WX','x'),('WY','y')]:
            check('force',f'{g}/{col}',scale[col+'_'+c+'_N'],ref['resultants'][col]['sum_F'+c+'_N'],1e-6)
        packet=next(k for k in packets if k['g']==g)
        for name in ['on_x_mid','on_y_mid','top_nodes']:
            check('nodes',f'{g}/{name}',packet[name],audit['midline_node_counts_G25_G34']['G'+str(g)][name])
        ge=stores[g]['ge']
        check('ge',f'{g}/max_R_um',max(np.max(abs(ge[k]-h[k+'_um'])) for k in LABELS+['S5','drop2']),0,1e-6)
        check('ge',f'{g}/max_D',np.max(abs(ge['D']-h.D)),0,1e-7)
        low=ge['D']<STAR
        assert np.array_equal(low,h.low)
        old=h.blind_U.to_numpy()
        for mode,scores in stores[g].items():
            for key in ['S5','drop2','AY','AX','WY']:
                y=scores[key]
                cut=np.quantile(y,.75)
                new=low&(y>=cut)
                if mode=='ge':check('ge',f'{g}/{key}/flips',sum(new!=h['blind_'+key]),0)
                records.append(dict(g=g,mode=mode,score=key,n=len(y),low=sum(low),old=sum(old),
                        new=sum(new),stay=sum(old&new),enter=sum(~old&new),leave=sum(old&~new),
                        neither=sum(low&~old&~new),cut_um=cut,
                        changed_from_ge=sum(new!=h['blind_'+key])))
                for i in np.flatnonzero(new):
                    hits.append(dict(g=g,member1=i+1,mode=mode,score=key,old=int(old[i]),response_um=y[i],cut_um=cut))
        for method in ('linear','higher','lower','midpoint','strict_gt_linear'):
            r={'g':g,'rule':method}
            for name in ['U','S5','drop2','WY','AY','AX']:
                y=h.U_m_per_N.values if name=='U' else ge[name]
                take=y>np.quantile(y,.75) if method=='strict_gt_linear' else y>=np.quantile(y,.75,method=method)
                r[name]=sum(low&take)
            quants.append(r)
    assert sig==fingerprint()
    save(out,'mid_by_graph',records)
    save(out,'mid_hits',hits)
    save(out,'wx_components',forces)
    save(out,'mirror_groups',geom)
    save(out,'matching',match)
    # Aggregate only after within-graph comparisons.
    tab=pd.DataFrame(records)
    sums=tab.groupby(['mode','score']).sum(numeric_only=True).drop(columns=['g','cut_um'])
    save(out,'mid_summary',sums.reset_index())
    for mode,fields in audit['midline_boundary_sensitivity_q75'].items():
        for key,stats in fields.items():
            for field,ref in stats.items():check('mid',f'{mode}/{key}/{field}',sums.loc[(mode,key),field],ref)
    q=pd.DataFrame(quants).drop(columns='g').groupby('rule').sum()
    save(out,'quantiles',q.reset_index())
    for method,fields in audit['quantile_definition_sensitivity_q75'].items():
        for key,ref in fields.items():check('quantile',f'{method}/{key}',q.loc[method,key],ref)
    t=pd.DataFrame(match)
    u=t[t.options>1]
    pool=[]
    for g,grp in u.groupby('g'):
        gaps=m[m.g==g].sort_values('member0').x_gap_m.to_numpy()
        pool.extend(gaps[int(k)-1] for s in grp.candidates1 for k in s.split())
    fx=review['part1_physics_and_invariance']['matching_inner_web_audit']
    stats=dict(n_exact_tied_anchors=len(u),exact_mean_low=t.mean_low.sum(),
        chosen_lowest_member0_median_xgap_m=u.chosen_gap_m.median(),
        all_exact_ties_median_xgap_m=u.mean_gap_m.median(),
        chosen_lowest_member0_mean_xgap_m=u.chosen_gap_m.mean(),
        all_exact_ties_mean_xgap_m=u.mean_gap_m.mean())
    for k,x in stats.items():check('ties',k,x,fx[k],1e-9)
    stats.update(n_anchor=len(t),selected_low=int(t.chosen_low.sum()),ties_zero_d2=int(u.zero.sum()),
        ties_chosen_low=int(u.chosen_low.sum()),ties_mean_low=float(u.mean_low.sum()),
        tied_first_in_graph=int(u.first_in_graph.sum()),tied_nearest_in_pool=int(u.first_in_ties.sum()),
        tied_chosen_closer_than_mean=int((u.chosen_gap_m+1e-8<u.mean_gap_m).sum()),
        tied_candidates_pooled_n=len(pool),tied_candidates_pooled_median_m=float(np.median(pool)))
    orbit=pd.DataFrame(geom)
    sizes={}
    for key,flag in [('end_web_500','all'),('blind99','blind_U'),('drop2_47','drop2'),('S5_3','S5')]:
        grp=orbit if flag=='all' else orbit[orbit[flag]==1]
        size=grp.groupby(['g','group1']).size()
        sizes[key]=dict(members=len(grp),groups=len(size),sizes={str(int(k)):int(v) for k,v in size.value_counts().items()})
        check('mirror',key,len(size),audit['symmetry_orbit_multiplicity'][key+'_unique_orbits'])
    check('mirror','G26/X_recentered',tw['x_centered_rel'],0,1e-7)
    check('mirror','G26/YZ',tw['yz_rel'],0,1e-7)
    ic=[]
    for kind,h in [('end_web_500',m[(m.role=='web')&m.end_x]),('all_18128',m)]:
        for key in ['low','blind_U','drop2_um']:
            raw,clipped=icc(h,key)
            check('ICC',kind+'/'+key,clipped,audit['within_graph_icc'][kind][key],1e-10)
            ic.append(dict(scope=kind,quantity=key,n=len(h),raw=raw,clipped=clipped))
    save(out,'icc',ic)
    for key,k in [('primary_pct_of_web','w_primary_end_web_share_of_web_mean_pct'),
                  ('mech_pct_of_web','w_mech_end_web_share_of_web_mean_pct'),('ratio','w_mech_over_w_primary_end_web_ratio')]:
        check('weights',key,totals[key],audit['library_handoff_audit'][k],1e-10)
    twin_rows=m[(m.g==26)&m.member1.isin([222,426])].copy()
    twin_rows['WX_D2_share']=twin_rows.R_WX_um**2/twin_rows.fit2_um**2
    save(out,'twins',twin_rows[['g','member1','D','N_C06','N_WX','R_C06_um','R_WX_um','WX_D2_share',
                                'R_AX_um','R_AY_um','Zrms_AY_um','U_m_per_N']])
    save(out,'comparison',checks)
    write(out/'summary.json',dict(time=now(),checks=len(checks),failures=len(holds),matching=stats,mirrors=sizes,
        nominal=totals,submission=sha(out/'submission.json')))
def main():
    assert __debug__
    out=A
    if len(sys.argv)==2:
        assert sys.argv[1].isidentifier()
        out=A/sys.argv[1]
        out.mkdir()
    elif len(sys.argv)!=1:raise ValueError('at most one new output name')
    if (out/'preregister.json').exists():raise FileExistsError('use a new replay name')
    t0=time.perf_counter()
    before=snap()
    log=Files()
    holds=[]
    try:pipeline(out,log,holds)
    except Exception as exc:
        holds.append(dict(step='pipeline',key='exception',error=repr(exc)))
        raise
    finally:
        after=snap()
        if after!=before:holds.append(dict(step='threads',key='pools',error='inventory changed'))
        save(out,'access',log.rows)
        save(out,'failures',pd.DataFrame(holds,columns=['step','key','error']))
        write(out/'resources.json',dict(time=now(),before=before,after=after,
              numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,python=sys.version,
              cpu=platform.processor(),seconds=time.perf_counter()-t0,peak_MiB=psutil.Process().memory_info().peak_wset/2**20))
    print('review checks',jread(out/'summary.json')['checks'],'holds',len(holds))
    assert not holds
if __name__=='__main__':main()
