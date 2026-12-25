"""Post-hoc local identifiability. An interval test, not an accuracy or calibration experiment."""
def build(m,ld,sel,data,offsets):
    # Each of two opposing gauges has reference length g0*(1+-cos(theta)*offset).
    # A(0)/2+A(1)/2 and A(1/2) are exact extrema of the four-gauge average.
    t=[]
    for i in sel:
        arr=[]
        for d,r in states:
            b=data[m,ld,scenarios()[i]][d,abs(r)]
            o=offsets[m,abs(r)]
            C=b['center_ue'];F=b['flex_ue']
            def along(x):return (C+x*o*F)/(1-x*o*o)
            end=(C+along(1))/2
            diag=along(.5)
            assert abs(along(1)-b['mean_ue'])<1.e-9
            # Envelope for numerical projection from both signed fibre differences.
            gn=max(b['grid_plus_ue'],b['grid_minus_ue'])*(1+abs(o))/(1-abs(o))
            arr.append([min(end,diag)-gn,max(end,diag)+gn,b['mid_mm']-b['grid_mid_mm'],b['mid_mm']+b['grid_mid_mm']])
        t.append(arr)
    t=np.asarray(t)
    return np.stack([np.min(t[:,:,0],0),np.max(t[:,:,1],0),np.min(t[:,:,2],0),np.max(t[:,:,3],0)],1)
def statistic(m,lo,hi,sd):
    # lo,hi include transfer and system errors. Sample error is still excluded.
    s=np.maximum(lo[:,None]-hi[None,:],lo[None,:]-hi[:,None])/(4*sd)
    return s
def main():
    offsets,data=db()
    pad=errors()
    pooled=max(pad[3],pad[4])
    scenarios_load=[('single','C06',''),('fresh','C06','WX'),('shared','C06','WX'),('same_sign','C06','C11'),('reverse','C06','WmX')]
    masks=mechanisms[:,None]!=mechanisms[None,:]
    other=[np.flatnonzero(row) for row in masks]
    shape=np.array([bool(r) for _,r in states])
    damage=np.array([bool(d) for d,_ in states])
    trials=[];bounds=[];schedule=[];closest=[];rules=[];robust=[];output=[]
    for m in specs:
        L=float(specs[m]['L'])*1000
        shape0=np.array([abs(r)*L for d,r in states])
        for eta in [0,.01,.02]:
            sel=pick([0,1,10],eta)
            z={ld:build(m,ld,sel,data,offsets) for ld in loads}
            # Independent outer envelopes per load also cover common nuisance settings.
            for name,A,B in scenarios_load:
                fresh=name=='fresh'
                nload=1+int(bool(B))
                if B:
                    lo=z[B][:,0]-z[A][:,1]
                    hi=z[B][:,1]-z[A][:,0]
                else:
                    lo=-z[A][:,1]
                    hi=-z[A][:,0]
                for j,(d,r) in enumerate(states):
                    bounds.append(dict(member=m,eta=eta,contrast=name,d=d,ratio=r,mechanism=mechanisms[j],
                      axial_low_ue=lo[j],axial_high_ue=hi[j],loaded_low_mm=z[A][j,2],loaded_high_mm=z[A][j,3],unloaded_mm=shape0[j]))
                for noise in (1,2):
                    for corr,drift in [(0.,0.),(.1,1.)]:
                        sd=2.5*noise*math.sqrt((1+3*corr)*(4 if fresh else 2))
                        reserve=pooled*nload+drift
                        limit=statistic(m,lo-reserve,hi+reserve,sd)
                        common=dict(member=m,eta=eta,contrast=name,noise=noise,correlation=corr,drift_each_ue=drift)
                        for geo in ['none','loaded','unloaded']:
                            if geo=='none':geom=np.zeros((33,33))-1.
                            else:
                                if geo=='loaded':left=z[A][:,2]-pad[2];right=z[A][:,3]+pad[2]
                                else:left=right=shape0
                                geom=statistic(m,left,right,.05*noise*math.sqrt(2))
                            # Position is measured once. No gain from repeating the strain frames is given to this channel.
                            single=geom>1
                            req=np.full((33,33),np.inf)
                            pos=limit>0
                            req[pos]=1/limit[pos]**2
                            req[single|~masks]=0.
                            hardest=np.max(req,axis=1)
                            all_four=hardest[groups].max(axis=1)
                            all_targets=float(max(hardest))
                            nreq='' if not np.isfinite(all_targets) else max(1,math.floor(all_targets)+1)
                            short=np.flatnonzero([i in (0,1,2) or abs(r)<=.005 for i,(d,r) in enumerate(states)])
                            # Only target subset narrows. All alternatives, including larger bows, still compete.
                            key={**common,'geometry':geo}
                            def need(arr):
                                w=float(np.max(arr))
                                return '' if not np.isfinite(w) else max(1,math.floor(w)+1)
                            schedule.append(dict(**key,n_strain_all=nreq,n_straight=need(hardest[:3]),
                                n_targets_le_L200=need(hardest[short]),n_HM10=need(req[0,1]),
                                full_no_read_error=int(np.isfinite(all_targets)),irreducible_states=int(sum(np.isinf(hardest)))))
                            if name=='shared' and geo=='loaded' and noise==1:
                                for j,(d,r) in enumerate(states):
                                    idx=other[j];a=idx[np.argmax(req[j,idx])]
                                    closest.append(dict(**key,d=d,ratio=r,label=mechanisms[j],alt_label=mechanisms[a],
                                        alt_d=states[a][0],alt_ratio=states[a][1],limit_1_cycle=limit[j,a],
                                        position_limit=geom[j,a],n=need(hardest[j])))
                            if geo=='loaded':
                                # Stronger rule: straight vs curved by a single norm cut, and damaged vs not
                                # within each resolvable absolute bow bin, including both damage levels.
                                for cycles in [1,2,4,8,16,32]:
                                    two_axes=.05*noise*2**1.5
                                    sep=math.inf
                                    rows_local=[]
                                    for ii,bow in enumerate(abs_bow):
                                        h=np.array([abs(r)==bow and d==0 for d,r in states])
                                        q=np.array([abs(r)==bow and d>0 for d,r in states])
                                        high=float(max(hi[h]))+reserve+2*sd/math.sqrt(cycles)
                                        low=float(min(lo[q]))-reserve-2*sd/math.sqrt(cycles)
                                        ul=float(min(left[h|q]))-two_axes
                                        ur=float(max(right[h|q]))+two_axes
                                        if ii:sep=min(sep,ul-prev)
                                        prev=ur
                                        rows_local.append(dict(**key,cycles=cycles,bow=bow,position_min_mm=max(0.,ul),
                                            position_max_mm=ur,undamaged_high_ue=high,damaged_low_ue=low,
                                            gap_ue=low-high,midpoint_ue=(high+low)/2 if low>high else ''))
                                    mingap=min(p['gap_ue'] for p in rows_local)
                                    strong=int(mingap>0 and sep>0)
                                    if strong:assert max(all_four)<cycles
                                    robust.append(dict(**key,cycles=cycles,min_position_gap_mm=sep,min_strain_gap_ue=mingap,passes_all_bins=strong))
                                    if name in ('shared','fresh','reverse') and (cycles in (1,2,4,8,16,32)):
                                        for row in rows_local:rules.append(dict(**row,all_bins=strong))
                            for cycles in [1,2,4,8,16,32]:
                                works=hardest<cycles
                                ix=all_four<cycles
                                cert=np.maximum(limit*math.sqrt(cycles),geom)
                                assert np.array_equal(works,((cert>1)|~masks).all(1))
                                crit=lambda t:int(np.sum(((cert>1)|(t[:,None]==t[None,:])).all(1)))
                                # Shared reference across the two loads. Its noise cancels, cost conservatively counts one fresh zero per cycle.
                                rz=cycles*4*(2 if fresh else 1)
                                ry=cycles*4*nload
                                trials.append(dict(**key,cycles=cycles,strain_zeros=rz,strain_loaded=ry,position_reads=2*int(geo!='none'),
                                  total_reads=rz+ry+2*int(geo!='none'),curvature_excluded=crit(shape),stiffness_excluded=crit(damage),
                                  states=int(works.sum()),H=int(works[0]),M=int(works[1:3].sum()),B=int(works[3::3].sum()),
                                  BM=int(works.sum()-works[3::3].sum()-works[:3].sum()),groups=int(ix.sum()),
                                  d10=int(ix[::2].sum()),d25=int(ix[1::2].sum())))
    table('contrast_bounds.csv',bounds);table('protocol.csv',trials);table('cycles.csv',schedule)
    table('nearest.csv',closest);table('uniform.csv',robust);table('interval_rules.csv',rules)
    # Diagnostic resolution of H/M10 on the exact straight subproblem with and without empirical reserve.
    for m,e in env.items():
        for d in [.10,.25]:
            w=float(e['leverage'])
            ea=float(specs[m]['E'])*float(specs[m]['A'])
            for name,A,B in scenarios_load+[('C11','C11','')]:
                e0=1e6*abs(float(e['N_'+A])-(float(e['N_'+B]) if B else 0))/ea
                gain=1/(1-w*d)
                for factor in [0,.01,.02]:
                    width=e0*max(0,gain-1-factor*(1+gain))
                    for noise in [1,2]:
                        for gauges in [2,4]:
                            sd=5*noise/math.sqrt(gauges)*math.sqrt(4 if name=='fresh' else 2)
                            reserve=(2 if B else 1)*pooled
                            gap=width-4*sd
                            eta0=(e0*(gain-1)-4*sd)/(e0*(1+gain))
                            eta1=eta0-2*reserve/(e0*(1+gain))
                            output.append(dict(member=m,d=d,contrast=name,eta=factor,noise=noise,gauges=gauges,
                                nominal_difference=e0*(gain-1),remaining=width,strict_threshold=4*sd,
                                margin_no_pad=gap,margin_guard=gap-2*reserve,eta_no_pad=max(0,eta0),eta_guard=max(0,eta1),
                                exact_common_at=w*d/(2-w*d),drift_max_each_ue=max(0,gap/2-reserve)))
    table('straight_limits.csv',output)
    print(len(trials),'trials',len(schedule),'schedules')
    for a in schedule:
        if a['member']==322 and a['contrast'] in ('single','shared','fresh','reverse') and a['geometry']=='loaded' and a['noise']==1:
            print(a['contrast'],a['eta'],a['correlation'],a['n_HM10'],a['n_targets_le_L200'],a['n_strain_all'],a['irreducible_states'])
