"""Pairwise sufficient conditions. Finite angles and common signed plane for a fixed comparison."""
def project(v,offset,sign):
    cs=sign*np.array([[round(f(math.radians(a)),14) for f in (math.cos,math.sin)] for a in cfg['angles']])
    def sheet(c):
        val=(v['center_ue']+c*v['flex_ue'])/(1-c*offset)
        err=((1+c)*(1-offset)*v['grid_plus_ue']+(1-c)*(1+offset)*v['grid_minus_ue'])/(2*(1-c*offset))
        return val,err
    p,ep=sheet(cs);q,eq=sheet(-cs)
    obs=[0*cs+v['dx_mm'],cs*v['dy_mm'],cs*v['mid_mm'],p,q,(p+q)/2,p-q]
    err=[0*cs+v['grid_dx_mm'],abs(cs)*v['grid_dy_mm'],abs(cs)*v['grid_mid_mm'],ep,eq,(ep+eq)/2,ep+eq]
    return np.stack([np.stack(x,-1) for x in [obs,err]])
def main():
    offsets,data=db()
    assert len(states)==33 and len(groups)==20
    sets=[
      ('given',[0],False),
      ('pin',pick([0],0,True),False),
      ('soft',pick([1],0,True),False),
      ('stiff',pick([10],0,True),False),
      ('pinShear',pick([0],0),False),
      ('joint',pick([0,1,10],0),False),
      ('force1',pick([0,1,10],.01),False),
      ('force2',pick([0,1,10],.02),False)]
    for eta in [0,.01,.02]:
        sets.append((f'guard{round(100*eta)}',pick([0,1,10],eta),True))
    inc=[0,1,3,4,5,6]
    ref={(int(v['member']),v['load'],float(v['d']),float(v['ratio']),int(v['angle_deg']),int(v['axes'])):v
        for v in rows(take(V/'alignment.csv')) if v['family']=='actual'}
    baseline=[];angle=[];robust=[];individual=[];certificate=[];critical=[]
    for m,ld in itertools.product(specs,loads):
        field=np.array([[project(data[m,ld,key][d,abs(r)],offsets[m,abs(r)],1 if r>=0 else -1) for d,r in states] for key in scenarios()])
        y=field[:,:,0];e=field[:,:,1]
        for case,sel,guard in sets:
            pad=errors() if guard else np.zeros(7)
            lo=np.min(y[sel]-e[sel],axis=0)-pad
            hi=np.max(y[sel]+e[sel],axis=0)+pad
            gap=np.maximum(lo[:,None]-hi[None,:],lo[None,:]-hi[:,None])/threshold
            gap[mechanisms[:,None]==mechanisms[None,:]]=np.inf
            a=groups[:,[k for k,_ in pairs]]
            b=groups[:,[k for _,k in pairs]]
            direct=gap[a,b]
            # 20 x 6 x 7 x 2 x 7
            best=direct[:,:,:,:,inc].max(axis=(3,4))
            wide=direct.max(axis=(3,4))
            both=best.min(axis=(1,2))
            allpos=wide.min(axis=(1,2))
            single=direct[:,:,:,0,:][:,:,:,inc].max(axis=-1).min(axis=1)
            aligned=single[:,0]
            # Every directed target must exclude every alternative. Assumes registration of the plane.
            limits=gap[:,:,:,:,inc].max(axis=(3,4)).min(axis=2)
            x=limits.min(axis=1)
            z=gap.max(axis=(3,4)).min(axis=(1,2))
            X=x[groups].min(axis=1);Z=z[groups].min(axis=1)
            for j,(d,r) in enumerate(states):
                near=limits[j].argmin()
                individual.append(dict(member=m,load=ld,scenario=case,mechanism=mechanisms[j],d=d,ratio=r,limit=x[j],with_position=z[j],
                    competing=mechanisms[near],other_d=states[near][0],other_bow=states[near][1]))
            for i in range(20):
                key=groupkey(m,ld,i)
                bott,ang=np.unravel_index(np.argmin(best[i]),best[i].shape)
                robust.append(dict(**key,scenario=case,variants=len(sel),signed_plane_known=1,aligned=aligned[i],two=both[i],position=allpos[i],
                    hidden=X[i],hidden_position=Z[i],weak_pair=pair_names[bott],weak_angle=cfg['angles'][ang],
                    **{name:best[i,h].min() for h,name in enumerate(['HM','HB','HBM','MB','MBM','BBM'])}))
                if case in ['given','pin','soft','stiff','guard0','guard1','guard2']:
                    for j,a0 in enumerate(cfg['angles']):
                        angle.append(dict(**key,scenario=case,degrees=a0,single=single[i,j],double=best[i,:,j].min(),
                            double_position=wide[i,:,j].min()))
                if case=='given':
                    for j,a0 in enumerate(cfg['angles']):
                        for axes,lim in [(1,single[i,j]),(2,best[i,:,j].min())]:
                            w=ref[m,ld,key['d'],key['ratio'],a0,axes]
                            baseline.append(abs(float(w['increments_sd_limit'])-lim))
                if case in ('force1','force2') and m==322 and key['ratio']>0 and key['d']==.25 and ld in ('C06','C11'):
                    # Concrete alternatives where one complete pair of scenarios fails every increment.
                    for pi,pname in enumerate(pair_names):
                        g,h=groups[i,list(pairs[pi])]
                        sub=(abs(y[sel,g][:,None]-y[sel,h][None,:])-e[sel,g][:,None]-e[sel,h][None,:])/threshold
                        scores=sub[:,:,:,:,inc].max(axis=(3,4))
                        u,w,t=np.unravel_index(scores.argmin(),scores.shape)
                        def ident(i):return '|'.join(map(str,scenarios()[sel[i]][1:]))
                        critical.append(dict(**key,scenario=case,pair=pname,A=ident(u),B=ident(w),angle=cfg['angles'][t],
                            limit=scores.min(),same_realization_under_2=int(scores.min()<=2),interval_limit=best[i,pi].min()))
    assert len(baseline)==4480 and max(baseline)<1e-6,(len(baseline),max(baseline))
    table('fixed_groups.csv',robust);table('angles.csv',angle);table('state_competition.csv',individual)
    table('pair_witnesses.csv',critical)
    summary=[]
    for name,sel,guard in sets:
        for scale in [.5,1,2]:
            group=[v for v in robust if v['scenario']==name]
            assert len(group)==320
            row=dict(scenario=name,sd_scale=scale,n=320,**{k:sum(int(q[k]>scale) for q in group)
                for k in ['aligned','two','position','hidden','hidden_position']},
                **{'two_'+str(m):sum(int(v['member']==m and v['two']>scale) for v in group) for m in specs},
                **{'two_L'+str(round(1/r)):sum(int(abs(v['ratio'])==r and v['two']>scale) for v in group) for r in abs_bow[1:]})
            summary.append(row)
    assert [a['two'] for a in summary if a['scenario']=='given']==[64,30,12]
    assert [a['aligned'] for a in summary if a['scenario']=='given']==[70,34,12]
    table('results.csv',summary)
    dump('pair_checks.json',dict(original_axes=len(baseline),max_sd_limit_delta=max(baseline),groups=len(robust),envelopes=len(sets),
        direct_pair_rows=6*len(robust),angles=len(angle),allowance=errors().tolist()))
    for v in summary:
        if v['sd_scale']>=1:print(v['scenario'],v['sd_scale'],v['aligned'],v['two'],v['position'],v['hidden'])
