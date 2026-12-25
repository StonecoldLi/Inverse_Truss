"""T05a controlled specimens, finite rotation and linear section strains.
Only the original Beam's angular basis/solver and material gauge integrals are reused.
All input files have already been hashed by run.py.
"""
cfg=json.loads((P/'config.json').read_bytes())
cfg['residual_tol']=1.e-12
source={v['member']:v for v in rows(S)}
channels=['dx_mm','dy_mm','mid_mm','plus_ue','minus_ue','mean_ue','diff_ue']
extras=['center_ue','flex_ue']
instrument={v['channel']:float(v['nonoverlap_without_grid']) for v in rows(P/'measurement.csv')}
kinds=['review','section','cowper']
base=rows(P/'pilot.csv')+rows(P/'expanded.csv')
kir={key(v):v for v in base}
assert len(kir)==len(base)==1320

def kappa(r,kind):
    m=1-2*float(r['t'])/float(r['D'])
    nu=float(r['nu'])
    if kind=='cowper':return 6*(1+nu)*(1+m*m)**2/((7+6*nu)*(1+m*m)**2+(20+12*nu)*m*m)
    if kind=='review':return .50110
    k={v['kappa_printed'] for v in fields if v['D']==float(r['D']) and v['t']==float(r['t']) and v['nu']==nu}
    assert kind=='section' and len(k)==1
    return k.pop()

def controlled(r,ld):
    if 'N_'+ld in r:return float(r['N_'+ld])
    assert ld[0] in 'CT' and int(ld[1:]) in (5,15,30)
    return (-1 if ld[0]=='C' else 1)*(int(ld[1:])/100)*float(r['Pcr'])

def observations(b,N,v,ks):
    q=b.observe(N,v)
    t=b.t0+v@b.H.T
    gamma=-N[:,None]/ks*np.sin(t)
    dx=-2*b.L*((gamma*np.sin(t))@b.ds)
    dy=b.L*((gamma*np.cos(t))@b.ds)
    q['dx_mm']+=dx*1000
    q['dy_mm']+=dy*1000
    q['mid_mm']+=dy*1000
    q['mid_balance_Nm']=b.ei*(v@b.tip)-N*q['mid_mm']*.001
    # Reconstruct the dead end force from the angular second derivative, M'=N*y'.
    a=np.arctan(np.pi*b.ratio)+v[:,0]
    u=(1.+N*(1/b.ea-1/ks)*np.cos(a))
    Q=-b.scale*(v@b.q0)/u
    F=N*np.cos(a)
    q['reaction_N']=-F*np.cos(a)+Q*np.sin(a)
    q['transverse_N']=-F*np.sin(a)-Q*np.cos(a)
    # Compare the projected section strain and the norm of the material fibre tangent.
    g=np.cos(b.tg)
    kg=-b.ratio*np.pi**2*np.sqrt(np.maximum(0.,1-(np.sin(b.tg)/g/(np.pi*b.ratio))**2))*g**3/b.L if b.ratio else np.zeros_like(g)
    assert abs(b.sg@kg-b.gturn)<1.e-13
    tg=b.tg+v@b.Hg.T
    gg=-N[:,None]/ks*np.sin(tg)
    es=N[:,None]/b.ea*np.cos(tg)
    rot=(v@b.Bg.T)*g/b.L
    tc=b.check_t+v@b.check_h.T
    gc=-N[:,None]/ks*np.sin(tc)
    ec=N[:,None]/b.ea*np.cos(tc)
    rc=(v@b.check_d.T)/(b.L*b.check_j)
    peak=[]
    for z,col in [(b.rad,'plus_ue'),(-b.rad,'minus_ue')]:
        a0=1-z*kg
        val=a0+es-z*rot
        assert np.min(val)>0
        q['norm_'+col]=q[col]+1e6*((gg**2/(np.hypot(val,gg)+val))@b.sg)/(b.sg@a0)
        v0=1-z*b.check_k
        vc=v0+ec-z*rc
        peak.append(np.max(abs((ec-z*rc+gc**2/(np.hypot(vc,gc)+vc))/v0),axis=1))
    q['norm_peak']=np.maximum(*peak)
    return q

def path(r,d,ratio,N,k,n,steps):
    b=Beam(r,d,ratio,n,cfg)
    ea=b.ea
    ks=k*ea/(2*(1+float(r['nu'])))
    assert ea>ks>0
    v=np.zeros((len(N),b.size))
    seq=[]
    mx=np.zeros_like(N)
    mxnorm=mx.copy()
    residual=mx.copy()
    balance=mx.copy()
    margin=np.ones_like(N)
    for step in range(1,steps+1):
        p=N*(step/steps)
        # Effective compliance coefficient in angular equilibrium ONLY. EA stays positive.
        b.ea=1/(1/ea-1/ks)
        v,err,lb,_=b.solve(p,v)
        b.ea=ea
        q=observations(b,p,v,ks)
        balance=np.maximum(balance,np.abs(q['mid_balance_Nm']))
        residual=np.maximum(residual,err)
        margin=np.minimum(margin,lb)
        mx=np.maximum(mx,q['strain_peak'])
        mxnorm=np.maximum(mxnorm,q['norm_peak'])
        if step%(steps//4)==0:seq.append(q)
    q.update(peak_path=mx,norm_peak_path=mxnorm,residual_max=residual,min_tangent_bound=margin,
             max_mid_balance_Nm=balance,ref_fibre_offset=np.full(len(N),b.rad*b.gturn/b.g0))
    return seq

def solve_all():
    checks=[]
    for kind in kinds:
        records=[];conv=[]
        for member,r in source.items():
            N=np.array([controlled(r,ld) for ld in cfg['loads']])
            k=kappa(r,kind)
            for d,ratio in itertools.product(cfg['d'],cfg['ratios']['pilot']+cfg['ratios']['expanded']):
                seq=path(r,d,ratio,N,k,16,16)
                q=seq[-1]
                err={c:np.zeros_like(N) for c in channels}
                ok=np.ones(len(N),bool)
                for change,n,t in [('mesh8_16',8,16),('step8_16',16,8)]:
                    coarse=path(r,d,ratio,N,k,n,t)
                    details=[]
                    for i,ld in enumerate(cfg['loads']):
                        rec=dict(member=member,d=d,ratio=ratio,load=ld,contrast=change)
                        fail=[]
                        for col,sd in cfg['single_read_sd'].items():
                            delta=[abs(a[col][i]-b[col][i]) for a,b in zip(coarse,seq)]
                            rel=[dif/abs(h[col][i]) for dif,h in zip(delta,seq) if abs(h[col][i])>sd]
                            if max(delta)>=.1*sd or max(rel,default=0.)>=.01:fail.append(col)
                            if col in channels:err[col][i]+=delta[-1]
                            rec.update({col+'_end':delta[-1],col+'_max':max(delta),col+'_rel':max(rel,default='')})
                        rec.update(ok=int(not fail),failures='|'.join(fail))
                        ok[i]&=not fail
                        conv.append(rec)
                for i,ld in enumerate(cfg['loads']):
                    ref=kir[member,d,ratio,ld]
                    assert abs(N[i]-float(ref['N']))<1.e-8
                    selected=channels+extras+['peak_path','norm_peak_path','norm_plus_ue','norm_minus_ue','residual_max',
                        'min_tangent_bound','max_mid_balance_Nm','end_moment_Nm','transverse_N','ref_fibre_offset']
                    rec=dict(member=member,d=d,ratio=ratio,load=ld,N=N[i],mechanism=ref['mechanism'],family=ref['family'],kappa=k,
                        inside=int(q['peak_path'][i]<=.002),norm_inside=int(q['norm_peak_path'][i]<=.002),converged=int(ok[i]),
                        reaction_error_N=abs(q['reaction_N'][i]+N[i]),**{c:q[c][i] for c in selected})
                    rec.update({'grid_'+col:err[col][i] for col in channels})
                    records.append(rec)
        assert len(conv)==2640 and len(records)==1320 and set(map(key,records))==set(kir)
        assert all(np.isfinite(x) for v in records for x in v.values() if not isinstance(x,str))
        table(R/(kind+'_states.csv'),records)
        table(R/(kind+'_convergence.csv'),conv)
        mx=lambda c:max(abs(v[c]) for v in records)
        item=dict(model=kind,states=len(records),inside=sum(v['inside'] for v in records),conv_ok=sum(v['ok'] for v in conv),
            domain_flips=sum(v['inside']!=(kir[key(v)]['domain']=='inside') for v in records),
            norm_flips=sum(v['inside']!=v['norm_inside'] for v in records),
            max_norm_gap_ue=max(abs(v[c]-v['norm_'+c]) for v in records for c in ['plus_ue','minus_ue']),
            max_residual=mx('residual_max'),min_tangent=min(v['min_tangent_bound'] for v in records),
            max_end_moment_Nm=mx('end_moment_Nm'),max_mid_balance_Nm=mx('max_mid_balance_Nm'),
            max_rx_err_N=mx('reaction_error_N'),max_abs_ry_N=mx('transverse_N'))
        checks.append(item)
        print(item,flush=True)
    table(R/'convergence.csv',checks)
