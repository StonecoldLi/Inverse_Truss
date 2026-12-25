"""Symmetric finite-rotation Reissner beam with exact elimination of the surrounding axial spring.
Only the kinematic trial functions and gauge reference are imported from the original beam.
"""
def params(v,kind):
    if kind=='section':return .50110 if float(v['D'])==.114 else .50128
    m=1-2*float(v['t'])/float(v['D']);nu=float(v['nu'])
    assert kind=='cowper'
    return 6*(1+nu)*(1+m*m)**2/((7+6*nu)*(1+m*m)**2+(20+12*nu)*m*m)

def simulate(b,d,alpha,drive,envk,ks,steps):
    L=b.L;EA=b.ea;EI=b.ei
    u=EI/L**2
    ec=u/EA;sc=u/ks;zc=ec-sc
    k=envk*L/u
    B=len(drive)
    A=np.broadcast_to(b.K,(B,b.size,b.size)).copy()
    A[:,0,0]+=alpha/(1-d)
    v=np.zeros((B,b.size));z=np.zeros(B)
    worst=z.copy();err=z.copy();eq=z.copy();meq=z.copy();stability=np.ones(B)
    track=[];iteration=0
    for step in range(1,2*steps+1):
        frac=(steps-abs(step-steps))/steps
        load=drive*frac/u
        for it in range(10):
            rot=v@b.H.T
            t=b.t0+rot
            s=np.sin(t);c=np.cos(t)
            x0=-4*(np.sin(b.t0+rot*.5)*np.sin(rot*.5))@b.ds
            C=2*(ec*c*c+sc*s*s)@b.ds
            n=(load-k*x0)/(1+k*C)
            f=n*zc
            W=(s*(1+f[:,None]*c))@b.G.T
            res=(A@v[:,:,None])[:,:,0]+n[:,None]*W
            final=np.max(abs(res),axis=1)
            if np.max(final)<2e-12:break
            geo=n[:,None]*(c+f[:,None]*(c*c-s*s))
            mat=A+(b.G*geo[:,None,:])@b.H+(2*k/(1+k*C))[:,None,None]*W[:,:,None]*W[:,None,:]
            v-=np.linalg.solve(mat,res[:,:,None])[:,:,0]
        else:raise ArithmeticError((d,b.ratio,b.n,step,np.max(final)))
        iteration=max(iteration,it)
        err=np.maximum(err,final)
        N=n*u
        dx=L*(x0+n*C)
        dy=L*((2*np.cos(b.t0+rot/2)*np.sin(rot/2)+f[:,None]*c*s)@b.ds)
        eq=np.maximum(eq,abs(N+envk*dx-drive*frac))
        margin=1-abs(n)*(1+abs(f))*(b.s/L/np.pi)**2
        stability=np.minimum(stability,margin)
        # Internal moment at the symmetry plane equals left spring term plus N times current ordinate.
        M=alpha*EI/(L*(1-d))*v[:,0]
        meq=np.maximum(meq,abs(EI*(v@b.tip)-M-N*(dy+b.ratio*L)))
        bend=v@b.check_d.T/(L*b.check_j)
        ang=b.check_t+v@b.check_h.T
        local=ec*n[:,None]*np.cos(ang)
        gamma=-sc*n[:,None]*np.sin(ang)
        for off in [b.rad,-b.rad]:
            ref=1-off*b.check_k
            fibre=(local-off*bend)/ref
            norm=np.hypot(1+fibre,gamma/ref)-1
            worst=np.maximum(worst,np.max(np.maximum(abs(fibre),abs(norm)),axis=1))
        if step%(steps//4):continue
        stretch=ec*n*(np.cos(b.tg+v@b.Hg.T)@b.sg)
        curve=b.rad*(v@b.jump)
        p=1e6*(stretch-curve)/b.gp
        m=1e6*(stretch+curve)/b.gm
        track.append(dict(reaction_N=N,dx_mm=dx*1000,dy_mm=dy*1000,mid_mm=(dy+b.ratio*L)*1000,
             plus_ue=p,minus_ue=m,mean_ue=(p+m)/2,diff_ue=p-m,center_ue=stretch/b.g0*1e6,
             flex_ue=-curve/b.g0*1e6,rot_A=v[:,0].copy(),M_A=M))
    assert stability.min()>0 and eq.max()<1e-6 and meq.max()<.01,(stability.min(),eq.max(),meq.max())
    return track,dict(peak=worst,min_stability=stability,max_residual=err,eq_N=eq,moment_res_Nm=meq)
def main():
    orig=json.loads(take(P/'config.json').read_bytes())
    assert orig['gauge_projection_m']==cfg['gauge_m']
    ref={(int(v['member']),v['load'],float(v['d']),float(v['ratio'])):v for v in rows(take(V/'section_states.csv')) if v['family']=='actual'}
    sd=orig['single_read_sd']
    results=[];conv=[];gauges=[];issues=[];check=defaultdict(float)
    for m,e in env.items():
        if mode in ('interior','midpoint') and m!=322:continue
        src=specs[m]
        configs=[('fixed',0,1.,ld) for ld in loads]+[('coupled',a,z,ld) for a,z,ld in itertools.product(cfg['alpha'],cfg['scales'],loads)]
        if mode=='interior':
            configs=[('coupled',a,z,ld) for a,z,ld in itertools.product([.25,.5,2,4,7],cfg['scales'],['C06','WX'])]
        if mode=='midpoint':
            configs=[('coupled',a,z,ld) for a,z,ld in itertools.product([.125,.375,.75,1.5,3,5.5,8.5],[.99,1,1.01],['C06','WX'])]
        drive=np.array([float(e['N_'+ld])*z/(float(e['leverage']) if kind=='coupled' else 1) for kind,a,z,ld in configs])
        envk=np.array([float(e['env']) if kind=='coupled' else 0. for kind,a,z,ld in configs])
        al=np.array([a for kind,a,z,ld in configs])
        for rate in cfg['abs_bow']:
            beams={j:Beam(src,0.,rate,j,orig) for j in [8,16]}
            b=beams[16]
            gauges.append(dict(member=m,abs_bow=rate,plus_mm=b.gp*1000,minus_mm=b.gm*1000,center_mm=b.g0*1000,
                               offset=b.rad*b.gturn/b.g0,arc_m=b.s,mass_kg=b.beam_mass))
            for d in cfg['d']:
                for j in beams.values():
                    j.ea=float(src['E'])*float(src['A'])*(1-d)
                    j.ei=float(src['E'])*float(src['I'])*(1-d)
                for shear in ('section','cowper'):
                    kapp=params(src,shear)
                    ks=kapp*b.ea/(2*(1+float(src['nu'])))
                    seq,test=simulate(b,d,al,drive,envk,ks,16)
                    full=seq[3]
                    error={k:np.zeros(len(configs)) for k in sd}
                    ok_all=np.ones(len(configs),bool)
                    for kind,mesh,steps in [('mesh',8,16),('step',16,8)]:
                        other,_=simulate(beams[mesh],d,al,drive,envk,ks,steps)
                        absmax=np.zeros(len(configs));relmax=absmax.copy()
                        for k,tol in sd.items():
                            a=np.stack([q[k] for q in seq]);v=np.stack([q[k] for q in other])
                            gap=abs(a-v)
                            error[k]+=gap[3]
                            absmax=np.maximum(absmax,gap.max(axis=0)/tol)
                            relmax=np.maximum(relmax,np.where(abs(a)>tol,gap/np.maximum(abs(a),tol),0).max(axis=0))
                        ok=(absmax<.1)&(relmax<.01)
                        ok_all&=ok
                        for i,(scheme,a,z,ld) in enumerate(configs):
                            conv.append(dict(member=m,abs_bow=rate,d=d,shear=shear,scheme=scheme,alpha=a,factor=z,load=ld,
                                contrast=kind,stations=8,max_sd=absmax[i],max_rel=relmax[i],ok=int(ok[i])))
                    for i,(scheme,a,z,ld) in enumerate(configs):
                        unload=max(abs(seq[-1][k][i])/tol for k,tol in sd.items() if k!='mid_mm')
                        assert unload<1e-6
                        ok=ok_all[i] and test['peak'][i]<=.002
                        out=dict(member=m,load=ld,scheme=scheme,alpha=a,factor=z,d=d,abs_bow=rate,shear=shear,kappa=kapp,
                            drive_N=drive[i],Kenv=envk[i],rotation_k=a*float(e['EI_L']),N0=e['N_'+ld],valid=int(ok),zero_max_sd=unload,
                            **{k:v[i] for k,v in test.items()},**{k:v[i] for k,v in full.items()},**{'grid_'+k:v[i] for k,v in error.items()})
                        results.append(out)
                        if not ok:issues.append(dict(id=len(results),reason='convergence' if not ok_all[i] else 'domain'))
                        if scheme=='fixed' and shear=='section':
                            refrow=ref[m,ld,d,rate]
                            for k in sd:
                                if k=='reaction_N':continue
                                check[k]=max(check[k],abs(out[k]-float(refrow[k])))
                        if not rate:
                            expected=float(e['N_'+ld])*z*(1-d)/(1-d*float(e['leverage'])) if scheme=='coupled' else drive[i]
                            assert abs(expected-out['reaction_N'])<1e-6
        print(m,len(results),'issues',len(issues),flush=True)
    if mode=='midpoint':
        assert len(results)==1512 and len(conv)==3024
        table('midpoint.csv',results);table('midpoint_convergence.csv',conv)
        table('midpoint_failures.csv',issues,['id','reason'])
        return
    if mode=='interior':
        assert len(results)==1800 and len(conv)==3600
        table('joint_extra.csv',results);table('extra_convergence.csv',conv)
        table('extra_failures.csv',issues,['id','reason'])
        return
    assert len(results)==9216 and len(conv)==18432
    assert max(check.values())<1e-5
    table('states.csv',results);table('convergence.csv',conv);table('gauges.csv',gauges)
    table('failures.csv',issues,['id','reason'])
    summary=dict(rows=len(results),constraints=len(conv),failed=len(issues),max_abs_grid_sd=max(q['max_sd'] for q in conv),
        max_relative=max(q['max_rel'] for q in conv),max_zero_sd=max(q['zero_max_sd'] for q in results),peak=max(q['peak'] for q in results),
        max_residual=max(q['max_residual'] for q in results),eq_N=max(q['eq_N'] for q in results),
        moment_Nm=max(q['moment_res_Nm'] for q in results),min_stability=min(q['min_stability'] for q in results),old_pinned_max=dict(check))
    dump('solver.json',summary)
    print(summary)
