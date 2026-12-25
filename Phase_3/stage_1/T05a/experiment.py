"""Run with run.py. One batch contains all ten loads for one section, E and signed imperfection."""
def ctrl(r):
    return np.array([float(r['N_'+k]) for k in matrix['loads'][:4]]+
        [sign*b*float(r['Pcr']) for b in matrix['controlled_beta'] for sign in (-1,1)])
def assess(a,b):
    # Each column is a different load, all rows use the same sign convention.
    details={}
    for name,s in sd.items():
        delta=abs(a[name]-b[name])
        active=abs(b[name])>s
        rel=delta/np.where(active,abs(b[name]),1.)
        ok=(delta<s*.1)&(~active|(rel<.01))
        details[name]=(delta,np.where(active,rel,-1.),ok)
    return details
def initial(b,n):
    return np.zeros((n,b.size))
def run_path(b,loads,k):
    v=initial(b,len(loads))
    points=[]
    res=np.zeros(len(loads))
    margin=np.ones(len(loads))
    it=0
    path_max=np.zeros(len(loads))
    for i in range(1,k+1):
        N=loads*(i/k)
        v,err,lb,ii=b.solve(N,v)
        it=max(it,ii)
        margin=np.minimum(margin,lb)
        res=np.maximum(res,err)
        values=b.observe(N,v)
        path_max=np.maximum(path_max,values['strain_peak'])
        if (i*4)%k==0:
            points.append(values)
    assert len(points)==4
    return points,res,margin,it,path_max
def label(d,s):return ('BM' if d else 'B') if s else ('M' if d else 'H')
def main():
    if stage=='expanded':
        pilot=json.loads(Path('pilot_checks.json').read_bytes())
        assert pilot['endpoints']==600 and not pilot['failed'] and pilot['sha']==sha('pilot.csv')
        assert all(sha(p)==h for p,h in pilot['inputs'].items())
    out=[]
    conv=[]
    traces=[]
    history=[]
    properties=[]
    keys=set()
    worst=defaultdict(float)
    total_iters=0
    tally=Counter()
    failures=[]
    for r in members:
        loads=ctrl(r)
        for d in matrix['d']:
            for s in matrix['ratios'][stage]:
                key=dict(member=r['member'],d=d,ratio=s)
                pcr=float(r['Pcr'])*(1-d)
                seq={}
                for n in matrix['mesh']:
                    ts=time.perf_counter()
                    b=Beam(r,d,s,n,matrix)
                    timing('assemble_'+str(n),ts,1)
                    for k in matrix['steps']:
                        ts=time.perf_counter()
                        try:points,res,lb,it,peak=run_path(b,loads,k)
                        except ArithmeticError as err:
                            save(logs/'stopped.json',dict(**key,n=n,k=k,reason=str(err)))
                            raise
                        total_iters+=len(loads)*k
                        timing('ramp_%d_%d'%(n,k),ts,len(loads))
                        seq[n,k]=points
                        if n!=16 and k!=16:continue
                        last=points[-1]
                        for j,(name,N) in enumerate(zip(matrix['loads'],loads)):
                            row=dict(**key,load=name,N=N,mesh=n,steps=k,residual=res[j],lb=lb[j],
                                iterations_max_batch=it,peak_path=peak[j],**{z:a[j] for z,a in last.items()})
                            traces.append(row)
                            if (n,k)!=(16,16):continue
                            q=tuple(row[z] for z in idx)
                            assert q not in keys
                            keys.add(q)
                            tag='strain_limit' if peak[j]>matrix['cutoff_abs_fiber'] else 'inside'
                            err_react=abs(N+row['reaction_N'])
                            err_vertical=abs(row['transverse_N'])
                            em=abs(row['end_moment_Nm'])
                            err_mid=abs(row['mid_balance_Nm'])
                            for z,v in zip(['axial_error_N','transverse_N','end_moment_Nm','mid_balance_Nm','residual','peak'],[err_react,err_vertical,em,err_mid,res[j],peak[j]]):
                                worst[z]=max(worst[z],float(v))
                            if max(err_react,err_vertical)>=5 or max(em,err_mid)>=.5:
                                failures.append(dict(**key,load=name,problem='equilibrium'))
                            if not s:
                                assert abs(row['dy_mm'])<1e-9 and abs(row['dx_mm']-N*b.L/b.ea*1000)<1e-8
                                assert max(abs(row[z]-N/b.ea*1e6) for z in ('plus_ue','minus_ue'))<1e-7
                            out.append(dict(**row,mechanism=label(d,s),family='actual' if j<4 else 'controlled',
                                beta0=-N/float(r['Pcr']) if N<0 else '',beta=-N/pcr if N<0 else '',
                                Pcr_used=pcr,domain=tag,axial_error_N=err_react))
                properties.append(dict(**key,group=label(d,s),L=b.L,natural_length=b.s,g_plus_mm=b.gp*1000,
                    g_minus_mm=b.gm*1000,g_axis_mm=b.g0*1000,EA_N=b.ea,EI_Nm2=b.ei,mass_kg=b.beam_mass,
                    delta_mass_kg=b.beam_mass-float(r['mass_straight_kg']),Pcr_N=pcr))
                # Compare coincident 25%,50%,75%,100% stations. Keep the final-error term separately.
                for tag,lo,hi in [('mesh4_8',(4,16),(8,16)),('mesh8_16',(8,16),(16,16)),
                                  ('step4_8',(16,4),(16,8)),('step8_16',(16,8),(16,16))]:
                    tests=[assess(a,c) for a,c in zip(seq[lo],seq[hi])]
                    for j,name in enumerate(matrix['loads']):
                        z=dict(**key,load=name,contrast=tag)
                        failed=[]
                        for col in sd:
                            dif=[trial[col][0][j] for trial in tests]
                            rel=max(trial[col][1][j] for trial in tests)
                            ok=all(trial[col][2][j] for trial in tests)
                            z[col+'_end']=dif[-1]
                            z[col+'_max']=max(dif)
                            z[col+'_rel']=rel if rel>=0 else ''
                            if not ok:failed.append(col)
                        z.update(ok=int(not failed),exceptions='|'.join(failed))
                        conv.append(z)
                        if failed and tag.endswith('8_16'):
                            failures.append(dict(**key,load=name,problem=tag+'/'+'|'.join(failed)))
                        tally[tag]+=int(not failed)
                # Force cycle through the two original endpoints followed by unload to zero.
                names=matrix['loads']
                pairs=matrix['force_pairs']
                ia,ib=([names.index(pair[j]) for pair in pairs] for j in (0,1))
                v=initial(b,len(pairs))
                prev=np.zeros(len(pairs))
                ts=time.perf_counter()
                for knot,(idset,next_N) in enumerate([(ia,loads[ia]),(ib,loads[ib]),(None,np.zeros(len(pairs)))],1):
                    for step in range(1,17):
                        N=prev+(next_N-prev)*(step/16)
                        v,err,mb,ii=b.solve(N,v)
                    prev=next_N
                    values=b.observe(next_N,v)
                    total_iters+=16*len(pairs)
                    for j,pair in enumerate(pairs):
                        err_sd=0.
                        for z,unit in sd.items():
                            expected=seq[16,16][-1][z][idset[j]] if idset else (b.L*s*1e3 if z=='mid_mm' else 0.)
                            err_sd=max(err_sd,abs(values[z][j]-expected)/unit)
                        if err_sd>=.1:failures.append(dict(**key,load='/'.join(pair),problem='cycle'))
                        history.append(dict(**key,a=pair[0],b=pair[1],knot=knot,N=next_N[j],
                            reaction_N=values['reaction_N'][j],dy_mm=values['dy_mm'][j],diff_ue=values['diff_ue'][j],
                            dx_mm=values['dx_mm'][j],error_sd=err_sd))
                timing('cycle16',ts,len(pairs))
        print('finished',stage,r['member'],len(out),flush=True)
    n0=len(matrix['ratios'][stage])*len(matrix['d'])*len(members)*len(matrix['loads'])
    assert n0==len(keys)==len(out) and len(conv)==4*n0 and len(traces)==5*n0
    for suffix,rows in [('_properties',properties),('_ramps',traces),('_convergence',conv),('_cycles',history),('',out)]:
        table(stage+suffix+'.csv',rows)
    table(stage+'_failures.csv',failures,['member','d','ratio','load','problem'])
    report=dict(endpoints=len(out),failed=len(failures),inside=sum(r['domain']=='inside' for r in out),
        minima_stability=min(r['lb'] for r in out),convergence=dict(tally),limits=dict(worst),steps_total=total_iters,
        cycle_max_sd=max(h['error_sd'] for h in history),sha=sha(stage+'.csv'),
        inputs={p:sha(p) for p in ['plan.md','config.json','source/specimens.csv','run.py','beam.py','experiment.py']})
    save(stage+'_checks.json',report)
    assert not failures,failures[:5]
    return report
