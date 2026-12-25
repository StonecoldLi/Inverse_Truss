"""Local cross-program diagnostic, performed after seeing the original 322 comparison."""
import re
from itertools import combinations
def rk(r):return (r['member'],float(r['d']),float(r['ratio']),r['load'])
def shear_run(r,d,s,ks,loads,n):
    b=Beam(r,d,s,n,matrix)
    # In the deformed section basis, axial strain N cos(t)/EA, shear -N sin(t)/Ks.
    # The bending equation sees axial compliance minus transverse compliance.
    v=np.zeros((len(loads),b.size))
    ea=b.ea
    b.ea=1/(1/ea-1/ks)
    for k in range(1,17):v,_,_,_=b.solve(loads*(k/16),v)
    b.ea=ea
    fields=b.observe(loads,v)
    t=b.t0+v@b.H.T
    gamma=-(loads/ks)[:,None]*np.sin(t)
    fields['dy_mm']+=b.L*1000*((gamma*np.cos(t))@b.ds)
    fields['dx_mm']-=2*b.L*1000*((gamma*np.sin(t))@b.ds)
    return fields
def commercial(lookup):
    ts=time.perf_counter()
    receipt=json.loads(Path('ansys/summary.json').read_bytes())
    assert receipt['rows']==30 and receipt['unique']==12 and receipt['steps']==480 and not receipt['failure_count']
    document=Path('ansys/beam2/solve.out').read_text(encoding='latin1')
    coeffs=[float(x) for x in re.findall(r'Shear Correction-xy\s+=\s+([0-9.E+\-]+)',document)]
    assert len(coeffs)>=30 and set(coeffs)=={.50110}
    corr=coeffs[0]
    spec=members[0]
    assert spec['member']=='322'
    cs=[r for r in read('ansys/extracted.csv') if r['segments']=='64']
    tests=[]
    apdl={}
    for (d,s,shear),cases in group(cs,['d','ratio','shear']).items():
        loads=np.array([float(c['N']) for c in cases])
        ea=float(spec['E'])*(1-float(d))*float(spec['A'])
        ks=100*ea if shear=='100EA' else ea*corr/2/(1+float(spec['nu']))
        coarse,final=[shear_run(spec,float(d),float(s),ks,loads,n) for n in (8,16)]
        for j,c in enumerate(cases):
            q=rk(c)
            if shear=='default':apdl[q]=c
            for z in ('dy_mm','dx_mm','plus_ue','minus_ue','diff_ue','mean_ue'):
                fe=float(lookup[q][z])
                ans=float(c[z])
                ext=final[z][j]
                tests.append(dict(case=c['case'],load=c['load'],ratio=s,d=d,shear=shear,ks_N=ks,
                    channel=z,no_shear=fe,with_shear=ext,ansys64=ans,err0=abs(fe-ans),err1=abs(ext-ans),
                    mesh_diff=abs(ext-coarse[z][j]),abs_limit=.1*sd[z],
                    shear_ok=int(abs(ext-ans)<.1*sd[z] and (abs(ans)<=sd[z] or abs(ext-ans)<.01*abs(ans)))))
    table('shear_check.csv',tests)
    assert len(apdl)==12 and len(tests)==108
    margin=[]
    for r in read('contrasts.csv'):
        if rk(r) not in apdl or float(r['d'])!=.25 or float(r['ratio'])!=.002:continue
        ids={'H':(0,0),'M':(.25,0),'B':(0,.002),'BM':(.25,.002)}
        a,b=[('322',*ids[h],r['load']) for h in r['pair'].split('_')]
        for ch in [u['channel'] for u in read('measurement.csv')]:
            def value(x):
                return float(x[ch]) if ch!='mid_mm' else float(x['dy_mm'])+float(x['ratio'])*float(spec['L'])*1000
            bound=float(r[ch+'_bound'])
            delta=value(apdl[b])-value(apdl[a])
            old=float(r[ch+'_delta'])
            budget=sum(abs(value(apdl[z])-value(lookup[z])) for z in [a,b])
            assert int(abs(old)>bound)==int(r[ch])
            margin.append(dict(load=r['load'],pair=r['pair'],quantity=ch,primary=old,ansys64=delta,bound=bound,
                summed_model_gap=budget,pass_base=int(r[ch]),pass_ansys=int(abs(delta)>bound),
                pass_guarded=int(abs(old)>bound+budget)))
    table('model_margins.csv',margin)
    assert len(margin)==126
    timing('shear_check',ts,36)
    return dict(kappa=corr,verdict_pairs=len(margin),separated=sum(t['pass_base'] for t in margin),
        changed=sum(t['pass_base']!=t['pass_ansys'] for t in margin),guarded=sum(t['pass_guarded'] for t in margin),
        matched_shear_max_dy=max(t['err1'] for t in tests if t['channel']=='dy_mm' and t['shear']=='default'),
        shear_OK=sum(t['shear_ok'] for t in tests))
def main():
    assert sha('crosscheck.md')
    data=read('pilot.csv')+read('expanded.csv')
    lookup={rk(t):t for t in data}
    assert len(lookup)==len(data)==1320
    result=chart={}
    runs=read('pilot_ramps.csv')+read('expanded_ramps.csv')
    mesh={rk(r)+(int(r['mesh']),int(r['steps'])):r for r in runs}
    tests=read('pilot_convergence.csv')+read('expanded_convergence.csv')
    assert len(tests)==5280 and len(mesh)==6600
    contrast={'mesh4_8':(4,16,8,16),'mesh8_16':(8,16,16,16),'step4_8':(16,4,16,8),'step8_16':(16,8,16,16)}
    for t in tests:
        i,j,k,l=contrast[t['contrast']]
        for c,noise in sd.items():
            lo=float(mesh[rk(t)+(i,j)][c])
            hi=float(mesh[rk(t)+(k,l)][c])
            err=abs(hi-lo)
            assert float(t[c+'_end'])==err and err<=float(t[c+'_max'])<noise*.1
            assert not t[c+'_rel'] or float(t[c+'_rel'])<.01
    chart.update(ramps=len(mesh),grid_test_columns=len(tests)*len(sd))
    ode=read('ode/pilot_deltas.csv')+read('ode/expanded_deltas.csv')
    assert len(ode)==len(lookup) and set(map(rk,ode))==set(lookup)
    assert all(all(r[k]=='1' for k in r if k.startswith('ok_')) for r in ode)
    for p in read('pilot_properties.csv')+read('expanded_properties.csv'):
        r=next(x for x in members if x['member']==p['member'])
        e=float(r['E'])*(1.-float(p['d']))
        assert abs(float(p['EA_N'])-e*float(r['A']))<1e-6
        assert abs(float(p['EI_Nm2'])-e*float(r['I']))<1e-6
        assert abs(float(p['mass_kg'])-float(r['rho'])*float(r['A'])*float(p['natural_length']))<1e-8
        leg=float(p['g_axis_mm'])
        for loadname in matrix['loads']:
            t=lookup[rk(dict(p,load=loadname))]
            x,y=[float(p['g_'+z+'_mm'])*float(t[z+'_ue'])/leg for z in ('plus','minus')]
            assert abs((x+y)/2-float(t['center_ue']))<1e-7
            assert abs((x-y)/2-float(t['flex_ue']))<1e-7
            assert t['beta']=='' if float(t['N'])>=0 else abs(float(t['beta'])+float(t['N'])/float(p['Pcr_N']))<1e-14
            assert (float(t['peak_path'])<=.002)==(t['domain']=='inside')
    assert len(read('failures.csv'))==sum(r['domain']!='inside' for r in data)
    raw=read('contrasts.csv')
    qs=read('quartets.csv')
    by=group(raw,idx)
    assert len(qs)==len(by)==800 and len(raw)==4800
    for q in qs:
        arms=by[tuple(q[k] for k in idx)]
        assert {a['pair'] for a in arms}=={'_'.join(x) for x in combinations(['H','M','B','BM'],2)}
        for col in ('valid','mean_diff','two_sides','increments','with_direct'):
            assert int(q[col])==int(all(r[col]=='1' for r in arms))
    stats=[]
    for (fam,denom),g in group(read('bow_effect.csv'),['family','denom']).items():
        assert len(g)==(32 if fam=='actual' else 48)
        t=dict(family=fam,denom=denom,all_signed=len(g),positive=len(g)//2,eligible=sum(int(r['valid']) for r in g))
        for c in ('dx_mm','dy_mm','mid_mm','mean_ue','diff_ue','increments'):
            t[c]=sum(int(r[c]) for r in g)
            assert t[c]==2*sum(int(r[c]) for r in g if float(r['ratio'])>0.)
        stats.append(t)
    table('bow_summary.csv',stats)
    chart.update(ode_rows=len(ode),actual=len(read('actual.csv')),controlled=len(read('controlled.csv')),
        limits=len(read('failures.csv')),quartets=len(qs),cross_program=commercial(lookup))
    save('audit.json',result)
    return result
