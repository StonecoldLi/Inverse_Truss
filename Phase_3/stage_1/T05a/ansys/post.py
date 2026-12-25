"""Read-only verification of original solver exports and matched pilot records."""
import re
def get(kind,tag,shape):
    x=np.loadtxt(D/(kind+tag+'.txt'))
    assert x.shape==shape and np.isfinite(x).all(),(kind,tag)
    if kind in ['field','meas']:assert np.array_equal(x[:,0],np.arange(1,len(x)+1))
    return x

def gauge(s,a,vals):
    # Material chord coordinate, clipped to X=L/2 +/- 0.05 m. 
    # Native SMISC,7/20 and 9/22 at element ends = centroid strain and curvature increment.
    L=s['L'];R0=s['D']*.5;r=s['ratio'];x,y=a[:,1:3].T
    xa=L*.5-.05;xb=L*.5+.05
    sa=np.maximum(x[:-1],xa);sb=np.minimum(x[1:],xb)
    dl=np.maximum(sb-sa,0)*np.hypot(np.diff(x),np.diff(y))/np.diff(x)
    v=np.clip((.5*(sa+sb)-x[:-1])/np.diff(x),0,1)
    m=float(dl@((1-v)*vals[:,1]+v*vals[:,2]))
    b=float(dl@((1-v)*vals[:,3]+v*vals[:,4]))
    # Smooth unloaded fibre references are common to the two beam discretizations.
    u,w=np.polynomial.legendre.leggauss(24)
    def slope(X):return r*np.pi*np.cos(np.pi*X/L)
    S=.05*float(w@np.hypot(1.,slope(L*.5+.05*u)))
    dTheta=np.arctan(slope(xb))-np.arctan(slope(xa))
    S1=S-R0*dTheta;S2=S+R0*dTheta
    p=1.e6*(m-R0*b)/S1
    q=1.e6*(m+R0*b)/S2
    return dict(plus_ue=p,minus_ue=q,mean_ue=(p+q)/2,diff_ue=p-q,
                axial_int_m=m,curvature_int_rad=b,initial_plus_mm=S1*1000,initial_minus_mm=S2*1000)

def read_case(s,block):
    tag=s['case'];n=s['segments'];N=s['N'];L=s['L'];r=s['ratio']
    assert block.count('FINISH SOLUTION PROCESSING')==1
    assert block.count('EXIT THE ANSYS POST1 DATABASE PROCESSOR')==1
    assert re.search('NONLINEAR GEOMETRIC EFFECTS .+ON',block)
    assert [int(q) for q in re.findall(r'LOAD STEP\s+1\s+SUBSTEP\s+(\d+)\s+COMPLETED',block)]==list(range(1,17))
    fixed=re.findall(r'(?m)^[ \t]+(\d+)\s+(U[XYZ]|ROT[XYZ])\s+0\.00000000\s+0\.00000000[ \t]*$',block)
    expected={(str(i),k) for i in range(1,n+2) for k in ('UZ','ROTX','ROTY')}|{('1','UX'),('1','UY'),(str(n+1),'UY')}
    assert len(fixed)==len(expected) and set(fixed)==expected,(tag,len(fixed),expected-set(fixed))
    loads=re.findall(r'(?m)^[ \t]+(\d+)\s+([FM][XYZ])\s+([\d.E+\-]+)\s+0\.00000000[ \t]*$',block)
    assert len(loads)==1 and loads[0][0]==str(n+1) and loads[0][1]=='FX' and abs(float(loads[0][2])-N)<.001
    inp=get('hash',tag,(2,5))
    E,rho,A,I,shear=inp[0]
    assert np.allclose([E,rho,shear],[s['E'],s['rho'],s['shear_override']],rtol=1e-11,atol=1e-12)
    assert np.allclose(inp[1],[188,1,3,n,N],rtol=1.e-12,atol=1.e-12)
    assert abs(A/s['A']-1)<1e-6 and abs(I/s['I']-1)<1e-6
    T,step,RX,RY,BY=get('end',tag,(5,))
    assert (T,step)==(1.,16.)
    a=get('field',tag,(n+1,6))
    x,y,ux,uy,rz=a[:,1:].T
    assert np.allclose(x,np.linspace(0,L,n+1),rtol=0.,atol=1.e-13)
    assert np.allclose(y,r*L*np.sin(np.pi*x/L),rtol=0.,atol=1.e-13)
    assert ux[0]==uy[0]==uy[-1]==0
    meas=get('meas',tag,(n,5))
    obs=gauge(s,a,meas)
    if r>0:
        assert np.sign(uy[n//2])==np.sign(-N)==np.sign(obs['diff_ue'])==np.sign(rz[0])
    else:
        assert np.max(np.abs(uy))<1e-9 and abs(obs['diff_ue'])<1e-4
    err=max(abs(RX+N),abs(RY),abs(BY))
    tol=max(.001,1.e-6*abs(N))
    return dict(**s,steps=int(step),A_actual=A,I_actual=I,EA_actual=E*A,EI_actual=E*I,
        mass_polyline_kg=rho*A*sum(np.hypot(np.diff(x),np.diff(y))),constraints=len(fixed),load_X_N=inp[1,4],
        RA_x=RX,RA_y=RY,RB_y=BY,reaction_error_N=err,reaction_tolerance_N=tol,reaction_ok=int(err<=tol),
        dx_mm=1000*ux[-1],dy_mm=1000*uy[n//2],**obs)
def key(v):return (v['member'],float(v['d']),float(v['ratio']),v['load'])
def compare(specs):
    solver=(D/'solve.out').read_text(encoding='latin1')
    for pat in ['2021 R2','ANSYS RUN COMPLETED','SINGLE PROCESS WITH SINGLE THREAD REQUESTED']:
        assert pat in solver
    assert '*** ERROR ***' not in solver and '*** FATAL ***' not in solver
    marks=list(re.finditer(r'(?m)^[ \t]*(T05ASTART|T05AEND) (\d\d)[ \t]*$',solver))
    assert [m.groups() for m in marks]==[(x,s['case']) for s in specs for x in ['T05ASTART','T05AEND']]
    fields=[read_case(s,solver[marks[2*i].end():marks[2*i+1].start()]) for i,s in enumerate(specs)]
    want=set(map(key,specs))
    assert len(fields)==30 and len(want)==12
    refs=[v for v in rows(REF) if key(v) in want]
    assert len(refs)==len(want) and {key(v) for v in refs}==want
    by={key(v):v for v in refs}
    base={key(v):v for v in fields if v['segments']==64 and v['shear']=='default'}
    assert set(base)==want
    vals=[];small=[];metrics=['dx_mm','dy_mm','plus_ue','minus_ue','mean_ue','diff_ue']
    for v in fields:
        p=by[key(v)]
        assert float(p['mesh'])==float(p['steps'])==16 and abs(float(p['N'])-v['N'])<1.e-7
        for a in metrics:
            x=v[a];ref=float(p[a])
            rel=abs(x-ref)/abs(ref) if abs(ref)>1e-8 else ''
            vals.append(dict(case=v['case'],member=v['member'],segments=v['segments'],shear=v['shear'],
                ratio=v['ratio'],d=v['d'],load=v['load'],N=v['N'],metric=a,
                mapdl=x,reference=ref,signed_difference=x-ref,abs_difference=abs(x-ref),
                abs_relative=rel,delta_to_MAPDL64_default=x-base[key(v)][a]))
        if v['segments']==16:
            first=get_from_previous(v)
            small.append(dict(case=v['case'],max_displacement_change_mm=1000*np.max(np.abs(first[0]-first[1])),
                              max_reaction_change_N=float(np.max(np.abs(first[2]-first[3])))))
    maxima=[]
    for n,model in [(16,'default'),(64,'default'),(64,'100EA')]:
        for m in metrics:
            sub=[v for v in vals if (v['segments'],v['shear'],v['metric'])==(n,model,m)]
            rel=[v for v in sub if v['abs_relative']!='']
            peak=max(sub,key=lambda v:v['abs_difference'])
            maxima.append(dict(segments=n,shear=model,metric=m,rows=len(sub),nonzero=len(rel),
                max_abs=peak['abs_difference'],max_abs_case=peak['case'],max_relative=max(v['abs_relative'] for v in rel),
                max_relative_case=max(rel,key=lambda v:v['abs_relative'])['case'],
                max_abs_delta_to_MAPDL64_default=max(abs(v['delta_to_MAPDL64_default']) for v in sub)))
    fail=[dict(case=v['case'],reason='reaction over tolerance') for v in fields if not v['reaction_ok']]
    table(R/'extracted.csv',fields)
    table(R/'compare.csv',vals)
    table(R/'maxima.csv',maxima)
    table(R/'repeat16.csv',small)
    table(R/'failures.csv',fail,['case','reason'])
    summary=dict(rows=len(fields),unique=len(want),steps=sum(v['steps'] for v in fields),
        comparison_rows=len(vals),failure_count=len(fail),max_reaction_error_N=max(v['reaction_error_N'] for v in fields),
        max_area_rel=max(abs(v['A_actual']/v['A']-1) for v in fields),
        max_I_rel=max(abs(v['I_actual']/v['I']-1) for v in fields),
        max_old_new_mm=max(v['max_displacement_change_mm'] for v in small),
        max_old_new_N=max(v['max_reaction_change_N'] for v in small))
    dump(R/'summary.json',summary)
    print(summary)

def get_from_previous(v):
    # These first 12 models converged before the failed substep at 64 segments.
    old=json.loads((R/'beam1_receipt.json').read_bytes())
    assert old['exit']==1 and sha(R/'beam1_deck.py.txt')==old['input_hashes']['deck.py']
    pair=[]
    for k in ('field','end'):
        f=k+v['case']+'.txt'
        assert sha(R/'beam1'/f)==old['raw'][f][1]
        a=np.loadtxt(R/'beam1'/f);b=np.loadtxt(D/f)
        if k=='field':pair.extend([a[:,3:5],b[:,3:5]])
        else:pair.extend([a[2:],b[2:]])
    return pair
