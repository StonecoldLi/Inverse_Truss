"""Additional, targeted physical checks. The native APDL deck and postprocessing adapt the prior T05a/ansys code."""
@contextlib.contextmanager
def shortpath():
    assert D.is_dir() and D.resolve()==D
    app=str(Path(os.environ['SystemRoot'])/'System32/subst.exe')
    def query(letter):
        buf=ctypes.create_unicode_buffer(32768)
        return buf.value if ctypes.windll.kernel32.QueryDosDeviceW(letter,buf,len(buf)) else ""
    drive=next(chr(n)+':' for n in range(90,69,-1) if not query(chr(n)+':'))
    def subst(p):
        subprocess.run([app,drive,p],check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(R))
    orig=query(drive)
    target=Path(drive+'/'+D.name)
    try:
        assert orig and target.samefile(D)
        info.update(short_path=str(target),short_target=orig)
        yield target
    finally:
        assert orig and orig==query(drive) and target.samefile(D)
        subst('/D')
        assert not query(drive)
        info['released']=True
def raw():
    return {p.name:[p.stat().st_size,sha(p)] for p in sorted(D.iterdir()) if p.is_file()}
def batch(deck):
    exe=Path(os.environ['AWP_ROOT212'])/'ansys/bin/winx64/ansys212.exe'
    assert sha(exe)=='6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad'
    cmd=[str(exe),'-b','-smp','-np','1','-j','tb05','-i','input.dat','-o','solve.out']
    D.mkdir(exist_ok=False)
    save(D/'input.dat',deck)
    info.update(command=cmd,exe_sha=sha(exe),started=now().isoformat())
    with shortpath() as cwd,(D/'launcher.txt').open('xb') as f:
        t=time.perf_counter()
        ret=subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,
            env=dict(os.environ,TMP=str(cwd),TEMP=str(cwd),ANSYS_LOCK='ON'),
            creationflags=subprocess.CREATE_NO_WINDOW,timeout=600)
        info.update(mapdl_seconds=time.perf_counter()-t,exit=ret.returncode)
    record=dict(operation=mode,folder=name,command=cmd,exe_sha=sha(exe),raw=raw(),exit=ret.returncode,
                input_hashes=info['sources'],start=info['started'],seconds=info['mapdl_seconds'])
    dump(R/(name+'_receipt.json'),record)
    print(name,'MAPDL',ret.returncode,info['mapdl_seconds'])
    assert ret.returncode==0
    s=(D/'solve.out').read_text(encoding='latin1')
    assert '2021 R2' in s and 'ANSYS RUN COMPLETED' in s and 'SINGLE PROCESS WITH SINGLE THREAD REQUESTED' in s
    assert '*** ERROR ***' not in s and '*** FATAL ***' not in s
    return s

def num(x):return format(float(x),'.16g')
def generate(vv):
    by={v['member']:v for v in vv}
    conditions=[]
    for m,load,r,d0 in [('233','C06',.02,.25),('47','C15',.02,.25),('127','C15',.02,.25),
                       ('47','C06',.005,.25),('127','T05',.001,.1)]:
        v=by[m]
        assert v['tag']=='dev_C2_S1_01'
        N={'C06':float(v['N_C06']),'C15':-.15*float(v['Pcr']),'T05':.05*float(v['Pcr'])}[load]
        for n in (32,64,128):
            for ratio,d,mechanism in [(0.,0.,'H'),(0.,d0,'M'),(r,0.,'B'),(r,d0,'BM')]:
                conditions.append(dict(member=m,segments=n,shear='default',ratio=ratio,d=d,load=load,N=N,mechanism=mechanism))
    assert len(conditions)==60
    specs=[];text=[]
    for k,c in enumerate(conditions,1):
        v=by[c['member']]
        L,D0,t,E,rho,nu,A,I,Pcr=[float(v[k]) for k in 'L D t E rho nu A I Pcr'.split()]
        assert np.allclose([math.pi*(D0**2-(D0-2*t)**2)/4,math.pi*(D0**4-(D0-2*t)**4)/64,math.pi**2*E*I/L**2],[A,I,Pcr],rtol=1e-12,atol=0)
        tag=f'{k:02d}'
        n=c['segments'];E1=E*(1-c['d']);r=c['ratio']
        high=c['shear']=='100EA'
        shear=100*E1*A if high else 0.
        spec=dict(case=tag,**c,L=L,D=D0,t=t,E=E1,nu=nu,rho=rho,A=A,I=I,shear_override=shear)
        specs.append(spec)
        q=['FINISH','/CLEAR,NOSTART','/GOPR',f'/COM,T05ASTART {tag}',
           '/PREP7','/UNITS,SI','ET,1,BEAM188','KEYOPT,1,2,1','KEYOPT,1,3,3',
           'MP,EX,1,'+num(E1),'MP,PRXY,1,'+num(nu),'MP,DENS,1,'+num(rho),
           'SECTYPE,1,BEAM,CTUBE',f'SECDATA,{num(D0/2-t)},{num(D0/2)},64']
        if high:q+=[f'SECCONTROL,{num(shear)},,{num(shear)}']
        q+=['SECNUM,1','MAT,1','TYPE,1','SLIST,1','/NOPR']
        for j in range(n+1):
            x=num(j*L/n);y=num(r*L*math.sin(math.pi*j/n) if 0<j<n else 0.)
            q.append(f'N,{j+1},{x},{y},0')
            if j<n:q.append(f'N,{1001+j},{x},{y},1')
        for j in range(1,n+1):q.append(f'EN,{j},{j},{j+1},{1000+j}')
        q+=['/GOPR',f'NSEL,S,NODE,,1,{n+1}','D,ALL,UZ,0','D,ALL,ROTX,0','D,ALL,ROTY,0',
            'D,1,UX,0','D,1,UY,0',f'D,{n+1},UY,0','ALLSEL,ALL',
            f'F,{n+1},FX,{num(c["N"])}','DLIST,ALL','FLIST,ALL',
            '*GET,qem,EX,1,TEMP,0','*GET,qrho,DENS,1,TEMP,0',
            '*GET,qa,SECP,1,PROP,AREA','*GET,qi,SECP,1,PROP,IZZ',
            '*GET,qsh,SECP,1,PROP,TXY','*GET,qtyp,ETYP,1,ATTR,ENAM',
            '*GET,qk2,ETYP,1,ATTR,KOP2','*GET,qk3,ETYP,1,ATTR,KOP3',
            '*GET,qnel,ELEM,0,COUNT',f'*GET,qf,NODE,{n+1},F,FX',
            f'*CFOPEN,hash{tag},txt','*VWRITE,qem,qrho,qa,qi,qsh','(5E25.16)',
            '*VWRITE,qtyp,qk2,qk3,qnel,qf','(5E25.16)','*CFCLOS','FINISH',
            '/SOLU','ANTYPE,STATIC','NLGEOM,ON','NROPT,FULL','AUTOTS,OFF','NSUBST,16,16,16',
            'TIME,1','KBC,0','NEQIT,50','CNVTOL,F,,1E-7,2,50000','CNVTOL,M,,1E-7,2,100',
            'OUTRES,ALL,LAST','SOLVE','FINISH','/POST1','SET,LAST',
            '*GET,qtime,ACTIVE,0,SET,TIME','*GET,qstep,ACTIVE,0,SET,SBST',
            '*GET,qrx,NODE,1,RF,FX','*GET,qry,NODE,1,RF,FY',f'*GET,qby,NODE,{n+1},RF,FY',
            f'*CFOPEN,end{tag},txt','*VWRITE,qtime,qstep,qrx,qry,qby','(5E25.16)','*CFCLOS',
            f'*CFOPEN,field{tag},txt',f'*DO,qj,1,{n+1}','*GET,qr,NODE,qj,ROT,Z',
            '*VWRITE,qj,NX(qj),NY(qj),UX(qj),UY(qj),qr','(F5.0,5E24.15)','*ENDDO','*CFCLOS',
            'ETABLE,exi,SMISC,7','ETABLE,exj,SMISC,20','ETABLE,kzi,SMISC,9','ETABLE,kzj,SMISC,22',
            f'*CFOPEN,meas{tag},txt',f'*DO,qj,1,{n}','*GET,qxi,ELEM,qj,ETAB,exi',
            '*GET,qxj,ELEM,qj,ETAB,exj','*GET,qzi,ELEM,qj,ETAB,kzi','*GET,qzj,ELEM,qj,ETAB,kzj',
            '*VWRITE,qj,qxi,qxj,qzi,qzj','(F5.0,4E25.16)','*ENDDO','*CFCLOS',
            'FINISH',f'/COM,T05AEND {tag}']
        text+=q
    text+=['/EXIT,NOSAVE','']
    assert all(len(line)<128 and line.isascii() for line in text)
    return specs,'\n'.join(text).encode('ascii')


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

def extract(specs,deck):
    receipt=json.loads((R/'mapdl_receipt.json').read_bytes())
    assert receipt['exit']==0 and receipt['raw']==raw() and deck==(D/'input.dat').read_bytes()
    assert receipt['operation']=='commercial'
    solver=(D/'solve.out').read_text(encoding='latin1')
    assert all(pat in solver for pat in ['2021 R2','ANSYS RUN COMPLETED','SINGLE PROCESS WITH SINGLE THREAD REQUESTED'])
    assert '*** ERROR ***' not in solver and '*** FATAL ***' not in solver
    marks=list(re.finditer(r'(?m)^[ \t]*(T05ASTART|T05AEND) (\d\d)[ \t]*$',solver))
    assert [m.groups() for m in marks]==[(x,s['case']) for s in specs for x in ['T05ASTART','T05AEND']]
    vals=[]
    for i,s in enumerate(specs):
        block=solver[marks[2*i].end():marks[2*i+1].start()]
        v=read_case(s,block)
        kap=re.findall(r'Shear Correction-xy\s+=\s+([0-9.E+\-]+)',block)
        assert len(kap)==2 and len(set(kap))==1 and .45<float(kap[0])<.6
        v.update(kappa_printed=float(kap[0]),warnings=block.count('*** WARNING ***'))
        vals.append(v)
    assert len(vals)==60 and len(set(map(key,vals)))==20 and sum(v['steps'] for v in vals)==960
    table(R/'mapdl_fields.csv',vals)
    summary=dict(n=len(vals),unique=len(set(map(key,vals))),steps=sum(x['steps'] for x in vals),
        reaction_ok=sum(x['reaction_ok'] for x in vals),max_abs_reaction_N=max(x['reaction_error_N'] for x in vals),
        kappas={x['member']:x['kappa_printed'] for x in vals},warnings=solver.count('*** WARNING ***'),
        max_A_rel=max(abs(x['A_actual']/x['A']-1) for x in vals),max_I_rel=max(abs(x['I_actual']/x['I']-1) for x in vals))
    dump(R/'mapdl_summary.json',summary)
    print(summary)
    return vals
