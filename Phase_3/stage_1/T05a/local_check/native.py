"""BEAM188 reference and COMBIN14 rests. Short-path and gauge routines adapted from ../revision/commercial.py."""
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
    info.update(external=cmd,exe_sha=sha(exe),started=datetime.datetime.now().astimezone().isoformat())
    with shortpath() as cwd,(D/'launcher.txt').open('xb') as f:
        t=time.perf_counter()
        ret=subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,
            env=dict(os.environ,TMP=str(cwd),TEMP=str(cwd),ANSYS_LOCK='ON'),
            creationflags=subprocess.CREATE_NO_WINDOW,timeout=1800)
        info.update(mapdl_seconds=time.perf_counter()-t,exit=ret.returncode)
    record=dict(operation=mode,folder=name,command=cmd,exe_sha=sha(exe),raw=raw(),exit=ret.returncode,
                input_hashes=info['inputs'],start=info['started'],seconds=info['mapdl_seconds'])
    dump(R/(name+'_receipt.json'),record)
    print(name,'MAPDL',ret.returncode,info['mapdl_seconds'])
    assert ret.returncode==0
    s=(D/'solve.out').read_text(encoding='latin1')
    assert '2021 R2' in s and 'ANSYS RUN COMPLETED' in s and 'SINGLE PROCESS WITH SINGLE THREAD REQUESTED' in s
    assert '*** ERROR ***' not in s and '*** FATAL ***' not in s
    return s

def num(x):return format(float(x),'.16g')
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


limit_run=mode in ('limitbatch','limitverify')
def make(pilot):
    groups=[(322,'C06',.005,1,1)]
    if not pilot:
        groups=[(322,'C06',.005,0,1),(322,'C06',.005,1,1),(322,'C06',.005,10,1),
        (322,'C11',.005,1,1),(322,'WX',.005,1,1),(322,'C06',.002,1,1),
        (233,'C06',.002,1,1),(233,'C11',.002,1,1),(127,'C06',.005,1,1),(47,'C06',.005,1,1),
        (322,'C06',-.005,1,1),(322,'C06',.005,1,.98)]
    if limit_run:
        groups=[(322,ld,.02,0,z) for ld in ('C06','WX') for z in (1.01,.99,1)]
    cases=[];deck=[]
    for m,label,r0,alpha,factor in groups:
        v=specs[m];e=env[m]
        L,D0,t,E,rho,nu,A,I=[float(v[k]) for k in 'L D t E rho nu A I'.split()]
        fx=float(e['N_'+label])/float(e['leverage'])*factor
        kr=float(e['EI_L'])*alpha
        for n in ([64] if pilot else [64,128]):
            rated=[(r0,.25)] if pilot else [(0,0),(0,.1),(0,.25),(r0,0),(r0,.1),(r0,.25)]
            if limit_run:
                rated=[(r0,d) for d in {1.01:[0],.99:[.1],1:[0,.1,.25]}[factor]]
            for r,d in rated:
                tag=f'{len(cases)+1:03d}'
                s=dict(case=tag,member=m,load=label,ratio=r,d=d,alpha=alpha,factor=factor,n=n,L=L,D=D0,t=t,fx=fx,kr=kr,ks=float(e['env']))
                cases.append(s)
                q=['FINISH','/CLEAR,NOSTART','/GOPR',f'/COM,K5BEGIN {tag}','/PREP7','/UNITS,SI',
                    'ET,1,BEAM188','KEYOPT,1,2,1','KEYOPT,1,3,3','MP,EX,1,'+num(E*(1-d)),
                    'MP,PRXY,1,'+num(nu),'MP,DENS,1,'+num(rho),'SECTYPE,1,BEAM,CTUBE',
                    f'SECDATA,{num(D0/2-t)},{num(D0/2)},64','SECNUM,1','MAT,1','TYPE,1','SLIST,1','/NOPR']
                for j in range(n+1):
                    x=num(j*L/n);y=num(r*L*math.sin(math.pi*j/n) if 0<j<n else 0.)
                    q.append(f'N,{j+1},{x},{y},0')
                    if j<n:q.append(f'N,{1001+j},{x},{y},1')
                for j in range(1,n+1):q.append(f'EN,{j},{j},{j+1},{1000+j}')
                q+=['/GOPR',f'NSEL,S,NODE,,1,{n+1}','D,ALL,UZ,0','D,ALL,ROTX,0','D,ALL,ROTY,0',
                    'D,1,UX,0','D,1,UY,0',f'D,{n+1},UY,0','ALLSEL,ALL',
                    'ET,2,COMBIN14','TYPE,2','R,2,'+num(s['ks']),'REAL,2','N,501,'+num(L+1)+',0,0',
                    f'EN,501,{n+1},501','D,501,ALL,0']
                if kr:
                    q+=['ET,3,COMBIN14','KEYOPT,3,3,1','TYPE,3','R,3,'+num(kr),'REAL,3',
                        'N,502,0,0,1','N,503,'+num(L)+',0,1','EN,502,1,502',f'EN,503,{n+1},503',
                        'D,502,ALL,0','D,503,ALL,0']
                q+=[f'F,{n+1},FX,{num(fx)}','DLIST,ALL','FLIST,ALL','*GET,qa,SECP,1,PROP,AREA',
                   '*GET,qi,SECP,1,PROP,IZZ','*GET,qem,EX,1,TEMP,0','*GET,qne,ELEM,0,COUNT',
                   f'*GET,qf,NODE,{n+1},F,FX','FINISH',
                   '/SOLU','ANTYPE,STATIC','NLGEOM,ON','NROPT,FULL','AUTOTS,OFF','NSUBST,16,16,16',
                   'TIME,1','KBC,0','NEQIT,50','CNVTOL,F,,1E-7,2,50000','CNVTOL,M,,1E-7,2,100',
                   'OUTRES,ALL,LAST','SOLVE',f'F,{n+1},FX,0','TIME,2','NSUBST,16,16,16','SOLVE',
                   'FINISH','/POST1','SET,1,LAST','*GET,qrx,NODE,1,RF,FX','*GET,qrs,NODE,501,RF,FX',
                   '*GET,qry,NODE,1,RF,FY',f'*GET,qby,NODE,{n+1},RF,FY','qma=0','qmb=0']
                if kr:q+=['*GET,qma,NODE,502,RF,MZ','*GET,qmb,NODE,503,RF,MZ']
                q+=[f'*CFOPEN,end{tag},txt','*VWRITE,qa,qi,qem,qne,qf','(5E25.16)',
                    '*VWRITE,qrx,qrs,qry,qby,qma,qmb','(6E21.13)','*CFCLOS',
                    f'*CFOPEN,field{tag},txt',f'*DO,qj,1,{n+1}','*GET,qr,NODE,qj,ROT,Z',
                    '*VWRITE,qj,NX(qj),NY(qj),UX(qj),UY(qj),qr','(F5.0,5E24.15)','*ENDDO','*CFCLOS',
                    'ESEL,S,TYPE,,1','ETABLE,exi,SMISC,7','ETABLE,exj,SMISC,20','ETABLE,kzi,SMISC,9','ETABLE,kzj,SMISC,22',
                    f'*CFOPEN,meas{tag},txt',f'*DO,qj,1,{n}','*GET,qxi,ELEM,qj,ETAB,exi','*GET,qxj,ELEM,qj,ETAB,exj',
                    '*GET,qzi,ELEM,qj,ETAB,kzi','*GET,qzj,ELEM,qj,ETAB,kzj',
                    '*VWRITE,qj,qxi,qxj,qzi,qzj','(F5.0,4E25.16)','*ENDDO','*CFCLOS',
                    'ALLSEL,ALL','SET,2,LAST','*GET,qrx,NODE,1,RF,FX',
                    f'*CFOPEN,zero{tag},txt',f'*DO,qj,1,{n+1}','*GET,qr,NODE,qj,ROT,Z',
                    '*VWRITE,qj,UX(qj),UY(qj),qr,qrx','(F5.0,4E25.16)','*ENDDO','*CFCLOS',
                    'FINISH',f'/COM,K5END {tag}']
                deck+=q
    deck+=['/EXIT,NOSAVE','']
    return cases,'\n'.join(deck).encode('ascii')
def verify(cases,deck):
    receipt=json.loads((R/(name+'_receipt.json')).read_bytes())
    assert receipt['exit']==0 and raw()==receipt['raw'] and (D/'input.dat').read_bytes()==deck
    table(name+'_cases.csv',cases)
    txt=(D/'solve.out').read_text(encoding='latin1')
    assert len(cases)==(20 if limit_run else 144) and '2021 R2' in txt and 'ANSYS RUN COMPLETED' in txt
    assert 'SINGLE PROCESS WITH SINGLE THREAD REQUESTED' in txt
    assert '*** ERROR ***' not in txt and '*** FATAL ***' not in txt
    ref={(int(t['member']),t['load'],float(t['abs_bow']),float(t['d']),float(t['alpha']),float(t['factor'])):t for t in rows('states.csv') if t['scheme']=='coupled' and t['shear']=='section'}
    sd=dict(dx_mm=.02,dy_mm=.05,plus_ue=5.,minus_ue=5.,mean_ue=5/2**.5,diff_ue=5*2**.5,reaction_N=50.)
    out=[];pairs=[];groups=defaultdict(dict)
    for s in cases:
        tag=s['case'];n=s['n'];v=specs[s['member']]
        begin=txt.index(' K5BEGIN '+tag)
        end=txt.index(' K5END '+tag,begin)
        block=txt[begin:end]
        steps=re.findall(r'LOAD STEP\s+(\d+)\s+SUBSTEP\s+(\d+)\s+COMPLETED',block)
        assert steps==[(str(i),str(j)) for i in (1,2) for j in range(1,17)]
        warnings=block.count('*** WARNING ***')
        assert warnings==block.count('The coordinates of the element COMBIN14 using the torsion option')==int(s['kr']!=0)
        assert re.search(r'NONLINEAR GEOMETRIC EFFECTS .+ON',block)
        def read(pref):return np.loadtxt(D/(pref+tag+'.txt'))
        a=read('field');zero=read('zero');vals=read('meas')
        assert a.shape==(n+1,6) and zero.shape==(n+1,5) and vals.shape==(n,5)
        for y in (a,zero,vals):assert np.isfinite(y).all() and np.array_equal(y[:,0],np.arange(1,len(y)+1))
        A,I,E,ne,F,rx,rs,ry,by,ma,mb=map(float,(D/('end'+tag+'.txt')).read_text().split())
        assert int(ne)==n+1+2*int(s['kr']!=0)
        assert max(abs(A/float(v['A'])-1),abs(I/float(v['I'])-1))<1.e-6
        assert abs(F-s['fx'])<1.e-6 and abs(E/float(v['E'])-1+s['d'])<1.e-10
        L=s['L'];r=s['ratio']
        assert np.max(abs(a[:,1]-np.linspace(0,L,n+1)))<1e-12
        assert np.max(abs(a[:,2]-L*r*np.sin(np.pi*a[:,1]/L)))<1e-12
        force_balance=max(abs(rx+rs+F),abs(rs+s['ks']*a[-1,3]),abs(ry),abs(by))
        moment_balance=max(abs(ma+s['kr']*a[0,5]),abs(mb+s['kr']*a[-1,5]),abs(ma+mb))
        zero_um=1.e6*float(np.max(abs(zero[:,1:3])))
        zero_rx=abs(zero[0,-1]);zero_rot=float(np.max(abs(zero[:,3])))
        physical=bool(force_balance<.01 and moment_balance<.01 and zero_um<.1 and zero_rx<.01 and zero_rot<1.e-6)
        q=gauge(s,a,vals)
        rec=dict(**s,**q,dx_mm=1000*a[-1,3],dy_mm=1000*a[n//2,4],reaction_N=-rx,A_native=A,I_native=I,MA_Nm=-ma,MB_Nm=-mb,
             force_balance_N=force_balance,moment_balance_Nm=moment_balance,zero_um=zero_um,zero_N=zero_rx,zero_rad=zero_rot,
             warnings=warnings,substeps=len(steps),checks=int(physical))
        out.append(rec)
        key=tuple(s[k] for k in ['member','load','ratio','d','alpha','factor'])+((0 if limit_run else (int(tag)-1)//12),)
        assert n not in groups[key]
        groups[key][n]=rec
    assert len(groups)==(10 if limit_run else 72) and len({k[:-1] for k in groups})==(10 if limit_run else 66)
    for (m,ld,r,d,alpha,z,block_id),vals in groups.items():
        assert set(vals)=={64,128}
        f=vals[128];c=vals[64]
        b=ref[m,ld,abs(r),d,alpha,z]
        assert str(b['valid'])=='1'
        for channel,sig in sd.items():
            ck=channel
            if r<0 and channel in ['plus_ue','minus_ue']:ck='minus_ue' if channel=='plus_ue' else 'plus_ue'
            value=float(b[ck])*(-1 if r<0 and channel in ['dy_mm','diff_ue'] else 1)
            gap=abs(f[channel]-c[channel]);other=abs(f[channel]-value)
            ok=gap<.1*sig and (abs(f[channel])<=sig or gap<.01*abs(f[channel]))
            pairs.append(dict(block=block_id+1,member=m,load=ld,ratio=r,d=d,alpha=alpha,factor=z,channel=channel,case64=c['case'],case128=f['case'],
                native64=c[channel],native128=f[channel],computed=value,delta=gap,cross=other,allowance=gap+other,
                within_tenth_sd=int(other<.1*sig),grid_ok=int(ok)))
    assert len(pairs)==(70 if limit_run else 504) and sum(x['warnings'] for x in out)==(0 if limit_run else 132)
    stem='limit' if limit_run else 'native'
    table(stem+'_fields.csv',out);table(stem+'_compare.csv',pairs)
    ceilings={k:max(t['allowance'] for t in pairs if t['channel']==k) for k in sd}
    summary=dict(n=len(out),steps=sum(v['substeps'] for v in out),warnings=sum(v['warnings'] for v in out),
       ok=sum(v['checks'] for v in out),mesh_ok=sum(v['grid_ok'] for v in pairs),n_comparisons=len(pairs),
       within_tenth_sd=sum(v['within_tenth_sd'] for v in pairs),allowances=ceilings,
       peak={k:max(v[k] for v in out) for k in ['force_balance_N','moment_balance_Nm','zero_um','zero_N','zero_rad']})
    dump(stem+'_summary.json',summary)
    print(summary)
def main():
    global name,D
    name='commercial02' if limit_run else ('pilot02' if mode=='pilot' else 'commercial01')
    D=R/name
    cases,deck=make(mode=='pilot')
    if mode in ['pilot','batch','limitbatch']:
        table(name+'_cases.csv',cases)
        batch(deck)
    else:
        verify(cases,deck)
        if limit_run:source(R/'limitproof.py')
