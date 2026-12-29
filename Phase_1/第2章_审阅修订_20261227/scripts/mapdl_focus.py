"""Independent static and modal checks. The static LINK180 deck and closed-file
checks are adapted from the earlier mapdl_receipts.py, now with actual area changes.
No solver use unless --solve is given. All outputs go to new or empty directories."""
from review_calc import *
import time,subprocess,shutil,re,zipfile,tempfile,ctypes,argparse
from contextlib import contextmanager
from datetime import datetime
SCRATCH=ROOT/'_agent_workspace/Ch2_revision_20261227_1957'
def static_cases(code):
    s=base(code);F=np.c_[s.F@s.C[5],s.F[:,2]]
    H=s.mid.index(13 if s.m==336 else 100)
    allx=[('H',0.),('M15',.15),('G15',.15)]
    if s.m==336:allx += [('M10',.1),('M25',.25)]
    else:
        d=rd(HERE/'data/summary.json')['bar100']['M_loss']
        allx += [('Mfit',d)]
    cases=[]
    assert s.mid==list(range(1,s.m+1))
    for k,d in allx:
        for j in range(2):
            f=F[:,j].copy()
            if k=='G15' and j==0:f[3*s.c[H]+2]+=.5*s.mass[H]*s.gravity*d
            cases.append(NS(key=k+'l'+str(j+1),i=H if d else -1,d=d,temp=None,spr=None,F=f,area_loss=k=='G15'))
    return s,cases
def apdl(s,cases):
    """Direct FE output includes read-back forces, coordinates, materials, areas, native axial force and reaction."""
    num=lambda x: format(float(x),'.17g')
    lines=['/BATCH','FINISH']
    for j,c in enumerate(cases,1):
        tag=f'{j:03d}'
        lines+=['/CLEAR,NOSTART',f'/TITLE,Test {tag} {c.key}','/NOPR','/PREP7','/UNITS,SI','ET,1,LINK180','TYPE,1']
        for n,p in zip(s.ids,s.x):lines+=['N,'+str(n)+','+','.join(map(num,p))]
        E=s.E.copy()
        areas=s.A.copy()
        if c.area_loss:areas[c.i]*=1-c.d
        elif c.i>=0:E[c.i]*=1-c.d
        mat={};sec={}
        for e,((a,b),young,area) in enumerate(zip(s.c,E,areas),1):
            if young not in mat:
                mat[young]=len(mat)+1
                lines+=[f'MP,EX,{mat[young]},{num(young)}',f'MP,PRXY,{mat[young]},0.30']
                if c.temp is not None:lines+=[f'MP,ALPX,{mat[young]},1.2E-5']
            if area not in sec:
                sec[area]=len(sec)+1
                lines+=[f'SECTYPE,{sec[area]},LINK',f'SECDATA,{num(area)}']
            lines+=[f'MAT,{mat[young]}',f'SECNUM,{sec[area]}',f'EN,{e},{s.ids[a]},{s.ids[b]}']
        cons=[]
        for q in s.fixed:
            n=int(s.ids[q//3]);axis=q%3
            if c.spr is not None and c.spr[0]==q:
                anc=max(s.ids)+1
                lines+=['N,'+str(anc)+','+','.join(map(num,s.x[q//3])),
                       'ET,2,COMBIN14',f'KEYOPT,2,2,{axis+1}',f'R,10001,{num(c.spr[1])}',
                       'TYPE,2','REAL,10001',f'EN,{s.m+1},{n},{anc}']
                n=anc
            cons.append((n,axis))
            lines+=[f'D,{n},U{"XYZ"[axis]},0']
        lines+=['ALLSEL,ALL','FINISH','/SOLU','ANTYPE,STATIC,NEW','NLGEOM,OFF','PSTRES,OFF',
                'EQSLV,SPARSE','OUTRES,ALL,LAST','TREF,0','TUNIF,0']
        if c.temp is not None:
            for e,t in enumerate(c.temp,1):
                if t!=0:lines+=[f'BFE,{e},TEMP,1,{num(t)},{num(t)}']
        for k,v in enumerate(c.F):
            if v!=0:lines+=[f'F,{s.ids[k//3]},F{"XYZ"[k%3]},{num(v)}']
        # Map non-contiguous node numbers using NDNEXT. Initial node id = 0.
        lines+=[f'*CFOPEN,f{tag},txt','qn=0',f'*DO,qii,1,{len(s.ids)}','qn=ndnext(qn)',
                '*GET,qx,NODE,qn,F,FX','*GET,qy,NODE,qn,F,FY','*GET,qz,NODE,qn,F,FZ',
                '*VWRITE,qn,qx,qy,qz','(F9.0,3E26.17)','*ENDDO','*CFCLOS',
                '/GOPR',f'/COM,RECEIPT_BEGIN_{tag}_{c.key}','SOLVE','FINISH','/POST1','SET,LAST','RSYS,0','/NOPR',
                '*GET,qst,ACTIVE,0,SET,LSTP','*GET,qsb,ACTIVE,0,SET,SBST','*GET,qns,ACTIVE,0,SET,NSET',
                f'*CFOPEN,u{tag},txt','*VWRITE,qst,qsb,qns','(3F9.0)','qn=0',f'*DO,qii,1,{len(s.ids)}','qn=ndnext(qn)',
                '*VWRITE,qn,UX(qn),UY(qn),UZ(qn)','(F9.0,3E26.17)','*ENDDO','*CFCLOS',
                f'*CFOPEN,r{tag},txt']
        for n,axis in cons:
            lines+=[f'qn={n}',f'qdir={axis+1}',f'*GET,qreact,NODE,{n},RF,F{"XYZ"[axis]}',
                   '*VWRITE,qn,qdir,qreact','(2F9.0,E26.17)']
        lines+=['*CFCLOS','ESEL,S,TYPE,,1','ETABLE,qraw,SMISC,1',f'*CFOPEN,n{tag},txt',
               f'*DO,qi,1,{s.m}','*GET,qnr,ELEM,qi,ETAB,qraw','*GET,qmat,ELEM,qi,ATTR,MAT',
               '*GET,qsec,ELEM,qi,ATTR,SECN','*GET,qem,EX,qmat,TEMP,0','*GET,qarea,LINK,qsec,PROP,AREA',
               '*GET,qn1,ELEM,qi,NODE,1','*GET,qn2,ELEM,qi,NODE,2',
               '*VWRITE,qi,qn1,qn2,qem,qarea,qnr','(3F9.0,3E26.17)','*ENDDO','*CFCLOS','ETABLE,ERAS','ALLSEL,ALL',
               f'*CFOPEN,x{tag},txt','qn=0',f'*DO,qii,1,{len(s.ids)}','qn=ndnext(qn)',
               '*VWRITE,qn,NX(qn),NY(qn),NZ(qn)','(F9.0,3E26.17)','*ENDDO','*CFCLOS',
               'FINISH','/GOPR',f'/COM,RECEIPT_END_{tag}_{c.key}']
    return ('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii')
@contextmanager
def drive(folder):
    """Temporary ASCII drive alias only for this new solver scratch directory."""
    assert folder.resolve().is_relative_to(SCRATCH.resolve())
    def run(*args):subprocess.run(['subst',*args],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    buf=ctypes.create_unicode_buffer(32768)
    def target(letter):
        return buf.value if ctypes.windll.kernel32.QueryDosDeviceW(letter,buf,len(buf)) else None
    letter=next(l+':' for l in 'ZYXWVUTSRQPONMLKJ' if not target(l+':'))
    run(letter,str(folder.resolve()))
    old=target(letter)
    try:
        path=Path(letter+'/')
        assert old and path.samefile(folder)
        yield path
    finally:
        if old and target(letter)==old:run(letter,'/D')
def check(job,s,cases,folder=None):
    f=DEST/'mapdl'/job if folder is None else folder
    rr=rd(f/'receipt.json');log=(f/'solve.out').read_text('latin1')
    assert rr['exit']==0 and rr['steps']==[c.key for c in cases] and rr['error']==rr['warning']==0
    assert all(sha(f/key)==val for key,val in rr['files'].items())
    assert apdl(s,cases)==(f/'input.dat').read_bytes()
    assert '2021 R2' in log and 'ANSYS RUN COMPLETED' in log and '*** ERROR ***' not in log
    assert not re.findall(r'NUMBER OF (?:WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*[1-9]',log)
    raw={};data=[]
    with zipfile.ZipFile(f/'outputs.zip') as z:
        for j,c in enumerate(cases,1):
            assert f'RECEIPT_END_{j:03d}_{c.key}' in log
            def tab(k,skip=0):return np.loadtxt(io.BytesIO(z.read(k+f'{j:03d}.txt')),skiprows=skip)
            assert np.array_equal(np.loadtxt(io.BytesIO(z.read(f'u{j:03d}.txt')),max_rows=1),[1,1,1])
            xf,ff,u,r,t=tab('x'),tab('f'),tab('u',1),tab('r'),tab('n')
            for h in (xf,ff,u):assert np.array_equal(h[:,0],s.ids)
            assert np.array_equal(t[:,0],np.arange(1,s.m+1)) and np.array_equal(t[:,1:3],s.ids[s.c])
            E=s.E.copy()
            areas=s.A.copy()
            if c.area_loss:areas[c.i]*=1-c.d
            elif c.i>=0:E[c.i]*=1-c.d
            assert maxi(t[:,3]/E-1)<1e-13 and maxi(t[:,4]/areas-1)<1e-13
            assert rel(xf[:,1:],s.x)<1e-13 and rel(ff[:,1:].ravel(),c.F)<1e-13
            cids=np.array([[s.ids[q//3],1+q%3] for q in s.fixed])
            if c.spr is not None:cids[s.fixed==c.spr[0],0]=max(s.ids)+1
            assert np.array_equal(r[:,:2],cids)
            U=u[:,1:].ravel();R=r[:,2];N=t[:,5]
            th=np.zeros(s.m) if c.temp is None else c.temp*12e-6
            un,nn,rn=[v.ravel() for v in s.direct(c.F,c.i,c.d,th,c.spr)]
            nr=t[:,3]*t[:,4]*((s.B@U)/s.L-th)
            ext=c.F.reshape(-1,3).copy();ext.ravel()[s.fixed]+=R
            err=dict(case=c.key,area_loss=int(c.area_loss),member=c.i+1,loss=c.d,temperature='BFE' if np.any(th) else 'none',
                     spring_N_m=0. if c.spr is None else c.spr[1],
                     u_rel=rel(U,un),R_rel=rel(R,rn,1.),N_rel=rel(nr,nn,1e-6),native_rel=rel(N,nn,1e-6),
                     F_rel=rel(ff[:,1:].ravel(),c.F),u_abs_m=max(abs(U-un)),R_abs_N=max(abs(R-rn)),
                     N_abs_N=max(abs(nn-nr)),native_abs_N=max(abs(N-nn)),balance_N=norm(ext.sum(0)),
                     moment_Nm=norm(np.cross(s.x,ext).sum(0)),step=j,job=job)
            assert max(err[k] for k in ('F_rel','u_rel','R_rel','N_rel','native_rel'))<=1e-6,err
            assert err['balance_N']<1e-4 and err['moment_Nm']<1e-3,err
            raw[c.key]=(U,R,N,nr)
            data.append(err)
    return data,raw

def mode_cases():
    s=base('gr1_01');pr=rd(A/'gr1_01.json')['provenance']; z=[]
    for j,val in enumerate([0.,.35,1.40]):
        for kind in ['H','M','G']:
            m=np.zeros(len(s.ids));ast=s.A.copy();e=s.E.copy()
            if kind=='G':ast[7]*=.85
            if kind=='M':e[7]*=.85
            for (a,b),L,area in zip(s.c,s.L,ast):
                m[[a,b]]+=L*area*7850/2
            m[[s.ix[n] for n in pr['upper_loaded_node_ids']]]+=val*1000*pr['nominal_parcel_m2']/s.gravity
            z.append(NS(key='q'+str(j)+kind,kind=kind,load=val,area=ast,mod=e,mass=m))
    return s,z
def modal_deck(s,cases):
    lines=['/BATCH','FINISH']
    fmt=lambda x:format(float(x),'.17g')
    for j,c in enumerate(cases,1):
        tag=f'{j:03d}'
        lines+=['/CLEAR,NOSTART',f'/TITLE,Modal {tag} {c.key}','/NOPR','/PREP7','/UNITS,SI',
                'ET,1,LINK180','ET,2,MASS21','KEYOPT,2,3,2','TYPE,1']
        for n,pos in zip(s.ids,s.x):lines+=['N,'+str(n)+','+','.join(map(fmt,pos))]
        # Deliberately set no LINK180 density. Translations have their full end masses in MASS21.
        for e,((a,b),mod,area) in enumerate(zip(s.c,c.mod,c.area),1):
            lines+=[f'MP,EX,{e},{fmt(mod)}',f'MP,PRXY,{e},0.3',f'SECTYPE,{e},LINK',
                'SECDATA,'+fmt(area),f'MAT,{e}',f'SECNUM,{e}',f'EN,{e},{s.ids[a]},{s.ids[b]}']
        lines+=['TYPE,2','MAT,1','SECNUM,1']
        for l,(n,mass) in enumerate(zip(s.ids,c.mass),1):
            lines+=[f'R,{10000+l},{fmt(mass)}',f'REAL,{10000+l}',f'EN,{s.m+l},{n}']
        for h in s.fixed:lines+=[f'D,{s.ids[h//3]},U{"XYZ"[h%3]},0']
        lines+=['ALLSEL,ALL',f'*CFOPEN,r{tag},txt',f'*DO,qi,1,{len(s.ids)}',f'qe={s.m}+qi',
                '*GET,qn,ELEM,qe,NODE,1','*GET,qr,ELEM,qe,ATTR,REAL','*GET,qm,RCON,qr,CONST,1',
                '*VWRITE,qn,qr,qm,NX(qn),NY(qn),NZ(qn)','(2F8.0,4E25.16)','*ENDDO','*CFCLOS',
                f'*CFOPEN,k{tag},txt',f'*DO,qi,1,{s.m}','*GET,qmat,ELEM,qi,ATTR,MAT',
                '*GET,qsec,ELEM,qi,ATTR,SECN','*GET,qem,EX,qmat,TEMP,0','*GET,qarea,LINK,qsec,PROP,AREA',
                '*GET,qn1,ELEM,qi,NODE,1','*GET,qn2,ELEM,qi,NODE,2',
                '*VWRITE,qi,qn1,qn2,qem,qarea','(3F9.0,2E26.17)','*ENDDO','*CFCLOS','FINISH','/SOLU',
                'ANTYPE,MODAL,NEW','MODOPT,LANB,8','MXPAND,8,,,NO','OUTRES,ALL,ALL',
                '/GOPR',f'/COM,RECEIPT_BEGIN_{tag}_{c.key}','SOLVE','FINISH','/POST1','RSYS,0','/NOPR',
                f'*CFOPEN,v{tag},txt','*DO,qi,1,8','SET,1,qi','*GET,qf,ACTIVE,0,SET,FREQ',
                'qn=0',f'*DO,qnidx,1,{len(s.ids)}','qn=ndnext(qn)',
                '*VWRITE,qi,qn,qf,UX(qn),UY(qn),UZ(qn)','(2F8.0,4E25.16)','*ENDDO','*ENDDO','*CFCLOS',
                'FINISH','/GOPR',f'/COM,RECEIPT_END_{tag}_{c.key}']
    return ('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii')


JOBS={'r336':'airport_roof','r625':'grid_625','mass85':'modal'}
def plan(job):
    if job=='mass85':
        s,cases=mode_cases(); return s,cases,modal_deck(s,cases),'rkv'
    s,cases=static_cases(JOBS[job]);return s,cases,apdl(s,cases),'furnx'
def solve(job):
    s,cases,deck,kinds=plan(job)
    dest=DEST/'mapdl'/job
    assert not dest.exists(), 'The reviewed job already exists. No overwrite.'
    exc=Path(os.environ['AWP_ROOT212'])/'ansys/bin/winx64/ANSYS212.exe'
    assert exc.is_file()
    SCRATCH.mkdir(parents=True,exist_ok=True)
    f=Path(tempfile.mkdtemp(dir=SCRATCH,prefix='r5_'+job+'_')).resolve()
    (f/'input.dat').write_bytes(deck)
    cmd=[str(exc),'-b','-smp','-np','1','-j','r5'+job,'-i','input.dat','-o','solve.out']
    print('scratch',f,flush=True)
    dt=datetime.now().astimezone().isoformat(timespec='seconds')
    with drive(f) as wd,(f/'launcher.log').open('xb') as out:
        t=time.perf_counter()
        rr=subprocess.run(cmd,cwd=str(wd),env=dict(os.environ,TEMP=str(wd),TMP=str(wd),ANSYS_LOCK='ON'),
                          stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=720)
        sec=time.perf_counter()-t
    log=(f/'solve.out').read_text(encoding='latin1') if (f/'solve.out').is_file() else ''
    print(job,rr.returncode,round(sec,2),'s',log.count('*** WARNING ***'),'warning(s)',log.count('*** ERROR ***'),'error(s)',flush=True)
    expected=[f'{q}{i:03d}.txt' for i in range(1,len(cases)+1) for q in kinds]
    assert rr.returncode==0 and 'ANSYS RUN COMPLETED' in log and '*** ERROR ***' not in log and '*** FATAL ***' not in log
    assert all((f/k).is_file() for k in expected)
    with zipfile.ZipFile(f/'outputs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for fn in expected:z.write(f/fn,arcname=fn)
    files=['input.dat','solve.out','outputs.zip','launcher.log']
    rec=dict(job=job,command=cmd,start=dt,seconds=sec,exit=rr.returncode,exe_sha256=sha(exc),
        files={j:sha(f/j) for j in files},n=len(cases),steps=[q.key for q in cases],
        warning=log.count('*** WARNING ***'),error=log.count('*** ERROR ***'))
    (f/'receipt.json').write_text(render_json(rec),encoding='utf8')
    assert not rec['warning'] and not rec['error']
    if job=='mass85':check_modal(f)
    else:check(job,s,cases,f)
    dest.mkdir(parents=True,exist_ok=False)
    for file in files+['receipt.json']:shutil.copyfile(f/file,dest/file)
    print('Saved',dest)


def check_modal(f=None):
    f=DEST/'mapdl/mass85' if f is None else f
    s,cases,deck,kinds=plan('mass85')
    rr=rd(f/'receipt.json');log=(f/'solve.out').read_text('latin1')
    assert rr['exit']==0 and rr['steps']==[c.key for c in cases] and rr['error']==rr['warning']==0
    assert all(sha(f/key)==val for key,val in rr['files'].items())
    assert (f/'input.dat').read_bytes()==deck
    assert '2021 R2' in log and 'ANSYS RUN COMPLETED' in log and '*** ERROR ***' not in log
    assert not re.findall(r'NUMBER OF (?:WARNING|ERROR)\s+MESSAGES ENCOUNTERED\s*=\s*[1-9]',log)
    result=[];shifts=[];compare={u['roof_kN_m2']:u for u in modal() if u['model']=='gr1_01'}
    with zipfile.ZipFile(f/'outputs.zip') as z:
        for j,c in enumerate(cases,1):
            assert f'RECEIPT_END_{j:03d}_{c.key}' in log
            def tab(k):return np.loadtxt(io.BytesIO(z.read(k+f'{j:03d}.txt')))
            r,k,v=map(tab,'rkv')
            assert np.array_equal(r[:,0],s.ids) and np.array_equal(r[:,1],np.arange(len(s.ids))+10001)
            assert maxi(r[:,2]/c.mass-1)<1e-13 and maxi(r[:,3:]-s.x)<1e-12
            assert np.array_equal(k[:,0],np.arange(s.m)+1) and np.array_equal(k[:,1:3],s.ids[s.c])
            assert maxi(k[:,3]/c.mod-1)<1e-13 and maxi(k[:,4]/c.area-1)<1e-13
            v=v.reshape((8,len(s.ids),6))
            assert np.array_equal(v[:,:,0],np.repeat(np.arange(1,9)[:,None],len(s.ids),axis=1))
            assert np.array_equal(v[:,:,1],np.tile(s.ids,(8,1)))
            assert not np.ptp(v[:,:,2],axis=1).any()
            fn=v[:,0,2];P=v[:,:,3:].reshape(8,-1).T
            assert not np.any(P[s.fixed]) and np.all(fn>0) and min(np.diff(fn))>0
            P=P[s.free]
            K=(s.Bf.T@diags(c.mod*c.area/s.L)@s.Bf).toarray()
            m=c.mass.repeat(3)[s.free]
            val,p=eigh(K,np.diag(m),subset_by_index=[0,7]);fre=np.sqrt(val)/(2*np.pi)
            Y=(m[:,None]*P)*(fn*2*np.pi)**2
            rels=norm(K@P-Y,axis=0)/norm(Y,axis=0)
            def cmp(upper,lower,mass):
                return ((upper.T@(mass[:,None]*lower))**2/
                       ((upper**2).T@mass)[:,None]/((lower**2).T@mass)[None,:])
            ma=cmp(p,P,m)
            assert maxi(fn/fre-1)<1e-6 and ma[1,1]>.999 and ma[1].argmax()==1 and max(rels)<1.e-6
            if c.kind=='H':f0=fn;P0=P;m0=m
            match=cmp(P0,P,m0)
            assert match[1,1]>.999 and match[1].argmax()==1
            for i in range(8):
                result.append(dict(case=c.key,step=j,load=c.load,kind=c.kind,mode=i+1,calc_Hz=fre[i],mapdl_Hz=fn[i],
                  rel_f=abs(fn[i]/fre[i]-1),mac=ma[i,i],healthy_MAC=match[i,i],eig_residual=rels[i]))
            if c.kind!='H':
                shift=(fn[1]/f0[1]-1)*100
                target=compare[c.load][c.kind+'_pct']
                assert abs(shift-target)<1e-6 and shift*target>0
                shifts.append(dict(case=c.key,step=j,load=c.load,kind=c.kind,f0_Hz=f0[1],f_Hz=fn[1],shift_pct=shift,
                  calc_shift_pct=target,abs_err_pp=abs(shift-target),MAC=ma[1,1],health_match=match[1,1]))
    return result,shifts


def check_static():
    totals=[];changes=[]
    for job in ['r336','r625']:
        s,cases,deck,kinds=plan(job)
        states,r=check(job,s,cases)
        totals+=states
        F={c.key:c for c in cases}
        ref={k:[x.ravel() for x in s.direct(c.F,c.i,c.d)] for k,c in F.items()}
        def DU(q,kind):
            return np.column_stack([q[k][0] for k in (kind+'l1',kind+'l2')])
        z=s.free[s.z]
        poses=['H','M10','M15','M25'] if s.m==336 else ['H','M15','Mfit']
        for kind in poses:
            pred=DU(r,kind)
            nominal=DU(r,'H')
            delta=pred-nominal
            goal=DU(r,'G15')
            D=norm((goal-pred)[z])/SIG;Dref=norm((DU(ref,'G15')-DU(ref,kind))[z])/SIG
            assert abs(D-Dref)<1.e-5
            if s.m==336:assert maxi(delta[z])<1.e-12
            row=dict(model=s.m,member=13 if s.m==336 else 100,state=kind,d=F[kind+'l1'].d,
               D_to_G=D,py_D_to_G=Dref,abs_D_err=abs(D-Dref),max_z_to_H_m=maxi(delta[z]),
               max_abs_Ninc_native_err_N=0.,max_abs_Ninc_rec_err_N=0.)
            for l in [1,2]:
                a=kind+'l'+str(l);b='G15l'+str(l)
                for ix,key in [(2,'native'),(3,'rec')]:
                    field='max_abs_Ninc_'+key+'_err_N'
                    vec=r[b][ix]-r[a][ix];numer=ref[b][1]-ref[a][1]
                    row[field]=max(row[field],maxi(vec-numer))
            if s.m==336:
                row.update(node1102_ux1_um=delta[s.idx(1102),0]*1.e6,node1102_ux2_um=delta[s.idx(1102),1]*1.e6)
            changes.append(row)
    return totals,changes
if __name__=='__main__':
    par=argparse.ArgumentParser()
    par.add_argument('--solve',choices=list(JOBS))
    opts=par.parse_args()
    if opts.solve:solve(opts.solve)
    else:
        t,g=check_static()
        eig,shift=check_modal()
        print(len(t),'static states,',len(eig),'modal pairs,',len(shift),'frequency shifts verified.')

