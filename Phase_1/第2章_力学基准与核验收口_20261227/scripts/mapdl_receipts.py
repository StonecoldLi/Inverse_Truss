"""Generate and read standalone MAPDL jobs. No solver or disk writes during verification.
Run --execute <pilot|g25|recip|edge85|edge25> explicitly to create a separate, non-overwriting best-evidence directory.
"""
from mechanics import *
import time,subprocess,shutil,sys,re,zipfile,tempfile,ctypes,argparse
from contextlib import contextmanager
from datetime import datetime
def pilot_cases(s):
    meta,plan,_=compare204(s)
    tests=[]
    for i,d in [(-1,0.),(7,.15),(9,float(meta['loss'][1]))]:
        for l in range(3):
            tests.append(NS(key=f'p{i+1}l{l+1}',i=i,d=d,F=s.F[:,l].copy(),temp=None,spr=None))
    known={}
    for h in plan:
        if h['plan'] not in ('X','Y'):continue
        key=(h['nearest'],round(float(h['d_best']),13))
        if key in known:continue
        name='w'+h['plan'].lower()+h['remove'].split('-')[0]
        known[key]=name
        tests.append(NS(key=name,i=key[0]-1,d=h['d_best'],F=s.F[:,0].copy(),temp=None,spr=None))
    return tests
def reciprocal_cases(s):
    q,ids,w,a,d=equivalent(s)
    cases=[]
    for i,depth in [(-1,0.),(7,.15),(9,d[1])]:
        for h,name in enumerate(('x','y')):
            f=np.zeros(s.x.size);f[s.free[q[h]]]=2000.
            cases.append(NS(key=f'v{i+1}'+name,i=i,d=depth,F=f,temp=None,spr=None))
    return cases
def grid_cases(s):
    # The archived inverse program keeps only F_f. Compare to original complete nodal forces.
    fixed=s.fixed[s.fixed%3!=2]
    score=norm(s.B[:,fixed].T@s.N,axis=1)
    sid=int(fixed[np.argmax(score)])
    k=20*np.median(s.k)
    meta=rd(I/'runs/coupled_bias/channel/six_all_25.json')['meta']
    assert sid==meta['support']==0 and abs(k-meta['spring'])<1e-4
    grad=np.select([s.role=='upper_chord',s.role=='lower_chord'],[1.,-1.],0.)
    z=np.zeros(s.m);one=np.ones(s.m)
    cases=[]
    # temp data: actual per-member change in K. ALPX=12e-6. All constants at TREF=0.
    for l in range(2):
        for tag,full,amp,temp,spring in [
            ('base',False,1.,z,False),('warm',False,1.,one,False),('diff',False,1.,grad,False),
            ('temp',False,1.,one+grad,False),('spring',False,1.,z,True),
            ('both',False,1.,one+grad,True),('bias',False,1.001,one+grad,True),
            ('full',True,1.,z,False),('fspr',True,1.,z,True),('fboth',True,1.,one+grad,True),
            ('fbias',True,1.001,one+grad,True)]:
            F=s.F[:,l].copy()*amp
            if not full:F[s.fixed]=0.
            cases.append(NS(key=tag+str(l+1),i=-1,d=0.,F=F,temp=temp,spr=(sid,k) if spring else None))
        for i,d in [(129,.24),(479,.10634432737119144)]:
            cases.append(NS(key=f'g{i+1}l{l+1}',i=i,d=d,F=s.F[:,l].copy(),temp=z,spr=None))
    return cases
def pilot_edge_cases(s):
    """Fix the 403-Z to 204-X swap. Obtain fresh direct FE vectors on either side of a rival change."""
    cases=[];sel=np.r_[s.z[s.z!=s.row(403,2)],s.row(204,0)];T=s.template(sel)
    for d in (.20,.25):
        u=s.loss(7,d,sel)
        vals,fitd=fit(s,T,u,7);j=vals.argmin()
        assert j+1==(5 if d==.20 else 59)
        for k,r in [(7,d),(j,fitd[j])]:
            cases.append(NS(key='e%d_%d'%(round(100*d),k+1),i=k,d=r,F=s.F[:,0].copy(),temp=None,spr=None))
    return cases
def grid_edge_cases(s):
    """Additional end points of the two-load G25 search, and pure thermal gradient + spring."""
    cases=[]
    for l in (0,1):
        for j,d in [(480,.10),(130,.25),(468,.10)]:
            cases.append(NS(key='t%dl%d'%(j,l+1),i=j-1,d=d,F=s.F[:,l].copy(),temp=np.zeros(s.m),spr=None))
        grad=np.select([s.role=='upper_chord',s.role=='lower_chord'],[1.,-1.],0.)
        f=s.F[:,l].copy();f[s.fixed]=0.
        cases.append(NS(key='gradsp%d'%(l+1),i=-1,d=0.,F=f,temp=grad,spr=(0,20*np.median(s.k))))
    return cases
def apdl(s,cases):
    """Direct FE output includes read-back forces, coordinates, materials, areas, native axial force and reaction."""
    num=lambda x: format(float(x),'.17g')
    lines=['/BATCH','FINISH']
    for j,c in enumerate(cases,1):
        tag=f'{j:03d}'
        lines+=['/CLEAR,NOSTART',f'/TITLE,Test {tag} {c.key}','/NOPR','/PREP7','/UNITS,SI','ET,1,LINK180','TYPE,1']
        for n,p in zip(s.ids,s.x):lines+=['N,'+str(n)+','+','.join(map(num,p))]
        E=s.E.copy()
        if c.i>=0:E[c.i]*=(1-c.d)
        mat={};sec={}
        for e,((a,b),young,area) in enumerate(zip(s.c,E,s.A),1):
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
    assert folder.resolve().is_relative_to(HERE.resolve())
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
def submit(job,s,cases):
    exc=Path(os.environ['AWP_ROOT212'])/'ansys/bin/winx64/ANSYS212.exe'
    assert exc.is_file()
    (HERE/'_work').mkdir(exist_ok=True)
    f=Path(tempfile.mkdtemp(dir=HERE/'_work',prefix='ap_'+job+'_')).resolve()
    print('scratch',f,flush=True)
    deck=apdl(s,cases);(f/'input.dat').write_bytes(deck)
    cmd=[str(exc),'-b','-smp','-np','1','-j','ch2'+job,'-i','input.dat','-o','solve.out']
    dt=datetime.now().astimezone().isoformat(timespec='seconds')
    with drive(f) as wd,(f/'launcher.log').open('xb') as log:
        t=time.perf_counter()
        rr=subprocess.run(cmd,cwd=str(wd),env=dict(os.environ,TEMP=str(wd),TMP=str(wd),ANSYS_LOCK='ON'),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=720)
        sec=time.perf_counter()-t
    log=(f/'solve.out').read_text(encoding='latin1') if (f/'solve.out').is_file() else ''
    print('exit',rr.returncode,'time',sec,'warnings',log.count('*** WARNING ***'),'errors',log.count('*** ERROR ***'),flush=True)
    print(log[-420:])
    expected=[f'{k}{i:03d}.txt' for i in range(1,len(cases)+1) for k in 'furnx']
    assert rr.returncode==0 and 'ANSYS RUN COMPLETED' in log and '*** ERROR ***' not in log and '*** FATAL ***' not in log
    assert all((f/k).is_file() for k in expected)
    with zipfile.ZipFile(f/'outputs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for fn in expected:z.write(f/fn,arcname=fn)
    files=['input.dat','solve.out','outputs.zip','launcher.log']
    rec=dict(job=job,command=cmd,start=dt,seconds=sec,exit=rr.returncode,exe_sha256=sha(exc),
        files={j:sha(f/j) for j in files},n=len(cases),steps=[q.key for q in cases],
        warning=log.count('*** WARNING ***'),error=log.count('*** ERROR ***'))
    (f/'receipt.json').write_text(render_json(rec),encoding='utf8')
    dat=check(job,s,cases,f)
    print('max errors', {k:max(h[k] for h in dat[0]) for k in ('u_rel','R_rel','N_rel','native_rel')})
    dest=HERE/'mapdl'/job
    if dest.exists():dest=HERE/'mapdl'/(job+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True,exist_ok=False)
    for file in files+['receipt.json']:shutil.copyfile(f/file,dest/file)
    print('saved',dest)


def check(job,s,cases,folder=None):
    f=HERE/'mapdl'/job if folder is None else folder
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
            if c.i>=0:E[c.i]*=(1-c.d)
            assert rel(t[:,3],E)<1e-13 and rel(t[:,4],s.A)<1e-13
            assert rel(xf[:,1:],s.x)<1e-13 and rel(ff[:,1:].ravel(),c.F)<1e-13
            cids=np.array([[s.ids[q//3],1+q%3] for q in s.fixed])
            if c.spr is not None:cids[s.fixed==c.spr[0],0]=max(s.ids)+1
            assert np.array_equal(r[:,:2],cids)
            U=u[:,1:].ravel();R=r[:,2];N=t[:,5]
            th=np.zeros(s.m) if c.temp is None else c.temp*12e-6
            un,nn,rn=[v.ravel() for v in s.direct(c.F,c.i,c.d,th,c.spr)]
            nr=t[:,3]*t[:,4]*((s.B@U)/s.L-th)
            ext=c.F.reshape(-1,3).copy();ext.ravel()[s.fixed]+=R
            err=dict(case=c.key,member=c.i+1,loss=c.d,temperature='BFE' if np.any(th) else 'none',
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
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--execute',choices=['pilot','g25','recip','edge85','edge25'])
    args=a.parse_args()
    for job,model,plan in [('pilot',pilot,pilot_cases),('g25',g25,grid_cases),('recip',pilot,reciprocal_cases),('edge85',pilot,pilot_edge_cases),('edge25',g25,grid_edge_cases)]:
        if not args.execute or job==args.execute:
            s=model()
            if args.execute:submit(job,s,plan(s))
            else:print(job,len(check(job,s,plan(s))[0]),'checked')

