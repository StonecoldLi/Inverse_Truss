"""Independent local MAPDL check, without the virtual support model."""
from common import *
from arch_law import *
import os,tempfile,sys,subprocess,shutil
def cases():
    L=float(read(R/'holdout_lengths.csv')[0]['L22'])
    for n in [32,96]:
        for d in [0.,.15]:
            for mode in [0,1,2]:
                yield n,L,d,mode
loads=[55000.,-55000.]
def deck():
    c=['FINISH','/CLEAR,NOSTART','/FILNAME,archqa']
    for i,(n,L,d,mode) in enumerate(cases()):
        c+=['/PREP7','ALLSEL,ALL']+(['EDELE,ALL','NDELE,ALL'] if i else [])
        mat=2 if d else 1
        if not i:c+=['MP,EX,1,2.06E11','MP,PRXY,1,.30','MP,EX,2,1.751E11','MP,PRXY,2,.30']
        c+=['ET,1,BEAM188','KEYOPT,1,3,3',
            'SECTYPE,1,BEAM,CTUBE',f'SECDATA,{Di/2:.15e},{Do/2:.15e},96,4','TYPE,1',f'MAT,{mat}','SECNUM,1']
        for j in range(n+1):
            z=L*.001*np.sin(mode*np.pi*j/n)
            c.append(f'N,{j+1},{j*L/n:.15e},0,{z:.15e}')
        for j in range(n):c.append(f'EN,{j+1},{j+1},{j+2}')
        c+=['D,ALL,UY,0','D,ALL,ROTX,0','D,ALL,ROTZ,0','D,1,UX,0','D,1,UZ,0',f'D,{n+1},UZ,0',
            'FINISH','/SOLU','ANTYPE,STATIC,NEW','NLGEOM,ON','NROPT,FULL','OUTRES,ALL,LAST','AUTOTS,OFF',
            'CNVTOL,F,,5E-7,2,1','CNVTOL,M,,1E-6,2,10']
        for ix,load in enumerate(loads):
            c+=['FDELE,ALL,ALL',f'F,{n+1},FX,{load}',f'TIME,{ix+1}','NSUBST,4','SOLVE']
        c+=['FINISH','/POST1','*CFOPEN,archout,txt,,APPEND']
        for j in range(2):
            c+=[f'SET,{j+1},LAST',f'*GET,XI,NODE,{n+1},U,X',f'*GET,Z1,NODE,{n//4+1},U,Z',
                f'*GET,Z2,NODE,{n//2+1},U,Z','*GET,RF1,NODE,1,RF,FX','*VWRITE,XI,Z1,Z2,RF1','(4E25.16)']
        c+=['*CFCLOS','FINISH']
    (R/'archqa.inp').write_text('\n'.join(c+['/EXIT,NOSAVE'])+'\n',encoding='ascii')
def run():
    exe=Path(r'D:\Program Files\ANSYS Inc\v212\ansys\bin\winx64\ANSYS212.exe')
    with tempfile.TemporaryDirectory(prefix='p4arch_',ignore_cleanup_errors=True) as temp:
        p=Path(temp)
        shutil.copyfile(R/'archqa.inp',p/'job.inp')
        r=subprocess.run([str(exe),'-b','-smp','-np','1','-j','archqa','-i','job.inp','-o','job.out'],cwd=p,env=os.environ.copy(),timeout=240,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if (p/'job.out').exists():shutil.copyfile(p/'job.out',W/'arch_apdl.out')
        if r.returncode:raise RuntimeError((r.returncode,r.stdout[-300:],r.stderr[-300:]))
        shutil.copyfile(p/'archout.txt',R/'archout.txt')
def summarize():
    q=np.loadtxt(R/'archout.txt').reshape(12,2,4)
    rows=[]
    for i,(n,L,d,mode) in enumerate(cases()):
        a=np.array([L/1000*(mode==m)for m in (1,2)])
        for j,N in enumerate(loads):
            x,z1,z2,reaction=q[i,j]
            dx=compliance(L,a,N,d)[0]
            base=q[i-mode,j,0];linear=N*L/(EA*(1.-d))
            bow=(x-base);ref=dx-linear
            err=abs(bow/ref-1)if mode else 0.
            z=[0.,z2,z1][mode]
            rz=L*.001*(1./(1.+N*L**2/((max(mode,1)*np.pi)**2*EI*(1.-d)))-1) if mode else 0.
            rows.append(dict(divisions=n,edge=1,L_m=L,D_m=Do,A_m2=A,d=d,mode=mode,N=N,RF_error=abs(reaction+N),
                xi_um=1e6*x,linear_um=1e6*linear,base_error=abs(base/linear-1),extra_um=bow*1e6,ref_extra_um=ref*1e6,extra_rel=err,
                extremum_change_um=z*1e6,ref_change_um=rz*1e6,extremum_rel=(abs(z/rz-1)if mode else 0.)))
    save('arch_qa.csv',rows)
    print('max errors',*[max(row[k] for row in rows)for k in ['RF_error','base_error','extra_rel','extremum_rel']])
    for row in rows:
        if row['mode'] and row['divisions']==96:print([round(float(row[k]),7) for k in ('mode','d','N','extra_um','ref_extra_um','extra_rel','extremum_rel')])
    assert max(q['RF_error']for q in rows)<.01
    assert max(q['extra_rel']for q in rows if q['divisions']==96)<.03
if __name__=='__main__':
    deck()
    if '--ansys'in sys.argv:run()
    summarize()
