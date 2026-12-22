"""Targeted forward check, MAPDL with LINK180. Only the job directory is mapped. No input from the inverse branch."""
from driver import *
from core import graph,load_y,obs,sexp
from fem import Model
import numpy as np,contextlib,subprocess,ctypes,re
from scipy.sparse.linalg import splu
SOL=Path(os.environ.get('AWP_ROOT212',r'D:\Program Files\ANSYS Inc\v212'))/'ansys/bin/winx64/ANSYS212.exe'
EXE='6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad'
cases={'00':[('X',{}),('XM',{'mid':.25})],
       '25':[('pair',{'11':.25,'245':.25}),('one',{'11':.25})],
       '41':[('actual',{'2':.25}),('alias',{'343':.793})],
       '45':[('actual',{'7':.10,'204':.25}),('fit_true',{'7':.17657582991308485,'204':.17372200320318026}),
             ('fit_wrong',{'220':.19632420729675443,'204':.20873027065430358}),('one',{'219':.07178061811333962})]}
folder=D/'cross';JOB=folder/'job'
@contextlib.contextmanager
def shortname():
    assert JOB==JOB.resolve() and JOB.is_dir() and JOB.is_relative_to(D)
    kernel=ctypes.windll.kernel32
    def query(letter):
        buf=ctypes.create_unicode_buffer(32768)
        return buf.value if kernel.QueryDosDeviceW(letter,buf,len(buf)) else ''
    letter=next(chr(i)+':' for i in range(90,70,-1) if not query(chr(i)+':'))
    def subst(target):
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/subst.exe'),letter,target],check=True,
                        creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True)
    subst(str(folder))
    target=query(letter)
    try:
        short=Path(letter+'/job')
        assert target and short.samefile(JOB)
        yield short,target
    finally:
        assert target and target==query(letter) and short.samefile(JOB)
        subst('/D');assert not query(letter)
def deck():
    text=[];actions=[];data={}
    for g,spec in cases.items():
        x=graph(g);data[g]=x
        names=list(x['member_ids']);n=len(x['xyz_m']);xx=x['free'][x['free']%3==0]
        for state,loss in [('H',{})]+spec:
            loss={names[len(names)//2] if member=='mid' else member:d for member,d in loss.items()}
            stiff=x['E_Pa'].copy()
            for member,d in loss.items():stiff[names.index(member)]*=1.-d
            extra=int(xx[len(xx)//2]) if state.startswith('X') else None
            fixed=x['fixed'] if extra is None else np.r_[x['fixed'],extra]
            text.extend(['FINISH','/CLEAR,NOSTART','/NOPR','/PREP7','/UNITS,SI','ET,1,LINK180','TYPE,1'])
            mats={};im=[]
            for e,a in zip(stiff,x['area_m2']):
                if (e,a) not in mats:
                    h=len(mats)+1;mats[e,a]=h
                    text.extend([f'MP,EX,{h},{e:.17g}',f'MP,PRXY,{h},0.3',f'SECTYPE,{h},LINK',f'SECDATA,{a:.17g}','SECCONTROL,0,0'])
                im.append(mats[e,a])
            for i,xyz in enumerate(x['xyz_m'],1):text.append(f'N,{i},'+','.join(f'{v:.17g}' for v in xyz))
            last=-1
            for i,((u,v),h) in enumerate(zip(x['connectivity'],im),1):
                if last!=h:text.extend([f'MAT,{h}',f'SECNUM,{h}']);last=h
                text.append(f'EN,{i},{u+1},{v+1}')
            for j in fixed:text.append(f'D,{j//3+1},U{"XYZ"[j%3]},0')
            text.extend(['ALLSEL,ALL','FINISH'])
            for k,load in enumerate(('C06','W+X')):
                nr=f'{len(actions)+1:02}'
                text.extend(['/SOLU','ANTYPE,STATIC,NEW','NLGEOM,OFF','PSTRES,OFF','EQSLV,SPARSE','FDELE,ALL,ALL','OUTRES,ALL,LAST','/NOPR'])
                for j,f in enumerate(x['force'][k].ravel()):
                    if f:text.append(f'F,{j//3+1},F{"XYZ"[j%3]},{f:.17g}')
                for typ in ('F','U'):
                    if typ=='U':text.extend(['/GOPR','SOLVE','FINISH','/POST1','SET,LAST','RSYS,0','/NOPR'])
                    text.extend([f'*CFOPEN,{typ.lower()}{nr},txt',f'*DO,qi,1,{n}'])
                    for j,s in enumerate('XYZ',1):text.append(f'*GET,qv{j},NODE,qi,{typ},{("F" if typ=="F" else "")+s}')
                    text.extend(['*VWRITE,qi,qv1,qv2,qv3','(1F9.0,3E26.17)','*ENDDO','*CFCLOS'])
                text.extend(['/GOPR','FINISH',f'/COM,FINISHCHECK_{nr}'])
                actions.append(dict(step=nr,g=g,tag=split[g]['tag'],state=state,load=load,load_index=k,ids=sexp(loss.keys()),
                                    rates=sexp(loss.values()),extra_x_dof='' if extra is None else extra,nodes=n,rods=len(names)))
    text+=['/EXIT,NOSAVE','']
    assert len(actions)==28 and all(len(z)<128 and z.isascii() for z in text)
    return data,actions,'\n'.join(text).encode('ascii')
def execute(actions,raw):
    assert not JOB.exists() and SOL.is_file() and sha(SOL)==EXE
    JOB.mkdir(parents=True)
    table(folder/'steps.csv',actions);put(JOB/'input.dat',raw)
    cmd=[str(SOL),'-b','-smp','-np','1','-j','t03br','-i','input.dat','-o','solve.out']
    rec=dict(model=sha(JOB/'input.dat'),step=sha(folder/'steps.csv'),spec=sha('cross_spec.md'),time=now(),
             command=cmd,inputs={g:sha(pin_a('registry/'+g+'.npz')) for g in cases},executable=EXE)
    with shortname() as (cwd,target),(JOB/'launcher.log').open('xb') as fp:
        rec.update(mapping=target,cwd=str(cwd))
        start=time.perf_counter()
        r=subprocess.run(cmd,cwd=str(cwd),env=dict(os.environ,TEMP=str(cwd),TMP=str(cwd),ANSYS_LOCK='ON'),
                   stdout=fp,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=900)
        rec.update(returncode=r.returncode,seconds=time.perf_counter()-start)
    rec.update(ended=now(),released=True,files={p.name:sha(p) for p in sorted(JOB.iterdir()) if p.is_file()})
    dump(folder/'receipt.json',rec);assert r.returncode==0
def main():
    data,actions,raw=deck()
    if job=='cross':execute(actions,raw)
    assert (JOB/'input.dat').read_bytes()==raw
    rec=obj(folder/'receipt.json')
    assert rec['released'] and rec['returncode']==0 and rec['spec']==sha('cross_spec.md')
    assert all(sha(JOB/k)==v for k,v in rec['files'].items())
    s=(JOB/'solve.out').read_text(encoding='latin1')
    assert 'ANSYS RUN COMPLETED' in s and re.search(r'Number of threads per process requested\s*:\s+1\b',s)
    assert re.search(r'NUMBER OF ERROR\s+MESSAGES ENCOUNTERED=\s+0\b',s)
    warn=int(re.search(r'NUMBER OF WARNING MESSAGES ENCOUNTERED=\s+(\d+)',s)[1])
    def load(k,n):
        t=np.loadtxt(JOB/(k+'.txt'))
        assert np.array_equal(t[:,0],np.arange(n)+1) and t.shape==(n,4)
        return t[:,1:].ravel()
    checks=[];sparse=[];off=[];models={};original={};du={}
    for step in actions:
        g=step['g'];nr=step['step'];x=data[g];k=step['load_index'];state=step['state']
        assert 'FINISHCHECK_'+nr in s
        if g not in models:models[g]=Model(x)
        m=models[g];n=step['nodes'];names=list(x['member_ids'])
        f=load('f'+nr,n);u=load('u'+nr,n)*1000
        force_err=np.max(abs(f-x['force'][k].ravel()))
        assert force_err<1e-7,force_err
        bars=[names.index(i) for i in step['ids'].split('|') if i]
        rates=[float(q) for q in step['rates'].split('|') if q]
        w=m.k.copy();w[bars]*=1.-np.array(rates)
        support=step['extra_x_dof']
        active=np.flatnonzero(m.f!=support) if support!='' else np.arange(len(m.f))
        mat=m.matrix(w)[active][:,active]
        py=np.zeros_like(u);py[m.f[active]]=1000*splu(mat.tocsc()).solve(m.F[active,k])
        if state=='H':original[g,k]=u,py
        select=3*x['pick']+2
        du[g,state,k]=(u-original[g,k][0])[select]
        for kind in ['total']+(['increment'] if state!='H' else []):
            pred=u if kind=='total' else u-original[g,k][0]
            ref=py if kind=='total' else py-original[g,k][1]
            for channel,subset in [('XYZ',slice(None)),('sensor_Z',select)]:
                norm=np.linalg.norm(ref[subset]);e=np.linalg.norm((pred-ref)[subset]);lim=1e-6*norm+(1e-8 if kind=='increment' else 0.)
                checks.append(dict(**step,kind=kind,channel=channel,ref_mm=norm,error_mm=e,limit_mm=lim,pass_check=int(e<=lim),force_error_N=force_err))
        for j,p in enumerate(select):
            sparse.append(dict(step=nr,g=g,state=state,load=step['load'],slot=j,node_internal=x['pick'][j],
                u_ansys_mm=u[p],u_fem_mm=py[p],delta_ansys_mm=du[g,state,k][j],delta_fem_mm=py[p]-original[g,k][1][p]))
    for g,j,states in [('25',22,['pair','one']),('41',18,['actual','alias']),('45',65,['actual','fit_true','fit_wrong','one'])]:
        x=data[g];v=load_y(g,x);y,sc=obs(v,j)
        for state in states:
            pred=(np.column_stack([du[g,state,k] for k in range(2)])/sc).ravel()
            err=np.linalg.norm(y-pred)
            off.append(dict(g=g,row=j,state=state,resid=err,gain=y@y-err**2,norm_D0=np.linalg.norm(pred)))
    table(folder/'validation.csv',checks);table(folder/'channels_mm.csv',sparse);table(folder/'residual.csv',off)
    result=dict(states=14,load_cases=len(actions),checks=len(checks),passed=sum(q['pass_check'] for q in checks),
                warnings=warn,errors=0,threads=1,seconds=rec['seconds'],max_error_mm=max(q['error_mm'] for q in checks),
                max_sensor_increment_error_mm=max(q['error_mm'] for q in checks if q['kind']=='increment' and q['channel']=='sensor_Z'))
    dump(folder/'summary.json',result)
    print(result)
    assert result['passed']==result['checks']
    return result
