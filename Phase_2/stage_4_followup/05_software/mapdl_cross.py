"""Development-only targeted LINK180 checks. Without --execute, verify existing receipts and output in memory."""
import os,sys,contextlib,subprocess,ctypes,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
sys.path.insert(0,str(ROOT.parents[1]))
from Phase_2.src.p2_apdl import apdl
EXE=Path('D:/Program Files/ANSYS Inc/v212/ansys/bin/winx64/ANSYS212.exe')
HASH='6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad'
OUT=SOFT/'mapdl'
def plans():
    # Additional Z constraint, one each from the three surfaces. Actual full nodal loads are retained.
    for j,tag in enumerate(('dev_C1_S1_01','dev_C2_S3_01','dev_F1_S5_01')):
        p=COND/'data'/(tag+'_support.npz')
        z=load(p,next(r['sha256'] for r in read(COND/'variants.csv') if r['tag']==tag and r['condition']=='support'))
        original=view('dev').inputs(tag,['C06','S350'])
        assert np.array_equal(z['F'],original['F'])
        add=np.setdiff1d(z['fixed'],original['fixed'])
        assert len(add)==1 and add[0]%3==2 and all(z['phase']=='fixed')
        yield f's{j+1}',tag,'support',None,z,list(z['keys']),int(add[0])
    # Extreme combination disagreements identified by the archive audit.
    for num,(tag,keys) in enumerate([('dev_F1_S4_01',['C24','C19']),('dev_C2_S5_02',['C09','C14'])]):
        dev=view('dev');x=dev.inputs(tag,keys);x.update(dev.ids(tag))
        yield f'c{num+1}',tag,'combo',None,x,keys,None
    # Same development grid for the new GNN control loss and the V64 fully qualifying example.
    dev=view('dev');tag='dev_F1_S5_02';keys=['C02','C03','C24']
    x=dev.inputs(tag,keys);x.update(dev.ids(tag))
    yield 'c3',tag,'combo',None,x,keys,None
    # Previously published position pair, same observation and C06 as in the diagnostic.
    tag='dev_F1_S3_01';dev=view('dev')
    for j,(mode,mid) in enumerate([('H',None),('M',1743),('M',1742),('G',1743),('G',1742)]):
        x=dev.inputs(tag,['C06']);x.update(dev.ids(tag))
        if mid:
            i,=np.flatnonzero(x['member_ids'].astype(int)==mid)
            if mode=='M':x['E_Pa'][i]*=.9
            if mode=='G':
                dw=.1*x['length_m'][i]*x['area_m2'][i]*7850.*9.81
                x['F'][0,3*x['connectivity'][i]+2]+=dw/2
                x['area_m2'][i]*=.9
        yield f'p{j}',tag,mode,mid,x,['C06'],None
def _target(drive):
    buf=ctypes.create_unicode_buffer(32768)
    return buf.value if ctypes.windll.kernel32.QueryDosDeviceW(drive,buf,len(buf)) else ''
@contextlib.contextmanager
def mapped(folder):
    assert folder.resolve().parent==OUT.resolve()
    letter=next(chr(i)+':' for i in range(90,69,-1) if not _target(chr(i)+':'))
    def subst(arg):
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/subst.exe'),letter,arg],
            check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(folder.parent.resolve()));target=_target(letter)
    try:
        cwd=Path(letter+'/')/folder.name
        assert target and cwd.samefile(folder)
        yield cwd
    finally:
        if _target(letter)==target and target:subst('/D')
def launch(f,job,deck,execute):
    cmd=[str(EXE),'-b','-smp','-np','1','-j',job,'-i','input.dat','-o','solve.out']
    if not (f/'receipt.json').exists():
        if not execute:raise FileNotFoundError(f/'receipt.json')
        assert sha(EXE)==HASH
        f.mkdir(parents=True,exist_ok=False)
        (f/'input.dat').write_bytes(deck)
        with mapped(f) as cwd,(f/'launcher.log').open('xb') as log:
            t=time.perf_counter()
            proc=subprocess.run(cmd,cwd=str(cwd),env=dict(os.environ,TEMP=str(cwd),TMP=str(cwd),ANSYS_LOCK='ON'),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=600)
            dump(f/'receipt.json',dict(job=job,command=cmd,seconds=time.perf_counter()-t,exit=proc.returncode,
                 exe=HASH,deck=sha(f/'input.dat'),log=sha(f/'solve.out') if (f/'solve.out').exists() else 'missing'))
    r=jread(f/'receipt.json')
    assert r['exit']==0 and r['deck']==hashlib.sha256(deck).hexdigest()==sha(f/'input.dat')
    assert r['exe']==HASH and r['command']==cmd and r['log']==sha(f/'solve.out')
    text=(f/'solve.out').read_text('latin1')
    assert '*** ERROR ***' not in text and '*** FATAL ***' not in text and '2021 R2' in text
    return r,text
def run(execute=False,first=False):
    results=[];deltas=[];old=None
    for job,tag,mode,mid,x,keys,add in plans():
        f=OUT/job;F=x['F']
        assert x['F'].dtype==np.float64 and np.isfinite(F).all()
        model=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
            mode=mode if mid else 'H',member=mid,E=x['E_Pa'],A=x['area_m2'],rho=np.full_like(x['E_Pa'],7850.),fixed=x['fixed'])
        lines=['FINISH','/CLEAR,NOSTART']+apdl._model(model,'00')
        for h,key in enumerate(keys):
            lines+=apdl._static(model,f'{h+1:02}',[F[h]],False,job+'_'+key)
        b=('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii')
        rec,log=launch(f,job,b,execute)
        active=apdl._active(f,model,'00')
        if execute and not (f/'active.json').exists():dump(f/'active.json',active)
        else:assert jread(f/'active.json')==active
        nodes,bars,_,_=apdl._definitions(model)
        cons=[(nodes[p//3],int(p%3)+1) for p in x['fixed']]
        y=exact(x)
        if mode=='support':assert max(relative(v,x[k]) for v,k in zip(y,'uNR'))<1e-9
        for h,key in enumerate(keys):
            def fetch(q,ids,n):return apdl._table(f/(q+f'{h+1:02}'+'.txt'),ids,n)
            load0=fetch('force',nodes,3).ravel()
            assert np.array_equal(np.loadtxt(f/f'index{h+1:02}.txt'),[1,1,1])
            U=fetch('u',nodes,3).ravel()
            assert max(abs(U[x['fixed']]))<=1e-12
            R=fetch('rf',cons,1).ravel()
            N,A=fetch('bar',bars,2).T
            row=dict(job=job,tag=tag,mode=mode,member=mid or '',key=key,nodes=len(nodes),bars=len(bars),support_dof=len(cons),
                added_node=nodes[add//3] if add is not None else '',F_added_N=load0[add] if add is not None else '',
                R_added_N=R[list(x['fixed']).index(add)] if add is not None else '',
                fixed_force_N=norm(load0[x['fixed']]),applied=relative(load0,F[h]),max_F_N=max(abs(load0-F[h])),
                warning=log.count('*** WARNING ***'),native_recovery=relative(A,N),seconds_job=rec['seconds'],deck=rec['deck'])
            assert row['applied']<1e-10
            ap=[U[x['free']],N,A,R];fe=[y[0][h],y[1][h],y[1][h],y[2][h]]
            def errs(row,ac,ex):
                for q,v,tol,z in zip(['u','recovered','native','R'],ac,[1e-12,1e-6,1e-6,1],ex):
                    idx=np.argmax(abs(v-z));worst=bars[idx] if q in ('recovered','native') else (lambda k:str(nodes[k//3])+'_'+'XYZ'[k%3])(x['free' if q=='u' else 'fixed'][idx])
                    row.update({q+'_rel':relative(v,z,tol),q+'_max_abs':max(abs(v-z)),q+'_id':worst,q+'_norm':norm(z)})
            errs(row,ap,fe)
            assert max(row[k+'_rel'] for k in ('u','recovered','R','native'))<=1e-6
            results.append(row)
            if mode=='H':old=ap,fe
            if mid:
                ac=[m-q for m,q in zip(ap,old[0])];ex=[m-q for m,q in zip(fe,old[1])]
                dx=dict(job=job,tag=tag,mode=mode,member=mid,key=key,u127_ansys_mm=1000*ac[0][374],u127_fe_mm=1000*ex[0][374])
                errs(dx,ac,ex);deltas.append(dx)
            print(job,mode,key,*(f'{row[q]:.3e}' for q in ['applied','u_rel','recovered_rel','native_rel','R_rel']),row['warning'],flush=True)
        if first:break
    if not first:
        assert len(results)==18 and len(deltas)==4
        if execute:
            table(SOFT/'ansys_total.csv',results);table(SOFT/'ansys_delta.csv',deltas)
        else:
            for name,data in [('ansys_total.csv',results),('ansys_delta.csv',deltas)]:
                for a,b in zip(read(SOFT/name),data):
                    for key in a:
                        if str(b[key])!=a[key]:assert np.isclose(float(a[key]),float(b[key]),atol=1e-10,rtol=1e-9)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--execute',action='store_true');cli.add_argument('--first',action='store_true')
    a=cli.parse_args();run(a.execute,a.first)
