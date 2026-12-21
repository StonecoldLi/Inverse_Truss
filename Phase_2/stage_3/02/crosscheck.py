"""02.4 static-only MAPDL job. Archive decks, ordered step receipts and both axial channels."""
from setup02 import *
import subprocess,contextlib,time,re
from Phase_2.src.p2_apdl import apdl,runner

@contextlib.contextmanager
def mapped(folder):
    assert folder.resolve().parent==OUT/'mapdl'
    letter=next(chr(i)+':' for i in range(90,69,-1) if not runner._mapped(chr(i)+':'))
    def subst(arg):
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/subst.exe'),letter,arg],
            check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(folder.parent))
    target=runner._mapped(letter)
    try:
        cwd=Path(letter+'/')/folder.name
        assert target and cwd.samefile(folder)
        yield cwd
    finally:
        assert runner._mapped(letter)==target and cwd.samefile(folder)
        subst('/D')

def launch(folder,job,t,deck,execute):
    command=[str(runner.EXE),'-b','-smp','-np','1','-j',job,'-i','input.dat','-o','solve.out']
    if not (folder/'receipt.json').exists():
        if not execute:raise FileNotFoundError(folder/'receipt.json')
        assert not folder.exists(),('incomplete directory',folder)
        assert sha(runner.EXE).upper()==runner.EXE_SHA
        write(folder/'input.dat',deck)
        with mapped(folder) as cwd,(folder/'launcher.log').open('xb') as log:
            start=time.perf_counter()
            p=subprocess.run(command,cwd=str(cwd),env=dict(os.environ,TEMP=str(cwd),TMP=str(cwd),ANSYS_LOCK='ON'),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=900)
            dump(folder/'receipt.json',dict(tag=t,command=command,seconds=time.perf_counter()-start,code=p.returncode,
                executable_sha=runner.EXE_SHA,deck_sha=sha(folder/'input.dat'),log_sha=sha(folder/'solve.out')))
    r=js(folder/'receipt.json')
    assert r['tag']==t and r['code']==0 and r['deck_sha']==hashlib.sha256(deck).hexdigest()==sha(folder/'input.dat')
    assert sha(folder/'solve.out')==r['log_sha']
    log=(folder/'solve.out').read_text('latin1')
    assert '*** ERROR ***' not in log and '*** FATAL ***' not in log and '2021 R2' in log
    return r,log

def run(t,execute):
    root=Path('work')/t
    x=geometry(t);z=unpack(root/'forces.npz');y=unpack(root/'targets.npz')
    m=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
           mode='H',E=x['E_Pa'],A=x['area_m2'],rho=x['density_kg_m3'],fixed=x['fixed'])
    job='m%02d'%(cross.index(t)+1);folder=OUT/'mapdl'/job
    keys=js(OUT/'plan.json')['cross_loads']
    lines=['FINISH','/CLEAR,NOSTART']+apdl._model(m,'00')
    steps=[]
    for h,key in enumerate(keys,1):
        j=list(z['keys']).index(key);F=z['F'][j]
        label=f'{h:02d}';steps.append((label,key,j,F))
        lines+=apdl._static(m,label,[F],False,job+'_'+key)
    deck=('\n'.join(lines+['/EXIT,NOSAVE',''])).encode('ascii')
    r,log=launch(folder,job,t,deck,execute)
    active=apdl._active(folder,m,'00')
    dump(folder/'active.json',active)
    nodes,bars,_,_=apdl._definitions(m)
    cons=[(nodes[d//3],int(d%3)+1) for d in x['fixed']]
    rows=[]
    for h,key,j,F in steps:
        def fetch(q,ids,n):return apdl._table(folder/(q+h+'.txt'),ids,n)
        f=fetch('force',nodes,3).ravel()
        err=check(f,F,(t,key,'applied'))
        ix=np.loadtxt(folder/('index'+h+'.txt'))
        assert np.array_equal(ix,[1,1,1]),ix
        U=fetch('u',nodes,3).ravel()
        assert max(abs(U[x['fixed']]))<=1e-12
        R=fetch('rf',cons,1).ravel()
        recovery,native=fetch('bar',bars,2).T
        near=abs(native)<.001*max(abs(native))
        row=dict(**meta(t),key=key,job=job,step_file=h,deck_sha=r['deck_sha'],F_sha=hasharr(F),
                 applied_rel=err,max_F_abs=max(abs(f-F)),fixed_force_N=norm(f[x['fixed']]),
                 native_vs_recovered=rel(native,recovery,1e-6),near_native_bars=int(near.sum()),
                 near_native_max_abs_N=max(abs(native[near]-recovery[near]),default=0.),
                 warnings=log.count('*** WARNING ***'))
        for q,a,ref,floor in (('u',U[x['free']],'u',1e-12),('N',recovery,'N',1e-6),('native',native,'N',1e-6),('R',R,'R',1.)):
            b=y[ref][j];d=abs(a-b);idx=d.argmax()
            worst=bars[idx] if ref=='N' else (lambda k:str(nodes[k//3])+'_'+'XYZ'[k%3])(x['free' if ref=='u' else 'fixed'][idx])
            row.update({q+'_rel':rel(a,b,floor),q+'_max_abs':max(d),q+'_id':worst,q+'_norm':norm(b),q+'_near':int(norm(b)<=floor)})
        rows.append(row)
    table(folder/'checks.csv',rows)
    assert all(max(r[k+'_rel'] for k in ('u','N','R'))<=1e-6 for r in rows),(t,rows)
    return rows
if __name__=='__main__':
    rows=[]
    for t in cross:
        print(t,flush=True)
        rows.extend(run(t,'--execute' in sys.argv))
        if '--first' in sys.argv:break
    if len(rows)==36:table('mapdl.csv',rows)

