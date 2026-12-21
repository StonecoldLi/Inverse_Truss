"""Supplementary 07.4 verification only, adapted from 04/cross04.py. Reuse archived loads and references, no predictions or re-scoring."""
import argparse,contextlib,subprocess,time
from pathlib import Path
import sys,os,io,json,csv,hashlib
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numpy.linalg import norm
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[2]))
from Phase_2.src.p2_apdl import apdl,runner
if not __debug__:raise RuntimeError("assertions required")
cross=[f'exam_{f}_S{i}_03' for i in (1,3,5) for f in ('F1','C1','C2')]
KEYS=('C06','S325','W225','L_point_1','X_S_8','X_S_5','X_W_8','X_W_5')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_bytes())
def write(p,b):
    p=(OUT/p).resolve()
    assert p==OUT/"mapdl.csv" or p.is_relative_to(OUT/"mapdl"),p
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('different existing artifact: '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.part')
    with tmp.open('xb') as f:f.write(b)
    tmp.rename(p)
def dump(p,obj):
    write(p,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.tolist()).encode('utf8'))
def table(p,rs):
    rs=list(rs);assert rs
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
    w.writeheader();w.writerows(rs)
    write(p,b.getvalue().encode('utf-8-sig'))
def unpack(p):
    with np.load(OUT/p,allow_pickle=False) as z:return dict(z)
def rel(a,b,floor=1e-12):return float(norm(a-b)/max(norm(b),floor))
def check(a,b,why,limit=1e-10,floor=1e-12):
    e=rel(a,b,floor)
    assert e<=limit,(why,e)
    return e


def meta(t):
    assert t in cross
    _,family,scale,_=t.split('_')
    rec=js(OUT/'test/geometry'/t/'accepted.json')
    assert rec['parent'] and rec['family']==family and str(rec['scale']) in (scale,scale[1:]),(t,rec)
    return dict(tag=t,parent=rec['parent'],role='test',split='unseen',family=family,scale=scale,state='H')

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
    assert r['command']==command and r['executable_sha']==runner.EXE_SHA
    assert sha(folder/'solve.out')==r['log_sha']
    log=(folder/'solve.out').read_text('latin1')
    assert '*** ERROR ***' not in log and '*** FATAL ***' not in log and '2021 R2' in log
    return r,log

def run(t,execute):
    assert t in cross
    info=meta(t)
    folder=OUT/'test'
    meta0,=[r for r in read(folder/'inputs.csv') if r['tag']==t]
    assert (folder/'scored.json').exists() and meta0['grid_class']=='outside_design_unseen_train'
    plan=meta0['keys'].split()
    assert len(plan)==54 and sha(folder/'inputs'/(t+'.npz'))==meta0['sha']
    x=unpack(folder/'inputs'/(t+'.npz'));x.update(unpack(folder/'ids'/(t+'.npz')))
    x['density_kg_m3']=np.full_like(x['E_Pa'],7850.)
    z={'keys':plan,'F':x['F']};y=unpack(folder/'references'/(t+'.npz'))
    assert np.array_equal(np.sort(np.r_[x['fixed'],x['free']]),np.arange(x['xyz_m'].size))
    for q,v,n in [('F',z,len(x['xyz_m'])*3),('u',y,len(x['free'])),('N',y,len(x['member_ids'])),('R',y,len(x['fixed']))]:
        assert v[q].shape==(len(plan),n) and np.isfinite(v[q]).all(),(t,q,v[q].shape)
    if 'keys' in y:assert list(y['keys'])==plan
    m=dict(xyz=x['xyz_m'],edges=x['connectivity'],node_ids=x['node_ids'],member_ids=x['member_ids'],
           mode='H',E=x['E_Pa'],A=x['area_m2'],rho=x['density_kg_m3'],fixed=x['fixed'])
    job='m%02d'%(cross.index(t)+1);folder=OUT/'mapdl'/job
    keys=KEYS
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
        row=dict(**info,key=key,job=job,step_file=h,deck_sha=r['deck_sha'],F_sha=hasharr(F),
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
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--execute',action='store_true',help='launch missing MAPDL jobs')
    cli.add_argument('--first',action='store_true',help='verify only the first pilot')
    args=cli.parse_args()
    results=[]
    for t in (cross[:1] if args.first else cross):
        print(t,flush=True)
        results.extend(run(t,args.execute))
    if not args.first:
        assert [(r['tag'],r['key']) for r in results]==[(t,k) for t in cross for k in KEYS]
        assert len({r['parent'] for r in results})==len(cross)
        table('mapdl.csv',results)
    print('passed',len(results),{q:max(r[q+'_rel'] for r in results) for q in ('applied','u','N','native','R')})
