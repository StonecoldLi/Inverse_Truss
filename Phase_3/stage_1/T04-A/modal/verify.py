"""Read-only replay QA. Numerical derivative witness on graph 50 via all eigenvectors."""
import os,sys,platform,hashlib,csv,io,json,time,traceback,datetime
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['MKL_DYNAMIC']='FALSE'
import numpy as np
from scipy.linalg import eigh
import scipy,psutil,threadpoolctl

D=Path(__file__).resolve().parent;S=D.parents[1];base=S/'T03-A'
log=D/'logs/20261222_193354_951974/receipt.json'
A=D/'audit'
run='qa_'+datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
out=D/'logs'/run
out.mkdir()
sha=lambda b:hashlib.sha256(b).hexdigest()
events=[];inputs={};outputs={};allowed={base/'registry/50.npz',base/'manifest.csv'}
def watch(e,args):
    if e!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(S.parents[1]):return
    w=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    ok=p.is_relative_to(out) or (not w and (p.is_relative_to(D) or p in allowed))
    events.append((p.relative_to(S.parents[1]).as_posix(),w,ok))
    if not ok:raise PermissionError(p)
def raw(p):
    data=p.read_bytes();inputs[p.relative_to(S).as_posix()]=sha(data)
    return data
def loadcsv(p):return list(csv.DictReader(raw(p).decode('utf-8-sig').splitlines()))
def write(name,data):
    (out/name).write_bytes(data);outputs[name]=sha(data)
def save(name,t):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=t[0].keys(),lineterminator='\n');w.writeheader();w.writerows(t)
    write(name,b.getvalue().encode('utf-8-sig'))

def derivative_check(z):
    # Cross-check the g50 warnings without borrowing eigenvectors, K, M, Jacobian or solver code.
    p=base/'registry/50.npz'
    manifest={r['file']:r['sha256'] for r in loadcsv(base/'manifest.csv')}
    assert inputs['T03-A/manifest.csv']=='b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7'
    buf=raw(p)
    assert sha(buf)==manifest['registry/50.npz']
    with np.load(io.BytesIO(buf),allow_pickle=False) as src:
        xy,conn,members,free,visible=(src[k] for k in ['xyz_m','connectivity','member_ids','free','pick'])
        kg=src['ball_mass_kg']+src['other_mass_kg']
        area,elastic,density=(src[k] for k in ['area_m2','E_Pa','density_kg_m3'])
    n=xy.size
    K=np.zeros((n,n));M=np.diag(np.repeat(kg,3))
    B=np.zeros((len(members),n))
    for i,(q,r) in enumerate(conn):
        d=xy[r]-xy[q];ell=np.sqrt(d@d)
        scale=np.sqrt(area[i]*elastic[i]/ell)
        v=np.r_[-d,d]*scale/ell
        dofs=np.r_[3*q:3*q+3,3*r:3*r+3]
        B[i,dofs]=v
        ix=np.ix_(dofs,dofs)
        K[ix]+=np.outer(v,v)
        M[ix]+=area[i]*density[i]*ell*np.kron(np.array([[2.,1.],[1.,2.]]),np.eye(3))/6.
    take=np.ix_(free,free)
    lam,phi=eigh(K[take],M[take],driver='gvd',check_finite=True)
    assert np.all(lam>0)
    vis=phi[np.searchsorted(free,visible*3+2)]
    H=B[:,free]@phi
    a=vis[:,:6]
    mag=np.linalg.norm(a,axis=0)
    Y=a/mag
    # Dense and sparse solves may orient signs differently at almost symmetric extrema.
    table=[]
    for k in range(6):
        df=-(H[:,k]**2)/(2*lam[k]*.001*np.sqrt(2))
        den=lam-lam[k];den[k]=np.inf
        coeff=H[:,k,None]*H/den
        proj=coeff@vis.T
        shape=(proj-np.outer(proj@Y[:,k],Y[:,k]))/mag[k]
        shape/=np.sqrt(2.)*.01/np.sqrt(len(visible))
        ref=z['shape_T'].reshape(len(members),6,-1)[:,k]
        sign=np.sign(np.sum(ref*shape)) or 1.
        err=np.linalg.norm(ref-sign*shape,axis=1)
        scale=np.linalg.norm(ref,axis=1)
        f_err=np.abs(df-z['freq_T'][:,k])
        table.append(dict(mode=k+1,members=len(members),full_Hz=np.sqrt(lam[k])/(2*np.pi),sign=int(sign),
                      max_freq_abs=float(max(f_err)),max_shape_abs=float(max(err)),
                      member2_freq_abs=float(f_err[members=='2'][0]),member2_shape_abs=float(err[members=='2'][0])))
        assert (f_err<1e-7*(1+abs(df))).all() and (err<1e-7*(1+scale)).all(),table[-1]
    save('g50_full_spectrum.csv',table)
    return len(lam),len(members)*6

def test():
    t=json.loads(raw(log).decode('utf-8'))
    assert t['ok'] and not t['blocked']
    for key,value in t['outputs'].items():
        assert sha(raw(D/key))==value,key
    for key in ['protocol.md','generate.py']:
        p=D/key
        assert sha(raw(p))==t['inputs'][p.relative_to(S).as_posix()]
    states=loadcsv(A/'states.csv');pairs=loadcsv(A/'pairs.csv')
    bykey={(r['g'],int(r['row']),int(r['mode'])):r for r in pairs}
    assert len(bykey)==len(pairs)==7200
    n_valid=0;changes=[]
    for r in loadcsv(A/'graphs.csv'):
        g=r['g'];p=int(r['p']);m=int(r['m'])
        with np.load(io.BytesIO(raw(D/f'data/{g}.npz')),allow_pickle=False) as z:
            assert sorted(z.files)==sorted('row freq_y shape_y freq_T shape_T valid'.split())
            fy,sy,ft,st,ok,keys=(z[k] for k in ['freq_y','shape_y','freq_T','shape_T','valid','row'])
            assert fy.shape==(40,6) and sy.shape==(40,6*p) and ft.shape==(m,6) and st.shape==(m,6*p)
            assert ok.shape==(40,6) and ok.dtype==bool and keys.shape==(40,) and len(set(keys))==40
            assert np.all(ok.any(axis=1)) and np.isfinite(fy).all() and np.isfinite(sy).all()
            assert np.isfinite(ft).all() and np.isfinite(st).all()
            assert not fy[~ok].any() and not sy[~np.repeat(ok,p,axis=1)].any()
            assert np.max(ft)<=0
            if g=='50':receipt['dense_dof'],receipt['dense_comparisons']=derivative_check(z)
            health=[i for i,k in enumerate(keys) if bykey[g,k,1]['scope']=='healthy']
            assert len(health)==12 and (ok[health]==ok[health[0]]).all()
            for i,k in enumerate(keys):
                for j in range(6):
                    row=bykey[g,k,j+1]
                    assert int(row['valid'])==int(ok[i,j])
                    if ok[i,j]!=ok[health[0],j]:
                        changes.append(dict(g=g,row=k,mode=j+1,scope=row['scope'],base_valid=int(ok[health[0],j]),valid=int(ok[i,j]),MAC=row['MAC'],margin=row['margin']))
            n_valid+=int(ok.sum())
    save('availability_changes.csv',changes)
    groups=[]
    for cond in ['healthy','primary','strong','pair']:
        rows=[r for r in states if r['scope']==cond]
        c=[r for r in pairs if r['scope']==cond]
        groups.append(dict(scope=cond,n=len(rows),usable=sum(int(r['valid']) for r in c),attempt=len(c),
               shape_components=sum(int(r['valid_shape']) for r in rows),
               low_mac=sum(float(r['MAC'])<.5 for r in c),ambiguous=sum(float(r['margin'])<=.05 for r in c),
               quality_changes=sum(r['scope']==cond for r in changes),
               **{k+'_median':float(np.median([float(r[k]) for r in rows]))
                   for k in ['freq_whitened','freq_linear_abs','shape_whitened','shape_linear_abs']}))
    assert sum(r['usable'] for r in groups)==n_valid
    save('by_scope.csv',groups)
    receipt['n_valid']=n_valid
    receipt['total']=len(pairs)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    start=time.perf_counter();sys.addaudithook(watch)
    receipt=dict(command=[sys.executable,'-I','-B','verify.py'],python=sys.version,processor=platform.processor(),numpy=np.__version__,
        scipy=scipy.__version__,before=threadpoolctl.threadpool_info(),inputs=inputs,outputs=outputs,ok=False)
    try:
        write('source.py.txt',raw(D/'verify.py'))
        test()
        receipt['after']=threadpoolctl.threadpool_info()
        assert all(q['num_threads']==1 for q in receipt['before']+receipt['after'])
        receipt['ok']=True
    except BaseException:
        receipt['error']=traceback.format_exc()
        raise
    finally:
        receipt.update(seconds=time.perf_counter()-start,blocked=sum(not x[2] for x in events),events=len(events),
                       peak_bytes=psutil.Process().memory_info().peak_wset)
        write('events.json',json.dumps(events,indent=2).encode())
        (out/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding='utf-8')
        print(run,'success',receipt['ok'],receipt['seconds'])
