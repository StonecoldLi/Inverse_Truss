"""Generate new developer observations, seal pre-ranking predictions then hand off for scoring."""
import os,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from pathlib import Path
import psutil,threadpoolctl,time,json,hashlib
from infer import predict
R=Path(__file__).resolve().parent
P=R.parents[3]
W=P/'stage_2/S2-03/work'
R1=P/'stage_1/T03-A/registry'
pilot='--pilot' in sys.argv
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
sources={};outputs={}
def src(f):
    sources[str(f.relative_to(P))]=digest(f)
    return f
def chk():
    np.eye(2)@np.eye(2)
    pp=threadpoolctl.threadpool_info()
    assert pp and all(t['num_threads']==1 for t in pp)
    return pp
def arr(f):
    with np.load(src(f),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def rng(j,g):return np.random.default_rng([2026122516,j,g])
def main():
    t=time.perf_counter();b=chk()
    for f in ['plan.md','infer.py','simulate.py']:src(R/f)
    n=24 if pilot else 18000
    names=['z01','z10','z100','xyz01','xyz10','xyz100','main100']
    steps={nm:([1,14,26,64] if nm!='main100' else [1,39,64,100]) for nm in names}
    configs=np.array([nm+'_'+str(a) for nm in names for a in steps[nm]])
    sc=np.full((n*3,len(configs)),np.nan)
    pt=np.zeros_like(sc);ids=np.full((*sc.shape,3),-2,'i2')
    gs=(np.full(n*3,25) if pilot else rng(1,0).integers(25,55,3*n))
    truth=np.full(3*n,-1,'i2');d=np.zeros(3*n);nc=[];buf=[]
    for g in np.unique(gs):
        idx=np.nonzero(gs==g)[0]
        X=arr(R1/('%d.npz'%g))
        O=arr(W/'artifacts'/('pilot' if g in (35,44,53) else 'design')/('g%d'%g)/'operator.npz')
        z=X['free']%3==2
        role=X['member_role'];rho=X['rho'];G=O['G']
        assert np.allclose(X['N'],O['N']) and np.array_equal(X['member_ids'].astype(int),np.arange(1,1+len(role)))
        masks=[O['1_z'],O['10_z'],np.where(z)[0],O['1_xyz'],O['10_xyz'],np.arange(len(z)),np.arange(len(z))]
        for k in [0,1]:
            assert np.all(z[masks[k]]) and np.array_equal(np.unique(X['free'][masks[k]]//3),np.unique(X['free'][masks[k+3]]//3))
            assert len(masks[k+3])==3*len(masks[k])
        st=rng(2,int(g));r,cl=np.unique(role,return_inverse=True);assert len(r)==3
        didx=idx[idx>=2*n];h=st.integers(3,size=len(didx))
        for k in range(3):
            loc=didx[h==k]
            truth[loc]=st.choice(np.where(cl==k)[0],size=len(loc))
        d[didx]=st.choice([.10,.25],size=len(didx))
        eps=rng(3,int(g)).standard_normal((len(idx),len(z),2))
        assert (truth[didx]>=0).all()
        for h,(nm,m) in enumerate(zip(names,masks)):
            nc.append((g,h,len(m),len(np.unique(X['free'][m]//3))))
            std=O['sigma'][m] if nm=='main100' else .01
            T=((G[:,m,None]*O['N'][:,None,:])/(np.sqrt(2.)*std)).reshape(len(rho),-1)
            base=eps[:,m].reshape(len(idx),-1)
            j=truth[didx];dc=d[didx]
            shifts=T[j]*(dc/(1.-rho[j]*dc))[:,None]
            for k,a in enumerate(steps[nm]):
                y=base.copy()
                y[-len(j):]+=np.sqrt(a)*shifts
                sc[idx,4*h+k],ids[idx,4*h+k],pt[idx,4*h+k]=predict(y,np.sqrt(a)*T,rho,role)
                if psutil.Process().memory_info().peak_wset>3*1024**3:raise MemoryError('3 GiB')
        buf.append((int(g),len(idx),time.perf_counter()-t))
        print(g,len(idx),round(buf[-1][2],2),flush=True)
        del O,X,G,T,eps,base,shifts,y
    assert np.isfinite(sc).all() and np.isfinite(pt).all() and ids.min()>=-1
    assert (truth[:2*n]==-1).all() and (truth[2*n:]>=0).all()
    if not pilot:
        sub=R/'submission.npz'
        np.savez_compressed(sub,configs=configs,score=sc,ids=ids,point=pt)
        outputs[sub.name]=digest(sub)
        (R/'submission.sha256').write_text(outputs[sub.name]+'\n',encoding='ascii')
        labels=R/'design_and_keys.npz'
        np.savez_compressed(labels,graph=gs,cost=np.array(nc),member0=truth,loss=d,stage=np.repeat([0,1,2],n))
        outputs[labels.name]=digest(labels)
    assert all(digest(P/name)==v for name,v in sources.items())
    info=dict(before=b,after=chk(),numpy=np.__version__,python=sys.version,pilot=pilot,ngroups=3,n=n,by_graph=buf,wall=time.perf_counter()-t,peak=psutil.Process().memory_info().peak_wset,inputs=sources,outputs=outputs)
    (R/('pilot.json' if pilot else 'simulation.json')).write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('elapsed',info['wall'],'peak MiB',info['peak']/2**20)
if __name__=='__main__':main()
