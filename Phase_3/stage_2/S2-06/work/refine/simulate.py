"""Generate new developer observations, seal pre-ranking predictions then hand off for scoring."""
import os,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from pathlib import Path
import psutil,threadpoolctl,time,json,hashlib
from infer import prefix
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
def rng(j,g):return np.random.default_rng([2026122531,j,g])
def main():
    t=time.perf_counter();b=chk()
    for f in ['plan.md','infer.py','simulate.py']:src(R/f)
    ncal,n=(24,24) if pilot else (120000,200000)
    nt=ncal+n+n
    rates=np.arange(25,61,5)
    configs=np.array([s+'_'+str(a) for s,ac in [('z',rates[4:]),('xyz',rates[:4])] for a in ac])
    sc=np.full((nt,len(configs)),np.nan)
    pt=np.zeros_like(sc);ids=np.full((*sc.shape,3),-2,'i2')
    gs=(np.full(nt,25) if pilot else rng(1,0).integers(25,55,nt))
    truth=np.full(nt,-1,'i2');d=np.zeros(nt);nc=[];buf=[]
    for g in np.unique(gs):
        idx=np.nonzero(gs==g)[0]
        X=arr(R1/('%d.npz'%g))
        O=arr(W/'artifacts'/('pilot' if g in (35,44,53) else 'design')/('g%d'%g)/'operator.npz')
        z=X['free']%3==2
        role=X['member_role'];rho=X['rho'];G=O['G']
        assert np.allclose(X['N'],O['N']) and np.array_equal(X['member_ids'].astype(int),np.arange(1,1+len(role)))
        zz=O['100_z']
        assert (X['free'][zz]%3==2).all() and len(np.unique(zz))==z.sum()
        addr=X['free'][zz,None]//3*3+np.arange(3)
        sel=np.searchsorted(X['free'],addr)
        assert (X['free'][sel]==addr).all() and (sel[:,2]==zz).all()
        assert np.array_equal(zz[:len(O['10_z'])],O['10_z'])
        levels=(len(zz)*rates+99)//100
        for h,num in enumerate(levels):
            nc.append((g,h-4,num,num) if h>=4 else (g,h+4,num*3,num))
        st=rng(2,int(g));r,cl=np.unique(role,return_inverse=True);assert len(r)==3
        didx=idx[idx>=(n+ncal)];h=st.integers(3,size=len(didx))
        for k in range(3):
            loc=didx[h==k]
            truth[loc]=st.choice(np.where(cl==k)[0],size=len(loc))
        d[didx]=st.choice([.10,.25],size=len(didx))
        maker=rng(3,int(g))
        sel=sel[:levels[-1]]
        T=G[:,sel,None]*O['N'][:,None,None,:]/(np.sqrt(2)*.00125)
        for st0 in range(0,len(idx),512):
            rows=idx[st0:st0+512]
            eps=maker.standard_normal((len(rows),len(z),2))
            y=eps[:,sel,:]
            use=rows[rows>=ncal+n]
            if len(use):
                jj=truth[use];dc=d[use]
                y[-len(jj):]+=T[jj]*(dc/(1.-rho[jj]*dc))[:,None,None,None]
            sc[rows],ids[rows],pt[rows]=prefix(y,T,rho,role,levels)
            if psutil.Process().memory_info().peak_wset>3*1024**3:raise MemoryError('3 GiB')
        buf.append((int(g),len(idx),time.perf_counter()-t))
        print(g,len(idx),round(buf[-1][2],2),flush=True)
        del O,X,G,T,eps,y
    assert np.isfinite(sc).all() and np.isfinite(pt).all() and ids.min()>=-1
    assert (truth[:(n+ncal)]==-1).all() and (truth[(n+ncal):]>=0).all()
    if not pilot:
        sub=R/'submission.npz'
        np.savez_compressed(sub,configs=configs,score=sc,ids=ids,point=pt)
        outputs[sub.name]=digest(sub)
        (R/'submission.sha256').write_text(outputs[sub.name]+'\n',encoding='ascii')
        labels=R/'design_and_keys.npz'
        np.savez_compressed(labels,graph=gs,cost=np.array(nc),member0=truth,loss=d,stage=np.repeat([0,1,2],[ncal,n,n]))
        outputs[labels.name]=digest(labels)
    assert all(digest(P/name)==v for name,v in sources.items())
    info=dict(before=b,after=chk(),numpy=np.__version__,python=sys.version,pilot=pilot,ngroups=3,ncal=ncal,n=n,by_graph=buf,wall=time.perf_counter()-t,peak=psutil.Process().memory_info().peak_wset,inputs=sources,outputs=outputs)
    (R/('pilot.json' if pilot else 'simulation.json')).write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('elapsed',info['wall'],'peak MiB',info['peak']/2**20)
if __name__=='__main__':main()
