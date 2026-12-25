"""Paired sensitivity study. Only generation/recording use sample identities and impairment."""
import sys,os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path as P
import time,json,hashlib,psutil,numpy as np,threadpoolctl as tc
R=P(__file__).resolve().parent;root=R.parents[3]
from predictor import fit
pilot='--pilot'in sys.argv
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
sources={}
def see(f):
    sources[str(f.relative_to(root))]=digest(f);return f
def read(f):
    with np.load(see(f))as o:return {k:o[k] for k in o.files}
def rng(j,g):return np.random.default_rng([2026122541,j,int(g)])
def pools():
    np.eye(2)@np.eye(2)
    x=tc.threadpool_info();assert x and all(q['num_threads']==1 for q in x)
    return x
def run():
    start=time.perf_counter();before=pools()
    for f in [R/'plan.md',R/'simulate.py',R/'predictor.py']: see(f)
    n=24 if pilot else 60000
    gs=np.full(n*3,25) if pilot else rng(1,0).integers(25,55,3*n)
    truth=np.full(len(gs),-1,'i2');loss=np.zeros(len(gs));cont=loss.copy()
    names=np.array(['A_cont','B_cont','A_disc','B_disc','B_proj','B_loadproj'])
    designs=np.array(['z_55','xyz_35']);scores=np.full((3*n,2,6),np.nan)
    choices=np.full((*scores.shape,3),-2,'i2');point=np.full(scores.shape,np.nan)
    details=[];sig=.00125
    for g in np.unique(gs):
        X=read(root/f'stage_1/T03-A/registry/{g}.npz')
        O=read(root/'stage_2/S2-03/work/artifacts'/('pilot' if g in (35,44,53) else 'design')/f'g{g}/operator.npz')
        free=X['free'];role=X['member_role'];rho=X['rho'];mu=O['mu'];z=O['100_z'];m=len(z)
        assert np.array_equal(free[z]%3,np.full(m,2))
        assert np.max(abs(O['N']-X['N']))<1e-7
        assert np.max(abs(mu[np.searchsorted(free,X['pick']*3+2)]-X['base']))<1e-7
        tri=free[z[:(35*m+99)//100],None]//3*3+np.arange(3);pos=np.searchsorted(free,tri)
        assert np.array_equal(free[pos],tri)
        presets=[z[:(55*m+99)//100],pos.ravel()]
        ix=np.flatnonzero(gs==g);di=ix[ix>=2*n]
        r=rng(2,g);_,cls=np.unique(role,return_inverse=True)
        group=r.integers(0,3,len(di))
        for k in range(3):
            loc=di[group==k];truth[loc]=r.choice(np.where(cls==k)[0],len(loc))
        loss[di]=r.choice([.10,.25],len(di));cont[di]=rng(4,g).uniform(.1,.25,size=len(di))
        noise=rng(3,g)
        prior=[O['G'][:,sel,None]*O['N'][:,None,:] for sel in presets]
        for first in range(0,len(ix),384):
            rows=ix[first:first+384];eps=noise.standard_normal((len(rows),len(free),2))*np.sqrt(2)*sig
            for j,sel in enumerate(presets):
                T=prior[j];u=mu[sel];err=eps[:,sel,:]
                ii=np.maximum(truth[rows],0)
                def increment(amp):
                    return T[ii]*(amp/(1.-rho[ii]*amp))[:,None,None]
                s=increment(cont[rows]);sd=increment(loss[rows])
                obs=s+err
                disc=sd+err
                scale=obs+.001*(u+s)
                def assign(first,results):
                    for a,prediction in enumerate(results,first):
                        scores[rows,j,a],choices[rows,j,a],point[rows,j,a]=prediction
                assign(0,fit(obs,T,u,rho,role,sig,False))
                if (rows<2*n).all():
                    scores[rows,j,2:4]=scores[rows,j,0:2]
                    choices[rows,j,2:4]=choices[rows,j,0:2]
                    point[rows,j,2:4]=point[rows,j,0:2]
                else:assign(2,fit(disc,T,u,rho,role,sig,False))
                assign(4,fit(obs,T,u,rho,role,sig,True))
                if (rows<n).all():
                    scores[rows,j,5]=scores[rows,j,4];choices[rows,j,5]=choices[rows,j,4];point[rows,j,5]=point[rows,j,4]
                else:
                    scale[rows<n]=obs[rows<n]
                    assign(5,fit(scale,T,u,rho,role,sig,True))
                if psutil.Process().memory_info().peak_wset>3*1024**3:raise MemoryError()
        details.append([int(g),len(ix),len(di),len(presets[0]),len(presets[1]),time.perf_counter()-start])
        print(g,len(ix),round(time.perf_counter()-start,1),flush=True)
        del X,O,prior,T
    assert np.isfinite(scores).all() and choices.min()>=-1 and np.isfinite(point).all()
    assert truth[2*n:].size==n
    assert (truth[2*n:]>=0).all() and (truth[:2*n]==-1).all()
    assert np.array_equal(scores[:2*n,:,0:2],scores[:2*n,:,2:4]) and np.array_equal(scores[:n,:,4],scores[:n,:,5])
    outputs={}
    if not pilot:
        np.savez_compressed(R/'submission.npz',designs=designs,modes=names,score=scores,ids=choices,point=point)
        outputs['submission.npz']=digest(R/'submission.npz')
        (R/'submission.sha256').write_text(outputs['submission.npz']+'\n',encoding='ascii')
        np.savez_compressed(R/'keys.npz',gs=gs,truth=truth,d=loss,continuous=cont)
        outputs['keys.npz']=digest(R/'keys.npz')
    assert all(digest(root/k)==v for k,v in sources.items())
    meta=dict(inputs=sources,outputs=outputs,before=before,after=pools(),by_graph=details,peak=psutil.Process().memory_info().peak_wset,wall=time.perf_counter()-start,n=n,python=sys.version,numpy=np.__version__)
    (R/('pilot.json' if pilot else 'simulation.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('peak in MiB',meta['peak']/2**20,'elapsed',meta['wall'])
if __name__=='__main__':run()
