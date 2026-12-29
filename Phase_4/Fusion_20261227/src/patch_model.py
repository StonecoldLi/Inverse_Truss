"""Conditional numerical experiment using the measured bottom-surface patch only.
The model and all observations are synthetic. No field displacement or damage labels.
"""
from common import *
import sys,os,subprocess,tempfile
from scipy.special import logsumexp
sys.path.insert(0,str(ROOT/'Phase_3/Inverse_20261226/toolkit'))
from scorer import Model,calibrate,release
from integrals import evidence
from geometry import ij
def get_model(tag,soft,override=None,subset=None):
    p=read(R/f'nodes{tag}.csv')
    ids=[int(v['node']) for v in p if np.isfinite(float(v['x']))]
    full_ids=[1,2,3,4,5,6,7,9]
    if subset is None:assert ids==full_ids
    else:
        assert set(subset)<=set(ids) and set(subset)<=set(full_ids)
        ids=list(subset)
    nd=3*len(ids)
    coords=np.array([[float(p[i-1][k]) for k in 'xyz'] for i in ids])
    # Intrinsic axes defined in each patch independently by the same node labels.
    e=coords[ids.index(5 if 5 in ids else 4)]-coords[2];e/=np.linalg.norm(e)
    n=np.cross(e,coords[ids.index(9)]-.5*(coords[0]+coords[1]));n/=np.linalg.norm(n)
    a=(coords-coords[3])@np.array([e,np.cross(n,e),n]).T
    if override is not None:a=override
    edges=[v for v in read(R/'chords.csv') if int(v['admit']) and np.isfinite(float(v['gap']))]
    edges=[v for v in edges if int(v['i']) in ids and int(v['j']) in ids]
    ends=np.array([[ids.index(int(v[k])) for k in ['i','j']] for v in edges]);m=len(edges)
    assert m==(13 if subset is None else 11)
    lvec=a[ends[:,1]]-a[ends[:,0]];L=np.linalg.norm(lvec,axis=1);d=lvec/L[:,None]
    role=np.where(abs(d[:,0])<.3,'long',np.where(d[:,0]*d[:,1]>0,'slash','backslash'))
    k=2.06e11*.01/L
    B=np.zeros((m,nd))
    for r,(i,j) in enumerate(ends):
        B[r,3*i:3*i+3]=-d[r];B[r,3*j:3*j+3]=d[r]
    springs=np.full(nd,5.e7)
    if soft:springs[np.repeat(np.isin(ids,[4,6,7]),3)]=5e4
    K=(B.T*k)@B+np.diag(springs)
    np.linalg.cholesky(K)
    F=np.zeros((24,3))
    # Synthetic loads, none represents the site. Normalize each by its healthy
    # maximum component for the 22 model only, freeze for 23.
    F[2::3,0]=-np.array([1.,2.,0.,3.,.3,1.,2.,.5])
    F[::3,1]=[1,0,0,1,0,2,.1,0];F[1::3,1]=[0,1,.3,0,1,-1,-2,0]
    F[1::3,2]=[1,-1,0,0,0,.25,.25,2.5];F[2::3,2]=[0,-1,-2,0,-1,0,-.5,-1]
    F=F.reshape(-1,3,3)[[full_ids.index(i) for i in ids]].reshape(nd,3)
    if tag=='22':
        scale=.001/np.max(abs(np.linalg.solve(K,F)),axis=0)
    else: scale=get_model('22',soft,subset=subset)['scale']
    F*=scale
    u=np.linalg.solve(K,F);N=k[:,None]*(B@u)
    V=np.linalg.solve(K,B.T);rho=k*(B*V.T).sum(1)
    D=V.T[:,:,None]*N[:,None,:]
    err=0
    for j in range(m):
        k2=k.copy();k2[j]*=.80
        test=np.linalg.solve((B.T*k2)@B+np.diag(springs),F)
        err=max(err,np.max(abs(test-u-.20/(1-rho[j]*.20)*D[j])))
    assert err<1.e-11 and np.max(abs(K@u-F))<1e-6
    return dict(tag=tag,soft=int(soft),ids=ids,xyz=a,edges=[int(v['edge']) for v in edges],ends=ends,L=L,k=k,roles=role.tolist(),springs=springs,F=F,B=B,K=K,scale=scale,u=u,N=N,V=V,rho=rho,D=D,cond=np.linalg.cond(K),err=err)
def generate_apdl(models):
    # Auxiliary axial links to fixed nodes realize the specified translation springs.
    code=['FINISH','/CLEAR,NOSTART','/FILNAME,fieldqa']
    for it,m in enumerate(models):
        code+=['/PREP7','ALLSEL,ALL']+(['EDELE,ALL','NDELE,ALL'] if it else [])+['ET,1,LINK180','MP,EX,1,2.06E11']
        for ii,A in enumerate([.01,5.e7/2.06e11,5.e4/2.06e11],1):
            code+=[f'SECTYPE,{ii},LINK',f'SECDATA,{A:.15e}']
        def node(i,x):return 'N,'+str(i)+','+','.join('%.14e'%v for v in x)
        code.extend(node(i+1,x)for i,x in enumerate(m['xyz']))
        code+=['TYPE,1','MAT,1','SECNUM,1']
        code.extend(f'EN,{r+1},{i+1},{j+1}' for r,(i,j) in enumerate(m['ends']))
        for j,k in enumerate(m['springs']):
            i,r=divmod(j,3)
            code+=[node(9+j,m['xyz'][i]+np.eye(3)[r]),'SECNUM,'+('2' if k>1e6 else '3'),f'EN,{14+j},{i+1},{9+j}',f'D,{9+j},ALL,0']
        code+=['FINISH','/SOLU','ANTYPE,STATIC,NEW','NLGEOM,OFF','OUTRES,ALL,ALL']
        for k in range(3):
            code+=['FDELE,ALL,ALL',f'TIME,{k+1}']
            code.extend(f'F,{i//3+1},F{"XYZ"[i%3]},{f:.15e}' for i,f in enumerate(m['F'][:,k]) if f!=0)
            code+=['SOLVE']
        code+=['FINISH','/POST1',f'*CFOPEN,export{it},txt']
        for k in range(3):
            code+=[f'SET,{k+1}','ETABLE,ERAS','ETABLE,AX,SMISC,1']
            for i in range(1,9):
                code.extend(f'*GET,U{r},{ "NODE"},{i},U,{r}' for r in 'XYZ')
                code+=['*VWRITE,UX,UY,UZ','(3E25.16)']
            for i in range(1,14):
                code+=[f'*GET,AN,ELEM,{i},ETAB,AX','*VWRITE,AN','(E25.16)']
        code+=['*CFCLOS','FINISH']
    code+=['/EXIT,NOSAVE']
    (R/'fieldqa.inp').write_text('\n'.join(code)+'\n',encoding='ascii')
def run_apdl(models):
    import shutil
    exe=Path(r'D:\Program Files\ANSYS Inc\v212\ansys\bin\winx64\ANSYS212.exe')
    with tempfile.TemporaryDirectory(prefix='p4qa_',ignore_cleanup_errors=True) as temp:
        p=Path(temp)
        shutil.copyfile(R/'fieldqa.inp',p/'job.inp')
        r=subprocess.run([str(exe),'-b','-smp','-np','1','-j','fieldqa','-i','job.inp','-o','job.out'],cwd=p,env=os.environ.copy(),timeout=180,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if (p/'job.out').exists():shutil.copyfile(p/'job.out',W/'apdl.out')
        if r.returncode:raise RuntimeError((r.returncode,r.stdout[-300:],r.stderr[-300:]))
        for i in range(len(models)):shutil.copyfile(p/f'export{i}.txt',R/f'apdl{i}.txt')
def check_apdl(models):
    rows=[]
    for i,m in enumerate(models):
        a=np.fromstring((R/f'apdl{i}.txt').read_text(),sep=' ').reshape(3,37)
        for j in range(3):
            u,N=m['u'][:,j],m['N'][:,j]
            row=dict(epoch=m['tag'],soft=m['soft'],load=j+1,u_m=np.max(abs(a[j,:24]-u)),force_N=np.max(abs(a[j,24:]-N)),rel_u=np.linalg.norm(a[j,:24]-u)/np.linalg.norm(u),rel_N=np.linalg.norm(a[j,24:]-N)/np.linalg.norm(N))
            rows.append(row)
    save('apdl_check.csv',rows)
    print('max APDL relative discrepancies',max(r['rel_u'] for r in rows),max(r['rel_N'] for r in rows))
    assert max(r['rel_u'] for r in rows)<1.e-7 and max(r['rel_N'] for r in rows)<2.e-5
def calc(a,y,check=False):
    p=y@a.T.T
    s,b,r=np.broadcast_arrays(a.s,p,a.rho)
    v=evidence('B',s.ravel(),b.ravel(),r.ravel(),return_moments=False)[0].reshape(p.shape)+a.log_prior
    ix=np.argsort(-v,axis=1)[:,:3]
    v3=np.take_along_axis(v,ix,axis=1);score=logsumexp(v3,axis=1)
    z=ix[:,0];c=np.clip(p[np.arange(len(z)),z]/a.s[z]**2,a.lo[z],a.hi[z]);d=c/(1+a.rho[z]*c)
    if check:
        for k in range(12):
            pred=a.score(y[k].reshape(a.shape)*a.sigma,return_moments=False)
            assert abs(score[k]-pred['score'])<1e-6 and (ix[k]+1).tolist()==pred['pre'] and abs(d[k]-pred['point'])<1e-8
    return score,ix,d
def trial(t,m,sd):
    rng=np.random.default_rng([20261227,301])
    a=Model(m['D'][:,:,:2]*1e6,m['rho'],m['roles'],sd)
    s=calc(a,rng.standard_normal((12000,48)),True)[0]
    tau=calibrate(s,.04)['tau'];up=calibrate(s,.005)['tau']
    n=13*600;truth=np.arange(n)%13
    d=rng.uniform(.10,.25,n);c=d/(1-t['rho'][truth]*d)
    clean=c[:,None,None]*t['D'][truth]
    h=rng.standard_normal((10000,48));out=[]
    e=rng.standard_normal((n,48))
    for mode in ['paired','nominal_only']:
        offset=(t['u'][:,:2]-m['u'][:,:2]).ravel()*1e6/a.sigma if mode=='nominal_only' else 0
        hs=calc(a,h+offset)[0]
        y=clean[:,:,:2].reshape(n,48)*1e6/a.sigma+e+offset
        score,top,est=calc(a,y,True)
        hit=(top==truth[:,None]).any(1)&(score>tau);leader=top[:,0];write=score>up
        ok=write&(leader==truth)
        pred=write*est/(1-est*m['rho'][leader])
        res=(t['u'][:,2]-m['u'][:,2])+clean[:,:,2]
        new=res-pred[:,None]*m['D'][leader,:,2]
        rms=lambda x:np.linalg.norm(x,axis=1)/np.sqrt(x.shape[1])*1e6
        out.append(dict(boundary=['stiff','soft'][t['soft']],true=t['tag'],model=m['tag'],reference=mode,sd_um=sd,n=n,nH=len(h),FA=np.mean(hs>tau),H_write=np.mean(hs>up),hit3=hit.mean(),correct_write=ok.mean(),wrong_write=(write&~ok).mean(),no_write=(~write).mean(),rms_before_um=rms(res).mean(),rms_after_um=rms(new).mean(),worse=np.mean(rms(new)>rms(res)+1e-8),tau=tau,strict=up))
    return out
if __name__=='__main__':
    models=[get_model(tag,soft) for soft in [False,True] for tag in ['22','23']]
    generate_apdl(models)
    report('conditional_models.json',dict(disclaimer='Numerical proxy only. Observed surface trace, hypothetical metre scale, EA, springs, loads. Not a site model.',models=models))
    if '--ansys' in sys.argv:run_apdl(models)
    if (R/'apdl0.txt').exists():check_apdl(models)
    results=[];checks=[]
    for t in models:
        checks.append(dict(epoch=t['tag'],soft=t['soft'],cond=t['cond'],rank=np.linalg.matrix_rank(t['K']),max_residual_N=np.max(abs(t['K']@t['u']-t['F'])),max_rank1_error_m=t['err'],peak_um=np.max(abs(t['u']))*1e6,max_abs_N=np.max(abs(t['N']))))
        for m in models:
            if m['soft']!=t['soft']: continue
            for sd in [1.25,10.,100.,1000.]:
                results+=trial(t,m,sd)
    save('patch_trials.csv',results);save('patch_checks.csv',checks)



