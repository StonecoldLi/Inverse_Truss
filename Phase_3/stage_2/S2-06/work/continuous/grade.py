"""Evaluate saved predictions without access to active inference."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path as P
import hashlib,json,time,numpy as np,pandas as pd,psutil,threadpoolctl
from scipy.stats import beta
R=P(__file__).resolve().parent;root=R.parents[3]
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def interval(k,n):
    a=.05/48
    return beta.ppf(a,k,n+1-k) if k else 0.,beta.ppf(1-a,k+1,n-k) if k<n else 1.
def run():
    start=time.perf_counter()
    before=threadpoolctl.threadpool_info()
    sim=json.loads((R/'simulation.json').read_text(encoding='utf-8'))
    files=['submission.npz','submission.sha256','keys.npz','simulation.json','grade.py','plan.md']
    checks={k:digest(R/k)for k in files}
    assert checks['submission.npz']==(R/'submission.sha256').read_text(encoding='ascii').strip()
    for f,v in sim['outputs'].items():assert v==checks[f]
    with np.load(R/'submission.npz')as z:design=z['designs'];modes=z['modes'];score=z['score'];ids=z['ids'];point=z['point']
    with np.load(R/'keys.npz')as z:gs=z['gs'];e=z['truth'];d=z['d'];du=z['continuous']
    n=sim['n'];assert n==60000
    assert (d[:2*n]==0).all() and (e[:2*n]<0).all() and (e[2*n:]>=0).all()
    assert list(design)==['z_55','xyz_35'] and list(modes)==['A_cont','B_cont','A_disc','B_disc','B_proj','B_loadproj']
    cuts=np.sort(score[:n],axis=0)[57599]
    assert (cuts[:,4]==cuts[:,5]).all() and np.array_equal(cuts[:,0:2],cuts[:,2:4])
    score,ids,point,gs,e,d,du=[v[n:]for v in [score,ids,point,gs,e,d,du]]
    ds=np.stack([du,du,d,d,du,du],axis=1)
    alert=score>cuts[None,:,:]
    plenty=(ids>=0).sum(axis=3)
    attend=alert&(point>0)
    assert ((ids[:,:,:,0][attend]>=0)).all()
    pre=(ids[n:]==e[n:,None,None,None]).any(axis=3)
    hit=pre&alert[n:];right=(ids[n:,:,:,0]==e[n:,None,None])&attend[n:]
    theta=point[n:]*attend[n:];D=ds[n:,None,:]
    l1=np.where(right,abs(D-theta),D+theta)
    by=[];overall=[];ex=[];groups=[];pairs=[]
    boots=np.random.default_rng(2026122542).integers(0,30,(10000,30))
    perm=np.repeat(np.arange(25,55),2)
    roles=np.full(n,'','U17')
    for g in range(25,55):
        f=root/'stage_1/T03-A/registry'/f'{g}.npz'
        assert digest(f)==sim['inputs'][str(f.relative_to(root))]
        with np.load(f) as z:
            mask=gs[n:]==g
            roles[mask]=z['member_role'][e[n:][mask]]
    def pair(a,b,masks):
        diff=a.astype('i4')-b.astype('i4')
        val=np.array([np.mean(diff[m])for m in masks])
        lo,hi=np.quantile(val[boots].mean(axis=1),[.025,.975])
        return int(np.sum(diff>0)),int(np.sum(diff<0)),val.mean(),lo,hi
    gh=[gs[:n]==g for g in range(25,55)];gd=[gs[n:]==g for g in range(25,55)]
    for j,design_name in enumerate(design):
        for i,mode in enumerate(modes):
            a=alert[:n,j,i];u=hit[:,j,i];v=right[:,j,i]
            def metrics(x,y):
                n0=x.sum();n1=y.sum();t=int(a[x].sum());h=int(u[y].sum())
                good=v&y
                return dict(design=design_name,mode=mode,cut=cuts[j,i],h=n0,n=n1,fp=t,fp_rate=t/n0,healthy_publish=attend[:n,j,i][x].sum(),pre=pre[:,j,i][y].sum(),alarm=alert[n:,j,i][y].sum(),refuse=((plenty[n:,j,i]==0)&alert[n:,j,i]&y).sum(),hit=h,hit_rate=h/n1,unique=v[y].sum(),pub=attend[n:,j,i][y].sum(),missed=n1-attend[n:,j,i][y].sum(),wrong_first=attend[n:,j,i][y].sum()-v[y].sum(),wrong_list=(plenty[n:,j,i][y]*alert[n:,j,i][y]).sum()-h,loss=ds[n:,i][y].mean(),l1=l1[:,j,i][y].mean(),mae=l1[:,j,i][good].mean() if good.any() else None,failed=0)
            tot=metrics(np.ones(n,bool),np.ones(n,bool))
            tot['fp_lo'],tot['fp_hi']=interval(tot['fp'],n)
            tot['hit_lo'],tot['hit_hi']=interval(tot['hit'],n)
            overall.append(tot)
            ex.append(metrics(~np.isin(gs[:n],[35,45]),~np.isin(gs[n:],[35,45])))
            for g,(m,h) in enumerate(zip(gh,gd),25):by.append(dict(g=g,**metrics(m,h)))
            for role in np.unique(roles):
                sel=roles==role
                groups.append(dict(design=design_name,mode=mode,role=role,n=sel.sum(),hit=u[sel].sum(),unique=v[sel].sum(),l1=l1[:,j,i][sel].mean()))
            comp={1:[0],3:[2],4:[1],5:[4]} .get(i,[])
            for baseline in comp:
                for event,now,ref,masks in [('alarm0',a,alert[:n,j,baseline],gh),('hit',u,hit[:,j,baseline],gd)]:
                    win,lose,mean,lo,hi=pair(now,ref,masks)
                    pairs.append(dict(design=design_name,mode=mode,base=modes[baseline],event=event,add=win,drop=lose,avg30=mean,lo30=lo,hi30=hi))
    out={}
    for k,v in [('overall',overall),('by_graph',by),('excluded_two',ex),('by_role',groups),('paired',pairs)]:
        nm=k+'.csv';pd.DataFrame(v).to_csv(R/nm,index=False,float_format='%.14g')
        out[nm]=digest(R/nm)
    post=threadpoolctl.threadpool_info()
    assert all(e['num_threads']==1 for e in before+post)
    assert all(checks[k]==digest(R/k)for k in checks)
    (R/'grade.json').write_text(json.dumps(dict(files=checks,outputs=out,before=before,after=post,wall=time.perf_counter()-start,peak=psutil.Process().memory_info().peak_wset),indent=2),encoding='utf-8')
    print(pd.DataFrame(overall)[['design','mode','fp','fp_rate','fp_hi','hit','hit_rate','hit_lo','unique','l1','mae']].to_string(index=False))
if __name__=='__main__':run()
