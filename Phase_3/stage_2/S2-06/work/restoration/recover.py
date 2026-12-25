"""Evaluate fixed submissions on H4 and all unit load directions, SI geometry, output H4 in micrometres."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path as P
import time,sys,hashlib,json,psutil,numpy as np,pandas as pd,threadpoolctl as tc
from numpy.linalg import norm
R=P(__file__).resolve().parent
root=R.parents[3]
C=R.parent/'continuous'
pilot='--pilot' in sys.argv
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for part in iter(lambda:s.read(2**20),b''):h.update(part)
    return h.hexdigest()
src={}
def read(f,check=None):
    rel=str(f.relative_to(root));src[rel]=digest(f)
    if check is not None:assert src[rel]==check,(rel,'source changed')
    return f
def pools():
    np.eye(2)@np.eye(2)
    a=tc.threadpool_info()
    assert a and all(d['num_threads']==1 for d in a)
    return a
def peak():return int(psutil.Process().memory_info().peak_wset)
def h4(g,x,z):
    # Same arithmetic and free-vector ordering as S2-04, reviewed by hashes
    f=x['force'].reshape(2,-1).T[x['free']]
    sizes=norm(f,axis=0)
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122703,g])))
    r=rng.standard_normal(np.sum(z))
    v=r-f[z]@np.linalg.lstsq(f[z],r,rcond=None)[0]
    h=np.zeros(len(z));h[z]=v*(np.sqrt(sizes[0]*sizes[1])/norm(v))
    assert np.max(np.abs((f.T@h)/(sizes*norm(h))))<1e-10
    return h
def main():
    tic=time.perf_counter()
    before=pools()
    read(R/'plan.md');read(R/'recover.py')
    inp=json.loads(read(C/'grade.json').read_text(encoding='utf8'))
    sim=json.loads(read(C/'simulation.json',inp['files']['simulation.json']).read_text(encoding='utf8'))
    scores=pd.read_csv(read(C/'overall.csv',inp['outputs']['overall.csv'])).set_index(['design','mode'])
    trial=pd.read_csv(read(root/'stage_2/S2-04/work/H4.csv')).set_index('g')
    split=pd.read_csv(read(root/'stage_1/Stage1_Framework/split.csv')).set_index('g')
    with np.load(read(C/'submission.npz',sim['outputs']['submission.npz']))as z:
        names=z['modes'];configs=z['designs'];score=z['score'];ids=z['ids'];point=z['point']
    assert list(names)==['A_cont','B_cont','A_disc','B_disc','B_proj','B_loadproj']
    assert list(configs)==['z_55','xyz_35']
    with np.load(read(C/'keys.npz',sim['outputs']['keys.npz']))as z:
        gs=z['gs'];truth=z['truth'];disc=z['d'];cont=z['continuous']
    n=60000
    assert len(gs)==3*n and (truth[:2*n]==-1).all() and (truth[2*n:]>=0).all()
    cuts=np.sort(score[:n],axis=0)[57599]
    gs,truth,disc,cont,score,point,ids=[u[n:] for u in (gs,truth,disc,cont,score,point,ids)]
    healthy=truth<0
    pub=(score>cuts)&(point>0)
    est=np.where(pub,ids[:,:,:,0],-1);a=point*pub
    assert (est[pub]>=0).all() and (a[pub]>.099999).all() and (a[pub]<.250001).all()
    d=np.stack([cont,cont,disc,disc,cont,cont],axis=1)
    mat=(2*n,2,6);out={k:np.full(mat,np.nan)for k in ['ref','err','n0','n1','ed']}
    role=np.full(len(gs),'healthy','U16')
    wanted=[25] if pilot else list(range(25,55))
    meta=[]
    for g in wanted:
        sel=np.flatnonzero(gs==g)
        reg=root/f'stage_1/T03-A/registry/{g}.npz'
        op=root/'stage_2/S2-03/work/artifacts'/('pilot' if g in (35,44,53) else 'design')/f'g{g}/operator.npz'
        with np.load(read(reg,sim['inputs'][str(reg.relative_to(root))]))as data:x={k:data[k]for k in data.files}
        with np.load(read(op,sim['inputs'][str(op.relative_to(root))]))as data:v=data['G']*.001
        z=x['free']%3==2
        h=h4(g,x,z);hs=hashlib.sha256(h.astype('<f8').tobytes()).hexdigest()
        assert hs==trial.loc[g,'H4_free_f8le_sha256'],(g,hs)
        k=x['E_Pa']*x['area_m2']/x['length_m'];rho=x['rho']
        assert len(v)==len(k) and v.shape[1]==len(z)
        p=v@h
        h4z=v[:,z]*p[:,None]*1.e6
        s=np.einsum('ij,ij->i',v,v)
        assert np.max(np.abs(k*(v@x['force'].reshape(2,-1).T[x['free']])[:,0]-x['N'][:,0]))<1.e-5
        dmg=sel[~healthy[sel]];role[dmg]=x['member_role'][truth[dmg]]
        for off in range(0,len(sel),320):
            m=sel[off:off+320];ii=np.maximum(truth[m],0)
            u=v[ii];un=h4z[ii]
            for ic in range(2):
                for ia in range(6):
                    ij=m,ic,ia
                    jj=np.maximum(est[ij],0)
                    dd=d[m,ia];ee=a[ij]
                    b=k[ii]*dd/(1.-rho[ii]*dd)
                    c=k[jj]*ee/(1.-rho[jj]*ee)
                    dp=b[:,None]*un
                    dif=c[:,None]*h4z[jj]-dp
                    out['err'][ij]=norm(dif,axis=1)/np.sqrt(z.sum())
                    out['ref'][ij]=norm(dp,axis=1)/np.sqrt(z.sum())
                    t0=b*s[ii];t1=c*s[jj]
                    cross=np.einsum('ij,ij->i',u,v[jj])
                    et=(t0**2+t1**2-2*b*c*cross**2)
                    eq=ii==jj
                    et[eq]=(t0[eq]-t1[eq])**2
                    assert min(et)>=-1.e-25
                    out['n0'][ij]=t0**2;out['n1'][ij]=np.maximum(0.,et)
                    out['ed'][ij]=np.where(eq,abs(dd-ee),dd+ee)
        meta.append(dict(g=g,H4sha=hs,nmembers=len(s),nfree=len(z),nZ=z.sum(),test=len(sel),elapsed=time.perf_counter()-tic))
        assert peak()<3*2**30
        if g%5==4 or g==25:print(g,round(time.perf_counter()-tic,3),'seconds',round(peak()/2**20),'MiB',flush=True)
    sub=np.isin(gs,wanted)
    for key in out:assert np.isfinite(out[key][sub]).all()
    if pilot:
        print('G25 H4 verification passed; resource test only')
    else:
        assert (out['n0'][healthy]==0.).all()
    groups=[];overall=[];bins=[];examples=[]
    for j,vv in enumerate(configs):
        for i,mode in enumerate(names):
            ij=slice(None),j,i
            ok=pub[ij]&(est[ij]==truth)
            wrong=pub[ij]&~ok
            t=out['ref'][ij];r=out['err'][ij];n0=out['n0'][ij];n1=out['n1'][ij];ed=out['ed'][ij]
            delta=r-t;tol=1.e-5
            err=r>t+tol;gain=t>r+tol
            assert not np.any(err&gain)
            if not pilot:
                x=scores.loc[vv,mode]
                assert abs(float(x.cut)-cuts[j,i])<1.e-10
                assert int(x["unique"])==int(ok.sum()) and int(x.pub)==int(pub[ij][n:].sum()) and int(x.fp)==int(pub[ij][:n].sum())
                assert abs(x.l1-ed[n:].mean())<1.e-11
            def stats(mask):
                h=healthy&mask;dmg=mask&~healthy
                rr=np.sqrt(n1[dmg].sum()/n0[dmg].sum())
                return dict(design=vv,mode=mode,n=dmg.sum(),nH=h.sum(),pub=pub[ij][dmg].sum(),right=ok[dmg].sum(),
                     wrong=wrong[dmg].sum(),absent=(~pub[ij][dmg]).sum(),gain=gain[dmg].sum(),tie=(~(gain|err))[dmg].sum(),
                     worse=err[dmg].sum(),ref=t[dmg].mean(),H4=r[dmg].mean(),H4_95=np.quantile(r[dmg],.95),
                     H4_delta=delta[dmg].mean(),Ed=ed[dmg].mean(),flex_sum=n0[dmg].sum(),flex_error=n1[dmg].sum(),r=rr,
                     health_fp=pub[ij][h].sum(),health_Ed=ed[h].mean(),health_H4=r[h].mean(),health_flex=np.sqrt(n1[h].mean()))
            for g in wanted:
                groups.append(dict(g=g,family=split.loc[g,'family'],scale=split.loc[g,'scale'],**stats(gs==g)))
            overall.append(stats(sub))
            for tag,flag in [('healthy_err',healthy&pub[ij]),('ok',ok),('wrong',wrong&~healthy),('miss',~pub[ij]&~healthy)]:
                sl=sub&flag
                if not sl.any():continue
                bins.append(dict(design=vv,mode=mode,group=tag,n=sl.sum(),ref=t[sl].mean(),H4=r[sl].mean(),Ed=ed[sl].mean(),
                         gain=gain[sl].sum(),tie=(~(gain|err))[sl].sum(),worse=err[sl].sum(),sum_error=r[sl].sum(),flex_error=n1[sl].sum()))
            if i==1 and j==1:
                cand=np.where(sub&ok&gain)[0];neg=np.where(sub&wrong&~healthy&err)[0]
                for cat,arr in [('central',cand),('largest_wrong',neg)]:
                    if not len(arr):continue
                    q=arr[np.argmin(abs(t[arr]-np.median(t[arr])))] if cat=='central' else arr[np.argmax(delta[arr])]
                    examples.append(dict(label=cat,file_row0=q+n,g=gs[q],true0=truth[q],out0=est[q,j,i],d=d[q,i],est=a[q,j,i],ref=t[q],err=r[q],ed=ed[q],r=np.sqrt(n1[q]/n0[q]),role=role[q],top3=' '.join(str(e)for e in ids[q,j,i])))
    df=pd.DataFrame(groups)
    summaries=[];paired=[]
    cols=['r','ref','H4','Ed','health_H4','health_flex','health_Ed']
    for (design,mode),u in df.groupby(['design','mode']):
        for key,uu in [('all',u),('except_design',u[~u.g.isin([35,45])])]+list(u.groupby('family')):
            if len(uu):
                summaries.append(dict(design=design,mode=mode,bucket=key,count=len(uu),
                   graphs_r_lt1=(uu.r<1).sum(),graphs_H4_down=(uu.H4<uu.ref).sum(),
                   r_min=uu.r.min(),r_max=uu.r.max(),**{k:uu[k].mean()for k in cols}))
    if not pilot:
        rng=np.random.default_rng(2026122551); ix=rng.integers(0,30,(10000,30))
        for v in configs:
            for ca,cb in [('A_cont','B_cont'),('A_disc','B_disc')]:
                def part(l):
                    return df[(df.design==v)&(df['mode']==l)].set_index('g').loc[wanted]
                A,B=part(ca),part(cb)
                for k in cols:
                    x=(B[k]-A[k]).values;lo,hi=np.quantile(x[ix].mean(axis=1),[.025,.975])
                    paired.append(dict(design=v,base=ca,test=cb,metric=k,a=A[k].mean(),b=B[k].mean(),b_minus_a=x.mean(),lo=lo,hi=hi,n_lower=int((x<0).sum())))
    write={}
    if not pilot:
        for name,vals in [('by_graph',groups),('overall',overall),('diagnostic',bins),('paired',paired),('structure_avg',summaries),('examples',examples),('operators',meta)]:
            f=R/(name+'.csv');pd.DataFrame(vals).to_csv(f,index=False,float_format='%.15g',encoding='utf-8-sig');write[f.name]=digest(f)
        f=R/'errors.npz';np.savez_compressed(f,**out);write[f.name]=digest(f)
    for name,sha in src.items():assert digest(root/name)==sha
    out=dict(inputs=src,outputs=write,python=sys.version,numpy=np.__version__,pandas=pd.__version__,graphs=wanted,before=before,
       after=pools(),wall=time.perf_counter()-tic,peak=peak(),pilot=pilot,results='inclusive',failures=0)
    (R/('pilot.json' if pilot else 'meta.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print('finished',round(out['wall'],3),'s, peak',round(peak()/2**20),'MiB')
if __name__=='__main__':main()
