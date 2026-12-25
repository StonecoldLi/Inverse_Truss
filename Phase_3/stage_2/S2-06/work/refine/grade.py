"""One single version of the registered counting rule. No new fit besides 3.85% cutoff."""
import os
for i in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[i]='1'
import numpy as np,pandas as pd
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.stats import beta
from pathlib import Path
import hashlib,psutil,threadpoolctl,json,time
R=Path(__file__).resolve().parent
P=R.parents[3]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check():
    np.eye(3)@np.eye(3)
    t=threadpoolctl.threadpool_info();assert t and all(row['num_threads']==1 for row in t)
    return t
def interval(k,N):
    return (beta.ppf(.05/48,k,N+1-k) if k else 0.,beta.ppf(1-.05/48,k+1,N-k) if k<N else 1.)
def bound(d,w):
    d=np.maximum(d,1.e-9)
    def z(q):return .5*d+(q-np.log(w))/d
    q=brentq(lambda t:ndtr(-z(t)).sum()-9.,-90.,35.)
    s=z(q);u=np.exp(q)
    return min(1.,1.e-8+u*9+np.maximum(0.,w*ndtr(d-s)-u*ndtr(-s)).sum()),u
def main():
    start=time.perf_counter();a=check()
    sim=json.loads((R/'simulation.json').read_text(encoding='utf8'))
    for f,s in sim['outputs'].items():assert s==sha(R/f)
    assert sha(R/'submission.npz')==(R/'submission.sha256').read_text().strip()
    with np.load(R/'submission.npz') as r:
        names=r['configs'];score=r['score'];ids=r['ids'];z=r['point']
    ncal=120000;n=200000
    seuil=np.sort(score[:ncal],axis=0)[114479]
    alarms=score>seuil
    np.savez_compressed(R/'thresholds.npz',thresholds=seuil,alarms=alarms)
    with np.load(R/'design_and_keys.npz') as f:
        g=f['graph'];e=f['member0'];d=f['loss'];cost=f['cost'];st=f['stage']
    assert np.array_equal(st,np.repeat([0,1,2],[ncal,n,n]))
    full=[[] for h in range(8)];weights=[];roles=np.empty(len(g),'U16');roles[:(ncal+n)]='healthy'
    for gi in range(25,55):
        pre=P/'stage_1/T03-A/registry'/('%d.npz'%gi)
        fop=P/'stage_2/S2-03/work/artifacts'/('pilot' if gi in (35,44,53) else 'design')/('g%d'%gi)/'operator.npz'
        for f in (pre,fop):assert sha(f)==sim['inputs'][str(f.relative_to(P))]
        with np.load(pre) as r:
            rr=r['member_role'];u,idx,num=np.unique(rr,return_inverse=True,return_counts=True)
            rho=r['rho'];rfree=r['free'];zmask=rfree%3==2
        where=(g==gi)&(st==2)
        roles[where]=rr[e[where]]
        weights.append(np.repeat(1./(180.*num[idx]),2))
        with np.load(fop) as o:
            G=o['G'];N=o['N'];free=rfree
            zz=o['100_z'];sel=np.searchsorted(free,free[zz,None]//3*3+np.arange(3))
            d0=np.cumsum((G[:,sel[:,2]]**2),axis=1)*(.5*(N**2).sum(1)/.00125**2)[:,None]
            d1=np.cumsum((G[:,sel[:,0]]**2+G[:,sel[:,1]]**2),axis=1)*(.5*(N**2).sum(1)/.00125**2)[:,None]+d0
            lev=np.array([.1,.25])
            for hh,ds in enumerate([d0,d1]):
                for kk,num in enumerate((len(zz)*np.arange(45-hh*20,61-hh*20,5)+99)//100):
                    full[hh*4+kk].append((np.sqrt(ds[:,num-1,None])*lev/(1.-rho[:,None]*lev)).reshape(-1))
            del d0,d1,ds
    w=np.concatenate(weights)
    assert len(w)==106976 and abs(w.sum()-1)<1e-10
    rr=np.random.default_rng(2026122532).integers(30,size=(10000,30));summary=[];graphs=[];groups=[]
    for i,key in enumerate(names):
        conf,level=key.split('_');level=int(level)
        a0=alarms[:,i];pred=ids[:,i];v=z[:,i]
        count=(pred>=0).sum(1)
        pre=(pred==e[:,None]).any(1)&(st==2)
        yes=a0&pre
        pub=a0&(v>0)
        top=pub&(pred[:,0]==e)
        l1=d+np.where(pub,v,0.)-2.*np.minimum(d,v)*top
        wrong=((pred>=0)&(pred!=e[:,None])).sum(1)*a0
        def out(select):
            return dict(n=int(select.sum()),pre=int(pre[select].sum()),alarm=int(a0[select].sum()),
              refused=int((a0&(count==0))[select].sum()),hit=int(yes[select].sum()),pub=int(pub[select].sum()),
              unique=int(top[select].sum()),wrong=int(wrong[select].sum()),l1=l1[select].mean(),loss=d[select].mean(),
              mae=np.mean(abs(v-d)[top&select]) if any(top&select) else None)
        h=st==1;m=st==2
        k=int(yes.sum());fp=int(a0[h].sum())
        hf=interval(fp,n);hh=interval(k,n);bs=[];c=cost[cost[:,1]==i]
        for j in range(25,55):
            hs=h&(g==j);ms=m&(g==j);cnt=c[c[:,0]==j][0]
            graphs.append(dict(cfg=key,g=j,stations=cnt[3],components=cnt[2],scalars=4*cnt[2],h=hs.sum(),fp=a0[hs].sum(),**out(ms)))
            bs.append((a0[hs].mean(),yes[ms].mean()))
        for what in [.1,.25,'upper_chord','lower_chord','web']:
            tr=m&((roles==what) if isinstance(what,str) else (d==what))
            if tr.sum():groups.append(dict(cfg=key,group=what,**out(tr)))
        bk=np.array(bs);bt=np.quantile(bk[rr].mean(1),[.025,.975],axis=0)
        cap,lam=bound(np.concatenate(full[i]),w)
        liberal=int((m&a0&((count<3)|pre)).sum())
        lo1,hi1=interval(liberal,n)
        price=np.exp(seuil[i]);uc=min(1.,hi1+price*(.05-hf[0])+1.e-8)
        stat='interval' if hf[1]<=.05 and hh[0]>=.8 else ('point' if fp<=10000 and k>=160000 else 'below')
        summary.append(dict(cfg=key,design=conf,level=level,cut=seuil[i],fp=fp,fp_rate=fp/n,fp_lo=hf[0],fp_hi=hf[1],hit_rate=k/n,hit_lo=hh[0],hit_hi=hh[1],
        cap=cap,dual=lam,stats=stat,cal_alarm=a0[:ncal].sum(),h_pub=pub[h].sum(),h_l1=l1[h].mean(),n_station=c[:,3].sum(),n_channel=c[:,2].sum(),raw_scalars=4*c[:,2].sum(),repeated=256*c[:,2].sum(),liberal=liberal,liberal_hi=hi1,price=price,mc_cap=uc,g_fp=bk[:,0].mean(),g_hit=bk[:,1].mean(),gb_fp_lo=bt[0,0],gb_fp_hi=bt[1,0],gb_hit_lo=bt[0,1],gb_hit_hi=bt[1,1],**out(m)))
    outputs={}
    for nom,r in [('overall',summary),('by_graph',graphs),('by_group',groups)]:
        f=R/(nom+'.csv')
        pd.DataFrame(r).to_csv(f,index=False,encoding='utf-8-sig',float_format='%.14g')
        outputs[f.name]=sha(f)
    outputs['thresholds.npz']=sha(R/'thresholds.npz')
    (R/'grade.json').write_text(json.dumps(dict(before=a,after=check(),inputs={f:sha(R/f) for f in ['simulation.json','grade.py','submission.sha256','submission.npz','design_and_keys.npz']},outputs=outputs,elapsed=time.perf_counter()-start,peak=psutil.Process().memory_info().peak_wset),indent=2),encoding='utf8')
    print(pd.DataFrame(summary)[['cfg','fp','hit','hit_rate','hit_lo','cap','mc_cap','unique','stats']].round(5).to_string(index=False))
if __name__=='__main__':main()
