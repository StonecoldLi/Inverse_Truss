"""Post-hoc coverage curve. E-optimal layouts are selected by basis geometry only.
Outcomes of all fixed layouts are summarized as a sensitivity distribution, never used to select the locations.
"""
from windows import *
def sweep():
    measured=read(R/'window_ordinates.csv');raw=read(R/'window_injected_ordinates.csv')
    cols=lambda x:np.array([float(x[f'z{k+1}'])for k in range(16)])
    O={(r['epoch'],r['edge']):cols(r)for r in measured}
    D0=np.array([v-O['22',j]for(t,j),v in O.items()if t=='23'])
    D1=np.array([v-O['22',j]for(t,j),v in O.items()if t=='24'])
    z=[r for r in raw if r['kind'] in ['B1','B2']]
    D=np.array([cols(t)-O['22',t['edge']]for t in z])
    assert np.isfinite(np.vstack([D0,D1,D])).all()
    ncal=len(D0);nt=len(D1);flag=np.array([r['kind']=='B2'for r in z])
    sign=np.array([float(r['sign'])for r in z])
    full=np.vstack([D0,D1,D])
    out=[]
    for size in range(4,17):
        p=np.array(list(combinations(range(16),size)))
        b=X[p];Y=S[p]
        clean=Y-b@(np.linalg.pinv(b)@Y)
        val=np.linalg.svd(clean,compute_uv=False)[:,-1]
        best=val.argmax()
        coef=np.linalg.pinv(np.c_[X,S][p])[:,2:,:]@full.T[p]
        mag=np.sqrt((coef**2).sum(axis=1))
        sorted_cal=np.sort(mag[:,:ncal])
        thr=sorted_cal[:,-1]
        drift=mag[:,ncal:ncal+nt]
        pred=coef[:,:,ncal+nt:]
        c1=np.abs(pred[:,1])>np.abs(pred[:,0])
        ok=(c1==flag[None,:])&(np.where(c1,pred[:,1],pred[:,0])*sign[None,:]>0)
        for den in [1000,3000]:
            mask=np.array([int(v['den'])==den for v in z])
            true=mag[:,ncal+nt:][:,mask]
            counts=np.sum(ok[:,mask]&(true>thr[:,None]),axis=1)
            relaxed=np.sum(ok[:,mask]&(true>sorted_cal[:,[-2]]),axis=1)
            vals=dict(n=size,den=den,possible=len(p),layout='|'.join(str(i+1) for i in p[best]),minimum=val[best],cutoff=thr[best],exceeds=np.sum(drift[best]>thr[best]),N=mask.sum(),correct=counts[best],P10=np.quantile(counts,.1),P50=np.quantile(counts,.5),P90=np.quantile(counts,.9),mean=counts.mean(),next_cutoff=sorted_cal[best,-2],next_correct=relaxed[best],next_exceeds=np.sum(drift[best]>sorted_cal[best,-2]))
            if size in (4,16):
                back=read(R/'window_summary.csv')
                assert counts[best]==sum(int(r['correct'])for r in back if r['rule']==('optimum'if size==4 else 'all')and int(r['den'])==den and r['kind']in ['B1','B2'])
            out.append(vals)
        print(size,len(p),out[-2]['correct'],out[-1]['correct'],out[-2]['P50'],out[-1]['P50'],flush=True)
    save('window_curve.csv',out)
if __name__=='__main__':sweep()

