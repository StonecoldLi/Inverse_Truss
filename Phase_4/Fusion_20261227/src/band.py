"""Nested group-held-out multi-bin spatial prediction on the observed truss.
No test data in ridge tuning. All targets are complex spectra of channels 1,5.
"""
from common import *
from collections import defaultdict
V=np.array([1,2,3]);H=np.array([0,4])
BANDS=[(35,48),(10,110),(70,99)]
GRIDS=10.**np.arange(-6,2)
def view(x):
    at=int(np.argmax((x[V].reshape(len(V),-1,32)**2).mean((0,2))))
    j=round((at/16+.08)*512);u=x[:5,j:j+1024];assert u.shape==(5,1024)
    y=np.fft.rfft((u-u.mean(1,keepdims=True))*np.hanning(1024))
    return j,y
def template():
    z=read(DS/'data/damage_modal_results_remapped/case_1_remapped.csv')
    assert [int(t['exp_node'])for t in z]==[18,14,10,6,2]*2
    return np.array([float(t['UZ_norm'])for t in z]).reshape(2,5).T
def evaluate(W,y):
    return np.linalg.norm(W@y[V]-y[H])/np.linalg.norm(y[H])
def train(base,groups):
    arr=[]
    for g in groups:
        for v in base[g]:
            arr.append(v/np.linalg.norm(v[V])/np.sqrt(len(base[g])*len(groups)))
    z=np.concatenate(arr,axis=1)
    xx=z@z.T.conj()
    assert abs(np.trace(xx[np.ix_(V,V)])-1)<1e-9
    return xx
def ridge(C,W,l):
    return (C[np.ix_(H,V)]+l*W)@np.linalg.inv(C[np.ix_(V,V)]+np.eye(len(V))*l)
def weights(phi):return phi[H]@np.linalg.pinv(phi[V])
def learning(base,omit,ph):
    groups=[g for g in range(1,5) if g!=omit]
    C=train(base,groups);a=np.linalg.eigh(C)[1][:,::-1]
    stat={'FE1':weights(ph[:,:1]),'FE2':weights(ph),
          'H1':weights(a[:,:1]),'H2':weights(a[:,:2])}
    if list(V)==[1,2,3] and list(H)==[0,4]:stat={'linear':np.array([[1.,0,0],[0,0,1]])/3.,**stat}
    meta=[]
    for label,prior in [('data',np.zeros((len(H),len(V)))),('coupled1',stat['FE1']),('coupled2',stat['FE2'])]:
        vals=[]
        for test in groups:
            c=train(base,[g for g in groups if g!=test])
            vals.append([np.mean([evaluate(ridge(c,prior,l),v) for v in base[test]]) for l in GRIDS])
        cv=np.mean(vals,axis=0);j=int(np.argmin(cv))
        stat[label]=ridge(C,prior,GRIDS[j])
        meta.append(dict(train_groups='|'.join(map(str,groups)),excluded=omit,method=label,lam=GRIDS[j],cv=cv[j],grid='|'.join(map(str,GRIDS)),cv_all='|'.join(map(str,cv))))
    return stat,meta
def run():
    x=np.load(W/'raw.npy',mmap_mode='r');raw=read(R/'impact_diagnostics.csv')
    ph=template();data={};timecheck=[]
    for a,desc in zip(x,raw):
        g,j,t=map(int,[desc[k] for k in ['group','condition','rep']])
        k,Y=view(a);v=a.copy();v[H]=0.;k2,Z=view(v)
        assert k==k2 and np.array_equal(Y[V],Z[V])
        data[g,j,t]=Y
        # Check local force extremes only, no force is used for model calibration.
        near=int(round(float(desc['At'])*512))
        f=a[5];q0=abs(f).argmax();n=128;lo=max(0,near-n)
        q=lo+abs(f[lo:near+n+1]).argmax()
        flocal=np.median(abs(f[max(0,near-512):max(0,near-50)]))
        timecheck.append(dict(group=g,test=int(desc['test']),cond=j,rep=t,start=k,resp_s=near/512,global_force_s=q0/512,local_force_s=q/512,
            force_global=f[q0],force_near=f[q],local_mad=flocal,delay=(q-near)/512,
            rel=abs(f[q]/f[q0]),rank=(abs(f)>abs(f[q])).mean(),flag=int(abs(q0-near)>128)))
    save('local_force.csv',timecheck)
    scores=[];per=[];tot=[];tune=[];groups=[];coefs=[]
    for f0,f1 in BANDS:
        band=f'{f0}-{f1}'
        values={k:y[:,2*f0:2*f1+1]for k,y in data.items()}
        base={g:[v for (k,j,t),v in values.items()if k==g and j==1]for g in range(1,5)}
        for test in range(1,5):
            S,cv=learning(base,test,ph)
            assert all(str(test) not in q['train_groups'] for q in cv)
            tune+=[dict(band=band,**r)for r in cv]
            for name,m in S.items():
                coefs.append(dict(band=band,excluded=test,method=name,real='|'.join(map(str,m.real.ravel())),imag='|'.join(map(str,m.imag.ravel()))))
            for (g,j,t),y in values.items():
                if g==test:
                    scores.append(dict(band=band,group=g,condition=j,rep=t,nbins=y.shape[-1],test_energy=np.linalg.norm(y[H]),**{k:evaluate(m,y)for k,m in S.items()}))
        for g,j in sorted(set((g,j)for g,j,_ in values)):
            v=[s for s in scores if s['band']==band and s['group']==g and s['condition']==j]
            per.append(dict(band=band,group=g,condition=j,n=len(v),**{k:np.median([q[k]for q in v]) for k in S}))
        for g in [0,1,2,3,4]:
            a=[r for r in per if r['band']==band and r['condition']>1 and (not g or r['group']==g)]
            for name in S:
                v=np.array([r[name] for r in a]);ix=int(v.argmax())
                diag=dict(band=band,group='all'if not g else str(g),method=name,n=len(a),median=np.median(v),mean=v.mean(),p90=np.percentile(v,90),worst=max(v),worst_g=a[ix]['group'],worst_c=a[ix]['condition'],
                    beats_FE=sum(r[name]<r['FE1'] for r in a),beats_H1=sum(r[name]<r['H1'] for r in a),beats_data=sum(r[name]<r['data'] for r in a))
                groups.append(diag)
                if not g:
                    tot.append(diag)
                    print(band,name,*[round(diag[t],4) for t in ['median','mean','p90','worst','beats_FE','beats_H1','beats_data']])
    save('band_fits.csv',coefs);save('band_cv.csv',tune);save('band_hits.csv',scores);save('band_conditions.csv',per);save('band_summary.csv',tot);save('band_groups.csv',groups)
    flagged=[x for x in timecheck if x['flag']]
    print('flagged',len(flagged),'near 0.0625s',sum(abs(x['delay'])<=.0625 for x in flagged))
if __name__=='__main__':run()
