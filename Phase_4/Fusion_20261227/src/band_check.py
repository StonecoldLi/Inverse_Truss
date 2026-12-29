"""Permutation negative control and fixed versus varying test target masks."""
import band
from common import *
from itertools import combinations,permutations
def setup(x,raw,v,h):
    band.V=np.array(v);band.H=np.array(h)
    assert not set(v).intersection(h)
    y={}
    for a,r in zip(x,raw):
        g,j,t=map(int,[r[k]for k in ['group','condition','rep']])
        k,Y=band.view(a)
        z=a.copy();z[band.H]=0.;k2,Z=band.view(z)
        assert k==k2 and np.array_equal(Y[band.V],Z[band.V])
        y[g,j,t]=Y[:,70:97]
    return y
def score(y,ph):
    base={g:[v for (k,j,t),v in y.items()if k==g and j==1]for g in range(1,5)}
    groups={}
    for i in range(1,5):
        stat,_=band.learning(base,i,ph)
        groups[i]=stat
    out=[]
    for g,j in sorted(set((g,j)for g,j,_ in y if j>1)):
        a=[v for (k,l,t),v in y.items() if k==g and l==j]
        out.append(dict(g=g,j=j,**{k:np.median([band.evaluate(groups[g][k],v) for v in a])for k in ['FE1','FE2','data','coupled1','coupled2']}))
    return out
def run():
    x=np.load(W/'raw.npy',mmap_mode='r');raw=read(R/'impact_diagnostics.csv')
    ph=band.template();rows=[]
    enc=lambda t:''.join(str(i+1) for i in t)
    for target in ['fixed','other']:
        ids=[1,2,3]if target=='fixed'else list(range(5))
        for k in range(1,4 if target=='fixed'else 5):
            for v in combinations(ids,k):
                h=[0,4] if target=='fixed'else [m for m in range(5)if m not in v]
                y=setup(x,raw,v,h)
                a=score(y,ph)
                for name in ['FE1','FE2','data','coupled1','coupled2']:
                    t=np.array([p[name]for p in a])
                    rows.append(dict(target=target,visible=enc(v),test=enc(h),n=k,method=name,ncond=len(t),med=np.median(t),mean=t.mean(),p90=np.percentile(t,90),groups='|'.join(str(np.median([d[name]for d in a if d['g']==g]))for g in [1,2,3,4])))
                    if target=='fixed' and name in ('data','coupled2'):print(k,enc(v),name,round(np.median(t),5),round(t.mean(),5))
    save('band_masks.csv',rows)
    y=setup(x,raw,[1,2,3],[0,4]);perms=[]
    for p in permutations(range(5)):
        a=score(y,ph[list(p)])
        t=np.array([r['coupled2']for r in a])
        perms.append(dict(order=enc(p),med=np.median(t),mean=t.mean(),p90=np.percentile(t,90),beats_data=sum(v['coupled2']<v['data']for v in a)))
    save('band_permutation.csv',perms)
    ref=next(r for r in read(R/'band_summary.csv') if r['method']=='coupled2' and r['band']=='35-48')
    assert abs(perms[0]['med']-float(ref['median']))<1e-10
    for p in [perms[0],perms[-1]]:
        print(p,[(k,1+sum(v[k]<p[k]-1.e-10 for v in perms),np.median([v[k]for v in perms]))for k in ('med','mean')])
if __name__=='__main__':run()
