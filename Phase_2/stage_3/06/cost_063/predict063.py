"""Check the deployed inference against frozen source implementations. No target reads."""
from kernels063 import *
def err(out,ref):
    return float(max(np.max(norm(t-y,axis=1)/np.maximum(norm(y,axis=1),eps))
                     for t,y,eps in zip(out,ref,floors,strict=True)))
def predict_all():
    gate();weights()
    records=[]
    for tag in tags:
        path=P/'inputs'/tag
        x=b.load(path/'geom.npz')
        G=b.graph(x);k=x['E_Pa']*x['area_m2']/x['length_m']
        raw=b.load(path/'all.npz')['F']
        pure=b.load(path/'basis.npz')
        F0=pure['F'];C=pure['C']
        assert np.array_equal(raw[5:6],b.load(path/'c06.npz')['F'])
        old={}
        for r,F in [('full',raw),('basis',F0)]:
            L=b.features(x,F)
            for m,s in product(methods[1:],seeds):
                w=b.load(deploy(m,s))
                W=[w[f'w{i}'] for i in (range(9) if m=='direct' else h.WIDS)]
                old[m,s,r]=b.prediction(x,G,F,W,features0=L) if m=='direct' else h.predict(x,G,F,W,L[0])[0]
        for m in methods:
            for s in ((0,) if m=='lu' else seeds):
                for work,route in product(('all','c06'),routes):
                    Y,d=request(tag,m,s,work,route)
                    assert all(z.dtype==np.float64 and np.isfinite(z).all() for z in Y)
                    F=raw if work=='all' else raw[5:6]
                    assert [a.shape for a in Y]==[(len(F),len(x[key])) for key in ('free','length_m','fixed')]
                    def cut(A):return A if work=='all' else [a[5:6] for a in A]
                    if (work,route)==('all','full'):base=Y
                    equal=err(Y,cut(base))
                    if m=='lu':
                        srcerr=0.
                    else:
                        ref=old[m,s,route]
                        if route=='basis':ref=[C@a for a in ref]
                        srcerr=err(Y,cut(ref))
                    if m!='direct':
                        end,res=b.o.recover(x,k,F,Y[0])
                        rec=err(Y,end)
                        eq=float(np.max(norm(res,axis=1)/norm(F[:,x['free']],axis=1)))
                    else:rec=eq=0.
                    assert max(srcerr,equal,rec,eq if m=='lu' else 0.)<=1e-10,(tag,m,s,work,route,srcerr,equal,rec,eq)
                    file=P/f'pred/{tag}/{m}_{s}_{work}_{route}.npz'
                    b.pack(file,**dict(zip(Q,Y)))
                    records.append(dict(tag=tag,method=m,seed=s,work=work,route=route,rhs=d['rhs'],responses=len(F),
                        route_rel=equal,old_code_rel=srcerr if m!='lu' else '',
                        endpoint_rel=rec if m!='direct' else '',lu_residual=eq if m=='lu' else '',
                        sha256=sha(file),**{q+'_digest':b.digest(a) for q,a in zip(Q,Y)}))
        print(tag,len(records),flush=True)
    assert len(records)==280
    table(P/'prediction_checks.csv',records)
    print({k:max(r[k] for r in records if r[k]!='') for k in ('route_rel','old_code_rel','endpoint_rel','lu_residual')})
if __name__=='__main__':predict_all()

