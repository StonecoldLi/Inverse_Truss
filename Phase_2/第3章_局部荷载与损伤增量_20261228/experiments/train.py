"""Fit a single vector of Chebyshev coefficients by normalized least squares.
FE references are computed ONLY from the approved 130 training inputs. Deterministic, no seed selection.
"""
from common import *
from graph_filter import GraphFilter
SIZES=(6,12,24,48,72,96,144)
RIDGE=1.e-12
def features(op,F,n,ref):
    base,h=op.setup(F[:,op.f].T.copy())
    r=minus(ref,op.map(base,F))
    B,C,k,K=op.sy
    v=[1./np.maximum(norm(y,axis=1),eps)[:,None] for y,eps in zip(ref,FLOOR)]
    ncol=sum(q.size for q in ref)
    mat=np.empty((n+1,ncol))
    def put(i,u):
        pos=0
        for a,inv in zip(u,v):
            mat[i,pos:pos+a.size]=(a*inv).ravel();pos+=a.size
        assert pos==ncol
    put(-1,r)
    for j,z in enumerate(op.terms(h,n)):
        u=op.finish(z)
        N=(B@u).T*k
        put(j,[u.T,N,(C.T@N.T).T])
    check=np.array([.9**j for j in range(9)])
    P=op.predict(F,check)
    val=minus(P,ref)
    actual=np.sum([((a*b)**2).sum() for a,b in zip(val,v)])
    check_err=abs(norm(mat[:9].T@check-mat[-1])**2-actual)/max(1.,actual)
    assert check_err<1e-10
    return (mat@mat.T)/(3*len(F)),check_err
def fit(H):
    w={}
    for n in SIZES:
        G=H[:n,:n];y=H[:n,-1]
        ridge=RIDGE*np.trace(G)/n
        a=la.solve(G+ridge*np.eye(n),y,assume_a='pos')
        eig=la.eigvalsh(G)
        obj=H[-1,-1]+a@(G@a-2*y)
        v=np.polynomial.chebyshev.chebval(np.linspace(-1,1,5001),a)
        w[n]=dict(weights=a,n=n,ridge=ridge,relative_ridge=RIDGE,cond=float(eig[-1]/max(eig[0],1.e-20)),
                     min_spectral_value=v.min(),max_spectral_value=v.max(),loss_squared=obj)
    return w
def work(out):
    assert_fresh(out)
    origin=INPUT/'train';book=read(origin/'index.csv')
    assert len(book)==130 and len(set(r['geometry'] for r in book))==130
    D=max(SIZES)
    banks={k:np.zeros((len(book),D+1,D+1)) for k in ['Aug','none']}
    logs=[];start=clock()
    for i,b in enumerate(book):
        t=b['tag'];assert t.startswith('train_')
        x=load(origin/(t+'.npz'),b['input_sha256'])
        assert set(x)==set(GEOM)|{'keys'}
        ref,sy=exact(x,return_lu=True)
        for name in banks:
            st=clock()
            Q=GraphFilter(x,name,sy[:4])
            G,err=features(Q,x['F'],D,ref)
            banks[name][i]=G
            logs.append(dict(tag=t,space=name,seconds=clock()-st,rank=Q.dim,orig_squared_loss=G[-1,-1],check=err))
        if i%10==0 or i==129:print(i+1,t,round(clock()-start,2),'s',flush=True)
    table(out/'train.csv',logs)
    np.savez_compressed(out/'moments.npz',tags=[b['tag'] for b in book],**banks)
    data={k:fit(G.mean(0)) for k,G in banks.items()}
    data.update(training_tags=len(book),keys=x['keys'].tolist(),terms=SIZES,geometry_source=sha(origin/'index.csv'))
    dump(out/'filters.json',data)
    table(out/'fit.csv',[dict(space=k,**{p:z for p,z in v.items() if p!='weights'}) for k in banks for _,v in data[k].items()])
    print('hash',sha(out/'filters.json'),'total',clock()-start)
    provenance(out/'environment.json',[__file__,ENGINE/'graph_filter.py',out/'filters.json',origin/'index.csv'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path)
    work(cli.parse_args().out)
