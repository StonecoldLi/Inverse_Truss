"""Matched, randomly interleaved dual versus selected inversion, CPU, M."""
from bridge import *
from timing import bench,info
from repeat import SingleCatalog
from reciprocity import ReciprocalCatalog,JIT
from selinv import SelectedCatalog,coefficients

def units():
    assert JIT
    rows=[]
    for n in (4,11,37,96):
        rng=np.random.default_rng(n+934)
        for sparse0 in ('canceled','band','random'):
            b=np.eye(n)
            if sparse0=='random':
                y=rng.normal(size=(3*n,n));y[rng.random(y.shape)>.092]=0.
                b=np.vstack([b,y])
            if sparse0=='band':
                b=np.vstack([b,np.diff(np.eye(n),axis=0)])
            # Two requests include a nonzero (0,n-1) coupling absent from
            # the assembled matrix for the canceled and band cases.
            extra=np.zeros((2,n))
            extra[0,0]=extra[1,0]=1.;extra[0,-1]=1.;extra[1,-1]=-1.
            B=sp.csr_matrix(np.vstack([b,extra]))
            K=(B.T@B).tocsc();lu=factor(K);L=lu.L.tocsc();L.sort_indices()
            y,cnt=coefficients(B,L,lu.perm_r,lu.U.diagonal())
            truth=np.diag(B@np.linalg.solve(K.toarray(),B.T.toarray()))
            err=abs(y-truth).max()
            assert err<1.e-11
            if sparse0=='canceled':assert cnt==n+1
            rows.append(dict(case=sparse0,n=n,L=L.nnz,selected=cnt,maxerr=err))
    return rows

def run(out,models,reps):
    assert JIT
    assert_fresh(out);start=clock();rows=[];tests=[];warm=[]
    p=out/'per_structure';p.mkdir()
    for g in models:
        x=bridge(g);Y,sy=exact(x,return_lu=True);rs=[]
        rng=np.random.default_rng(857031+int(g[1:]))
        u=np.searchsorted(x['free'],3*x['rank_R'][:8]+2)
        assert len(u)==8 and np.array_equal(x['free'][u],3*x['rank_R'][:8]+2)
        for group,S in [('vertical8',u),('obs',stations(x,g))]:
            builders={'dual':lambda:ReciprocalCatalog(sy,Y,S,dual=True),
                      'selected':lambda:SelectedCatalog(sy,Y,S)}
            if not warm:
                for key in ('dual','selected','selected','dual'):
                    t=clock();a=builders[key]();dt=clock()-t
                    warm.append(dict(g=g,key=key,seq=len(warm)+1,seconds=dt));del a
                table(out/'initialization.csv',warm)
                table(out/'cancellation.csv',units())
            a=SingleCatalog(sy,Y,S)
            d=np.full(a.n,.1);ix=np.arange(a.n)
            for method,fn in builders.items():
                z=fn();r2=err2=relmax=abspeak=0.
                assert a.bytes()==z.bytes()
                for i in range(0,a.n,32):
                    q=ix[i:i+32];ref=a.query(q,d[q]);got=z.query(q,d[q])
                    dv=norm(ref-got,axis=2);refnorm=norm(ref,axis=2)
                    ratios=np.divide(dv,refnorm,out=np.zeros_like(dv),where=refnorm>1.e-12)
                    relmax=max(relmax,ratios.max());abspeak=max(abspeak,np.max(abs(ref-got)))
                    r2+=norm(ref)**2;err2+=norm(got-ref)**2
                rec=dict(**context(g),output=group,channels=len(S),method=method,
                         members=a.n,cases=len(x['F'])*a.n,factor_error=z.factor_error,bytes=z.bytes(),
                         rho_maxdiff=abs(a.rho-z.rho).max(),V_maxdiff=abs(a.V-z.V).max(),
                         global_rel=np.sqrt(err2/r2),max_active_rel=relmax,abspeak=abspeak,
                         ok=int(np.sqrt(err2/r2)<1.e-8 and abspeak<1.e-12))
                if method=='selected':
                    rec.update(L=z.nnz_L,selected=z.nnz_selected,full=z.triangle,fraction=z.nnz_selected/z.triangle)
                tests.append(rec);del z
            del a
            bench(builders,info(g,'all_members','setup',1,1,group),rng,rs,reps)
        rows.extend(rs);table(p/(g+'.csv'),rs)
        print(g,len(tests),round(clock()-start,2),flush=True)
    table(out/'raw.csv',rows);table(out/'checks.csv',tests)
    provenance(out/'environment.json',[__file__,ROOT/'experiments/timing.py',ENGINE/'repeat.py',ENGINE/'reciprocity.py',ENGINE/'selinv.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--models',nargs='+')
    cli.add_argument('--reps',type=int,default=7);a=cli.parse_args()
    run(a.out,a.models or BR,a.reps)

