"""Same all-member measurement library, built in three ways on identical input."""
from bridge import *
from timing import bench,info
from repeat import SingleCatalog
from reciprocity import ReciprocalCatalog,JIT
def run(out,models,reps):
    import numba
    assert JIT
    assert_fresh(out);start=clock();rows=[];tests=[];warm=[]
    p=out/'per_structure';p.mkdir()
    for g in models:
        x=bridge(g);Y,sy=exact(x,return_lu=True);rs=[]
        rng=np.random.default_rng(92780+int(g[1:]))
        u=np.searchsorted(x['free'],3*x['rank_R'][:8]+2)
        assert np.array_equal(x['free'][u],3*x['rank_R'][:8]+2)
        for group,S in [('vertical8',u),('obs',stations(x,g))]:
            if group=='vertical8': assert len(S)==8
            builders={'block32':lambda:SingleCatalog(sy,Y,S),
                      'both':lambda:ReciprocalCatalog(sy,Y,S,dual=False),
                      'reciprocal':lambda:ReciprocalCatalog(sy,Y,S,dual=True)}
            if not warm:
                # First construction handles first-use loading/compilation. Python import not timed.
                for key in ('both','reciprocal','both','reciprocal'):
                    t=clock();a=builders[key]();elapsed=clock()-t
                    warm.append(dict(g=g,key=key,step=len(warm)+1,seconds=elapsed))
                    del a
                table(out/'initialization.csv',warm)
            a=builders['block32']()
            d=np.full(a.n,.1);ix=np.arange(a.n)
            for method in ('both','reciprocal'):
                z=builders[method]();v2=r2=err2=relmax=abspeak=0.
                assert a.bytes()==z.bytes()
                for i in range(0,a.n,32):
                    q=ix[i:i+32]
                    ref=a.query(q,d[q]);got=z.query(q,d[q])
                    dv=norm(ref-got,axis=2);refnorm=norm(ref,axis=2)
                    ratios=np.divide(dv,refnorm,out=np.zeros_like(dv),where=refnorm>1.e-12)
                    relmax=max(relmax,ratios.max());abspeak=max(abspeak,np.max(abs(ref-got)))
                    r2+=norm(ref)**2;err2+=norm(got-ref)**2
                rec=dict(**context(g),output=group,channels=len(S),method=method,
                         members=a.n,cases=len(x['F'])*a.n,factor_error=z.factor_error,bytes=z.bytes(),
                         rho_maxdiff=abs(a.rho-z.rho).max(),V_maxdiff=abs(a.V-z.V).max(),
                         global_rel=np.sqrt(err2/r2),max_active_rel=relmax,abspeak=abspeak,
                         ok=int(np.sqrt(err2/r2)<1.e-8 and abspeak<1.e-12))
                tests.append(rec)
                del z
            del a
            bench(builders,info(g,'all_members','setup',1,1,group),rng,rs,reps)
        rows.extend(rs);table(p/(g+'.csv'),rs)
        print(g,len(tests),round(clock()-start,2),flush=True)
    table(out/'raw.csv',rows);table(out/'checks.csv',tests)
    dump(out/'jit.json',dict(numba=numba.__version__,jit=JIT))
    provenance(out/'environment.json',[__file__,ROOT/'experiments/timing.py',ENGINE/'repeat.py',ENGINE/'reciprocity.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--models',nargs='+');cli.add_argument('--reps',type=int,default=7)
    a=cli.parse_args();run(a.out,a.models or BR,a.reps)

