"""Supplemental exact all-member, fixed-load forward benchmark, one specified member per state."""
from bridge import *
from timing import bench,info
from repeat import SingleCatalog
def stream(catalog,S,drop,width):
    # Read all RHS output entries in every iteration. No output is omitted.
    total=0.
    for i in range(0,catalog.n,width):
        j=slice(i,i+width)
        z=catalog._query(j,drop[j],S)
        total+=np.sum(z*z)
    return total
def run(out,gs,reps=7):
    assert_fresh(out);start=clock();rows=[];audit=[]
    p=out/'per_structure';p.mkdir()
    for g in gs:
        x=bridge(g);Y,sy=exact(x,return_lu=True);S=stations(x,g)
        rng=np.random.default_rng(345601+int(g[1:]));times=[]
        builder={'full':lambda:SingleCatalog(sy,Y),'compact':lambda:SingleCatalog(sy,Y,S)}
        bench(builder,info(g,'all_members','setup',1,1,'obs'),rng,times,reps)
        big=builder['full']();sub=builder['compact']()
        assert np.array_equal(big.rho,sub.rho)
        assert np.array_equal(big.V[:,S],sub.V)
        n=len(sub.V);d=np.full(n,.10)
        fn={'full':lambda:stream(big,S,d,32),'compact':lambda:stream(sub,None,d,32)}
        digest=fn['full']();r=fn['compact']()
        assert abs(digest-r)<=max(1.e-26,r*1.e-12)
        row=dict(**context(g),n=n,channels=len(S),bytes_full=big.bytes(),bytes_sub=sub.bytes(),sum_squares_full=digest,
               sum_squares_sub=r,ratio=sub.bytes()/big.bytes())
        err=0.
        for i in members(x,g)[0]:
            pred=sub.query([i],[.10])
            delta=refactor_change(x,x['F'],*sy[:3],Y,[i],np.array([.10]))[0][0]
            err=max(err,abs(delta[:,S]-pred[0]).max())
        row['diff_m']=err
        bench(fn,info(g,'all_members','query',n,1,'obs'),rng,times,reps)
        audit.append(row);rows.extend(times)
        table(p/(g+'.csv'),times)
        del fn,builder,big,sub
        print(g,n,round(clock()-start,2),flush=True)
    table(out/'raw.csv',rows);table(out/'checks.csv',audit)
    provenance(out/'environment.json',[__file__,ROOT/'experiments/timing.py',ENGINE/'repeat.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--models',nargs='+');cli.add_argument('--reps',type=int,default=7)
    a=cli.parse_args();run(a.out,a.models if a.models else BR,a.reps)

