"""Independent 60-digit reassembly of every trigger in the G108 support channel."""
from bridge import *
from refine import IterativeAccuracy
import mpmath as mp
def run(out):
    assert_fresh(out)
    mp.mp.dps=60
    x=bridge('G108');idx=np.array([28,29,30]);F=x['F']
    ic=Influence(x,F,idx);corr=IterativeAccuracy(ic)
    # Treat the stored double direction cosines and member stiffnesses as the input numbers.
    cv=lambda a:mp.mpf(float(a))
    b=mp.matrix([[cv(q) for q in row] for row in ic.B.toarray()])
    c=mp.matrix([[cv(q) for q in row] for row in ic.Bc.toarray()])
    K=b.T*mp.diag(list(map(cv,ic.k)))*b
    y=[mp.cholesky_solve(K,mp.matrix(list(map(cv,r[ic.f])))) for r in F]
    rows=[]
    for i in idx:
        bi=b[int(i),:].T
        for d0 in ([.10,.25] if i==30 else [.25]):
            lever=cv(d0)*cv(ic.k[i])
            kd=K-lever*bi*bi.T
            before=ic.delta([i],[d0])
            after=corr.delta([i],[d0])[0]
            for j,r in enumerate(y):
                t=lever*mp.fdot(r,bi)
                du=mp.cholesky_solve(kd,t*bi)
                dn=mp.diag(list(map(cv,ic.k)))*b*du
                dn[int(i)]-=t+lever*mp.fdot(bi,du)
                r0=c.T*dn
                q=dict(g='G108',member=i+1,key=x['keys'][j],level=d0)
                for l,(name,V) in enumerate(zip('uNR',(du,dn,r0))):
                    for mark,val in zip(['original','iterative'],[before,after]):
                        M=mp.matrix(list(map(cv,val[l][j])));err=mp.norm(V-M)
                        q[name+'_'+mark+'_rel']=float(err/mp.norm(V))
                        q[name+'_'+mark+'_abs']=float(err)
                    q[name+'_ref']=float(mp.norm(V))
                assert max(q[k+'_iterative_rel'] for k in 'uNR')<1.e-12
                rows.append(q)
            print(i+1,d0,rows[-1]['R_iterative_rel'],flush=True)
    table(out/'high_precision.csv',rows)
    provenance(out/'environment.json',[__file__,ENGINE/'refine.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)

