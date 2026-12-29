"""Analytic derivatives for four simultaneous changes. Compare the methods, condition and step size."""
from bridge import *
from refine import IterativeAccuracy
from sensitivity import refined_gradient
from known import analytic
def run(out,models):
    assert_fresh(out);start=clock();res=[]
    for g in models:
        x=bridge(g,True);F,keys,gamma=loading(x,g)
        pat,slot,I,w=list(patterns(x,g))[-1];d=.10*w
        ic=Influence(x,F,I,weight=WEIGHT if gamma.any() else None)
        check=IterativeAccuracy(ic)
        df=np.outer(gamma,source(x,I,d))
        a,total,sy=refactor_change(x,F,ic.B,ic.Bc,ic.k,ic.Y,I,d,df)
        T=np.stack([np.outer(gamma,source(x,[i],np.ones(1))) for i in I])
        orig=ic.jacobian(I,d,gamma);direct=analytic(x,ic,total,sy,I,T)
        inc=check.delta(I,d,gamma,DF=df)[0]
        grad=refined_gradient(check,I,d,gamma,inc)
        # For the most sensitive case compare two *independently refined neighboring states*.
        for j,i in enumerate(I):
            alternatives={'analytic':orig,'reassembly':direct}
            for h in ([1.e-4,1.e-5] if int(g[1:])>=100 else []):
                pair=[]
                for s in [-1.,1.]:
                    dv=d.copy();dv[j]+=s*h
                    pair.append(check.delta(I,dv,gamma,DF=np.outer(gamma,source(x,I,dv)))[0])
                alternatives['central'+str(h)]=[(q-t)/(2*h) for t,q in zip(*pair)]
            for method,guess in alternatives.items():
                for ni,k in enumerate(keys):
                    rec=dict(**context(g),member=i+1,key=k,arm=method)
                    for name,p,z in zip('uNR',guess,grad):
                        val=p[j,ni] if p.ndim==3 else p[ni]
                        u=z[j,ni]
                        er=norm(val-u);mag=norm(u)
                        rec.update({name+'_abs':er,name+'_ref':mag,name+'_rel':er/mag if mag>0 else ''})
                    res.append(rec)
        print(g,round(clock()-start,2),len(res),flush=True)
    table(out/'sensitivity.csv',res)
    provenance(out/'environment.json',[__file__,ENGINE/'refine.py',ENGINE/'sensitivity.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--models',nargs='+');a=cli.parse_args()
    run(a.out,a.models or BR)

