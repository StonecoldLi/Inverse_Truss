"""Exploratory load-independent probe enrichment on existing development grids."""
from common import *
from main_load import inputs,error_fields
from graph_filter import cycles,load_bank,GraphFilter
from enrich import low,probes,initial,smooth,enrich,project_null,joint_check,total_bounds
def run(out,fit,smoke):
    assert_fresh(out)
    co=load_bank(fit)[24]
    nets={s:weights('gnn',s) for s in SEEDS}
    start=clock();scores=[];base=[];spectrum=[];errors=[]
    for t in (['dev_C1_S1_01','dev_F1_S5_01'] if smoke else TAGS):
        x,F,keys=inputs(t,INPUT/'complex')
        slots=np.r_[0:30,42:46,54:66];F=F[slots];keys=np.array(keys)[slots]
        y,sy=exact(x,F,True)
        mu=float(next(r['mu'] for r in read(RES/'known/eigen.csv') if r['tag']==t))
        op=GraphFilter(x,sy=sy[:4])
        r=int(np.ceil(op.n/64))
        p=probes(op,r)
        project_null(op)
        t0=clock();a,Q,eigerr=low(op,r+1);T=clock()-t0
        spectrum.extend(dict(tag=t,number=j+1,lam=v,max_res=eigerr,rank=r,
                       q24=1.-v*np.polynomial.chebyshev.chebval(1.-v,co)) for j,v in enumerate(a))
        def all_arms():
            yield 'original',0,op,0.,0.
            t1=clock();aux=enrich(op,Q[:,:r])
            yield 'eig',0,aux,T+clock()-t1,1.
            for s,net in [(0,None)]+list(nets.items()):
                t1=clock();u=initial(op,p,net);elapsed=clock()-t1
                for n in [0,32]:
                    label=('block' if s==0 else 'GNN')+str(n)
                    t1=clock()
                    try:
                        q=smooth(op,u,n)
                        aux=enrich(op,q)
                        elapsed2=elapsed+clock()-t1
                    except (ValueError,RuntimeError,la.LinAlgError) as exc:
                        errors.append(dict(tag=t,arm=label,seed=s,message=str(exc)));continue
                    Q1=np.linalg.qr(q,mode='reduced')[0]
                    yield label,s,aux,elapsed2,norm(Q1.T@Q[:,:r])**2/r
        for name,s,op2,elapsed,angle in all_arms():
            info=dict(**meta(t),arm=name,seed=s)
            base.append(dict(**info,n=op.n,orig=op.dim,asked=r,extra=op2.dim-op.dim,rank=op2.dim,
                              coverage=angle,seconds=elapsed,minlam=a[0],nextlam=a[-1]))
            for step,z in cycles(op2,F,co,[1,2]):
                ab=total_bounds(x,op.sy,F,z,mu)
                passed=joint_check(z,ab).all(axis=1)
                score=error_fields(op,y,z,F)
                for i,j in enumerate(slots):
                    scores.append(dict(**info,slot=j,key=keys[i],step=step,cert=int(passed[i]),**{k:v[i] for k,v in score.items()}))
                # Check the conditional test against the explicitly solved fields.
                assert not np.any(passed & ~np.array(score['joint'],bool))
        print(t,round(clock()-start,2),flush=True)
    for name,z in [('scores',scores),('ranks',base),('spectrum',spectrum)]:table(out/(name+'.csv'),z)
    dump(out/'failures.json',errors)
    provenance(out/'environment.json',[__file__,ENGINE/'enrich.py',fit,ENGINE/'graph_filter.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--fit',type=Path,default=RES/'fit/filters.json')
    cli.add_argument('--smoke',action='store_true')
    a=cli.parse_args();run(a.out,a.fit,a.smoke)

