"""Prespecified two-state surrogate differences and additional equivalent-load diagnostics."""
from known import compare,unbatch
from bridge import *
from graph_filter import GraphFilter,cycles,load_bank
def predict(x,F,nets,coef):
    op=GraphFilter(x)
    for s,model in nets.items():yield 'GNN',s,solve(dict(x,F=F),'gnn',model)
    yield 'Aug',0,op.predict(F)
    for i,y in cycles(op,F,coef,(1,4)):yield 'F24' if i==1 else 'F24x4',0,y
    for i,y in op.pcg(F,[96]):yield 'CG96',0,y
def by_force(b,bc,k,f,c,member,d,N,v,h,df):
    i=member;bi=b[i].toarray().ravel()
    rho=k[i]*(bi@v)
    den=1.-d*rho
    if den<=1.e-8 or not np.isfinite(den):return None,rho
    a=d*(N+k[i]*(h@bi))/den
    u=h+a[:,None]*v
    n=(b@u.T).T*k;n[:,i]-=a
    r=(bc.T@n.T).T-df[:,c]
    return [u,n,r],rho
def run(out,fit,smoke):
    assert_fresh(out);start=clock()
    nets={s:weights('gnn',s) for s in SEEDS}
    coeff=load_bank(fit)[24]
    checkrows=[];fail=[];rows=[];equiv=[]
    for g in (['G25','G53'] if smoke else list(BR)[:30]):
        x=bridge(g,True);S=stations(x,g);f=x['free'];c=x['fixed']
        F,keys,gamma=loading(x,g)
        y,sy=exact(x,F,True);b,bc,k,K,lu=sy
        mu=float(next(r['mu'] for r in read(RES/'known/eigen.csv') if r['g']==g))
        Ux=[r for r in patterns(x,g) if r[1] in [1,5,9]]
        ix=np.array([v[2][0] for v in Ux])
        # basis-force normalization 1 kN per direction, opposite nodal forces.
        B,_=axial(x)
        T=uplift(x,ix,*WEIGHT)
        full=np.vstack([F,B[ix].toarray()*1000.,T.T])
        Yext=exact(x,full)
        p0={(method,s):q for method,s,q in predict(x,full,nets,coeff)}
        pbase={(method,s):q for method,s,q in predict(x,F,nets,coeff)}
        for key in p0:
            if key[0] not in ('GNN',):
                for A0,F0 in [(pbase[key],F),(p0[key],full)]:
                    yy=from_u(x,F0,A0[0],b,bc,k)
                    assert max(relative(p,q) for p,q in zip(yy,A0))<1.e-12
            checkrows.append(dict(**context(g),method=key[0],seed=key[1],max_change=max(relative(u[:len(F)],v) for u,v in zip(p0[key],pbase[key]))))
        for j,(pattern,slot,I,w) in enumerate(Ux):
            i=I[0]
            for d in [.001,.10]:
                info=metadata(x,g,pattern,slot,I,w,d)
                df=np.outer(gamma,source(x,I,np.array([d])))
                a,tot,_=refactor_change(x,F,b,bc,k,y,I,np.array([d]),df)
                A=x['area_m2'].copy();A[i]*=1-d
                xc=dict(x,area_m2=A)
                for method,s,z in predict(xc,F+df,nets,coeff):
                    P=pbase[method,s]
                    pred=minus(z,P)
                    comparison=compare(y,a,pred,S)
                    bound=ErrorBound(x,F,b,bc,k,mu,P)
                    eb=bound.estimate(pred,I,np.array([d]),df)
                    comparison.update(u_bound=eb[0],N_bound=eb[1],R_bound=eb[2],rD=eb[3])
                    score=numeric(tot,z)
                    for v in ['E','u','N','R','joint']:comparison['total_'+v]=score[v]
                    comparison['r0']=bound.r0
                    inf=dict(**info,seed=s)
                    unbatch(rows,comparison,keys,inf,method)
                    cols=p0[method,s]
                    for variant,orig,approx in [('both_pred',P,cols),('FE_force',y,cols),('FE_column',P,Yext)]:
                        v=approx[0][len(F)+j]/1000.
                        h=np.outer(d*gamma,approx[0][len(F)+len(ix)+j])
                        hat,rho=by_force(b,bc,k,f,c,i,d,orig[1][:,i],v,h,df)
                        if hat is None:
                            fail.append(dict(**inf,method=method,variant=variant,rho=rho));continue
                        vals=compare(y,a,hat,S)
                        vals['rho']=np.full(len(F),rho)
                        vals['Nlocal']=y[1][:,i];vals['Nlocal_pred']=orig[1][:,i]
                        unbatch(equiv,vals,keys,dict(**inf,variant=variant),method)
        print(g,'elapsed',round(clock()-start,2),len(rows),len(fail),flush=True)
    for name,z in [('paired',rows),('equiv',equiv),('same_input',checkrows)]:table(out/(name+'.csv'),z)
    dump(out/'failed.json',fail)
    provenance(out/'environment.json',[__file__,fit,ENGINE/'graph_filter.py',ENGINE/'reanalysis.py'])
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--fit',type=Path,default=RES/'fit/filters.json')
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args();run(args.out,args.fit,args.smoke)

