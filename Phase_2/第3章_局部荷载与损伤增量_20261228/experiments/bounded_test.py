"""Development comparison of the constrained fit, minimax iteration and controls."""
from transfer import variants
from bridge import *
from graph_filter import cycles
from measures import envelope
from bounded import prepare,graph_states,total_bounds,joint_check,conditional
from known import compare,unbatch
from main_load import inputs
def checks(op,x,F,y,weights,mu,h,rs,en):
    for label,w in weights.items():
        for i,z in cycles(op,F,w,(1,2,4) if label in ('weights','standard') else (1,)):
            b=total_bounds(x,op.sy,F,z,mu)
            certain=joint_check(z,b).all(axis=1)
            a=numeric(y,z)
            assert not np.any(certain & ~a['joint'].astype(bool))
            energy=norm((z[1]-y[1])/np.sqrt(op.k),axis=1)/norm(y[1]/np.sqrt(op.k),axis=1)
            if label=='weights':assert max(energy)<.005**i+1.e-11
            hi=dict(**h,arm=label,step=i)
            for j in range(len(F)):
                r=dict(**hi,slot=j,key=x['keys'][j],E=a['E'][j],u=a['u'][j],N=a['N'][j],R=a['R'][j],joint=a['joint'][j],
                       u_r2=a['u_r2'][j],N_r2=a['N_r2'][j],R_r2=a['R_r2'][j],Eenergy=energy[j],cert=int(certain[j]),
                       u_cap=b[0][j],N_cap=b[1][j],R_cap=b[2][j],B_kN=pressure(y[1][j],z[1][j])[2][0])
                rs.append(r)
            if h['group'].startswith('orig'):
                for row,L in envelope(x,y,z,hi):en.append(row)
def damage(x,g,op,w,mu,delta_rows,condition):
    F,keys,gamma=loading(x,g);S=stations(x,g)
    I=idxset(x,g)
    Y,sy=exact(x,F,True)
    library=dict(graph_states(op,F,I,w,(1,2,4),WEIGHT if gamma.any() else None))
    post={j:ErrorBound(x,F,*sy[:3],mu,ic.Y) for j,ic in library.items()}
    for shp,slot,J,w1 in patterns(x,g):
        for lev in LEVELS:
            info=metadata(x,g,shp,slot,J,w1,lev);d=w1*lev
            df=np.outer(gamma,source(x,J,d))
            truth,tot,_=refactor_change(x,F,*sy[:3],Y,J,d,df)
            eref=norm(np.sqrt(op.k)[:,None]*(op.B@truth[0].T),axis=0)
            for j,ic in library.items():
                D=ic.delta(J,d,gamma)
                en=norm(np.sqrt(op.k)[:,None]*(op.B@(D[0]-truth[0]).T),axis=0)
                cap=ic.increment_energy_cap(D[0],d,.005**j)
                pr=compare(Y,truth,D,S)
                b=post[j].estimate(D,J,d,df)
                zcap=conditional(D,b)
                pr.update(EKerr=en,EKref=eref,EKcap=cap)
                for l,k in enumerate('uNR'):
                    pr[k+'_cap']=b[l];pr[k+'_relcap']=zcap[l]
                # If a bound is breached do not drop the state. Report the counts separately.
                unbatch(delta_rows,pr,keys,dict(**info,step=j),'bounded')
    for j,ic in library.items():
        a=np.linalg.eigvalsh(ic.S)
        condition.append(dict(**context(g),step=j,min_eig=min(a),max_eig=max(a),rho=max(ic.S.diagonal())))
def run(out,fit,part):
    assert_fresh(out)
    co=jread(fit)
    assert co['weights_bern_abs']<.005
    weights={k:co[k] for k in ['weights','standard','unconstrained']}
    weights['original']=jread(RES/'fit/filters.json')['Aug']['24']['weights']
    start=clock();models=[];scores=[];en=[];state=[];condition=[];fail=[]
    for fam,t,x,keys in variants(part):
        F=x['F'];x['keys']=keys
        info=dict(group=fam,model=t)
        y,sy=exact(x,F,True);_,mu,_=lower_bound(sy[3])
        t0=clock()
        try:op,h=prepare(x,.04,True,sy[:4])
        except (ValueError,RuntimeError,sp.linalg.ArpackNoConvergence,la.LinAlgError) as e:
            fail.append(dict(**info,n=len(F),error=str(e)));print('fail',t,str(e),flush=True);continue
        models.append(dict(**info,**h,mu=mu,seconds=clock()-t0))
        checks(op,x,F,y,weights,mu,info,scores,en)
        if fam.startswith('orig') or fam=='triangle':
            g=next(g for g in BR if BR[g]['tag']==t)
            b=bridge(g,True)
            for k in ('free','connectivity','E_Pa','area_m2','xyz_m','length_m'):assert np.array_equal(b[k],x[k])
            damage(b,g,op,weights['weights'],mu,state,condition)
        if len(models)%10==0 or fam.startswith('orig'):print(t,h['included'],round(clock()-start,2),flush=True)
    for name,records in [('models',models),('scores',scores),('envelope',en),('states',state),('condition',condition)]:
        if records:table(out/(name+'.csv'),records)
    dump(out/'failures.json',fail)
    print('success',len(models),'failures',len(fail),'deltas',len(state),'energy violations',sum(col(state,'EKerr')>col(state,'EKcap')))
    provenance(out/'environment.json',[__file__,ENGINE/'bounded.py',ENGINE/'enrich.py',fit])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--part',default='all',choices=['all','transfer','original'])
    cli.add_argument('--fit',type=Path,default=RES/'bounded/bounded.json')
    a=cli.parse_args();run(a.out,a.fit,a.part)

