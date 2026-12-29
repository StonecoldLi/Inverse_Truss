"""Development diagnostic on the same inputs as C. Standalone from training."""
from common import *
from transfer import variants
from bounded import prepare
from graph_filter import cycles
from measures import envelope
arms=['standard']+[a+'_'+b+'_'+c for a in ('old','mix') for b in ('avg','bar') for c in ('convex','direct')]
original=arms[1]
target=arms[-1]
sets={'local':list(range(42,46))+list(range(54,66)),'regular':list(range(30)),
      'prior4':list(range(42,46)),'extra12':list(range(54,66))}
def enclose(x,meta0,N,P,keys,env):
    for label in ['local','regular']:
        q=sets[label];a=N[q];b=P[q];n=np.arange(a.shape[1])
        audit=list(envelope(x,[None,a],[None,b],meta0))
        for i,(sign,direction) in enumerate(((1,'T'),(-1,'C'))):
            r=sign*a;p=sign*b
            best=r.max(0);valid=(best>0)
            v=p.max(0);selected=p.argmax(0)
            gap=best-r[selected,n];mx=np.maximum(1.e-6,1.e-8*best)
            miss=valid&((v<=0)|(gap>mx))
            worst=int(n[valid][np.argmax(gap[valid])])
            record=audit[i][0]
            assert int(miss.sum())==record['count']-record['hits']
            assert abs(gap[worst]-1000.*record['max_L'])<1e-10
            env.append(dict(**meta0,dataset=label,direction=direction,n=int(valid.sum()),wrong=int(miss.sum()),
                mean_regret_N=gap[valid].mean(),sum_regret_N=gap[valid].sum(),max_regret_N=gap[worst],wrong_sign=int(((v<=0)&valid).sum()),
                worst_bar=int(x['member_ids'][worst]),fe_key=keys[q[r[:,worst].argmax()]],chosen_key=keys[q[selected[worst]]],
                fe_best_N=best[worst],selected_true_N=r[selected[worst],worst],selected_hat_N=v[worst],
                selected_bias_N=v[worst]-r[selected[worst],worst],envelope_diff_N=v[worst]-best[worst]))
def evaluate(out,fit):
    assert_fresh(out)
    w=jread(fit/'coefficients.json');assert list(w)==arms
    assert all(v['bern_peak']<=.005 and len(v['weights'])==24 for v in w.values())
    start=clock();scores=[];env=[];models=[];fail=[]
    for fam,t,x,keys in variants('all'):
        F=x['F'];meta0=dict(group=fam,model=t)
        Y,sy=exact(x,F,True)
        try:op,h=prepare(x,.04,True,sy[:4])
        except (ValueError,RuntimeError,sp.linalg.ArpackNoConvergence,la.LinAlgError) as e:
            fail.append(dict(**meta0,n=len(F),error=str(e)));continue
        models.append(dict(**meta0,**h))
        for arm,v in w.items():
            for step,z in cycles(op,F,v['weights'],(1,2)):
                a=numeric(Y,z)
                e=norm((z[1]-Y[1])/np.sqrt(op.k),axis=1)/norm(Y[1]/np.sqrt(op.k),axis=1)
                info=dict(**meta0,arm=arm,step=step)
                assert max(e)<.005**step+1.e-10
                if fam.startswith('orig'):enclose(x,info,Y[1],z[1],keys,env)
                for j,k in enumerate(keys):
                    P=Y[1][j];H=z[1][j]
                    ix,under,m=pressure(P,H)
                    attr={}
                    if len(ix):
                        d=-P[ix]-np.maximum(0.,-H[ix]);positive=np.maximum(0.,-d)
                        assert np.max(abs(np.maximum(0.,d)-under))<1.e-12
                        at=int(ix[under.argmax()])
                        attr=dict(under_N=under.mean(),over_N=positive.mean(),mae_N=abs(d).mean(),
                         worst_N=under.max(),fe_worst_N=-P[at],hat_worst_N=-H[at],reversed=int(sum(H[ix]>0)),
                         worst_id=int(x['member_ids'][at]) if 'member_ids' in x else at,
                         absolute_axial_N=abs(P[ix]-H[ix]).mean())
                    scores.append(dict(**info,slot=j,key=k,**{s:a[s][j] for s in ['E','u','N','R','joint','u_r2','N_r2','R_r2']},
                          energy=e[j],bar_count=len(ix),**attr))
        if len(models)%10==0 or fam.startswith('orig'):print(len(models),t,round(clock()-start,1),flush=True)
    table(out/'responses.csv',scores);table(out/'envelopes.csv',env);table(out/'models.csv',models)
    dump(out/'failures.json',fail)
    provenance(out/'environment.json',[__file__,fit/'coefficients.json',ENGINE/'measures.py',ENGINE/'bounded.py',ENGINE/'graph_filter.py'])
    print('models',len(models),'fail',len(fail),'scores',len(scores),'envelopes',len(env))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--fit',type=Path,default=RES/'pressure_fit')
    a=cli.parse_args()
    evaluate(a.out,a.fit)

