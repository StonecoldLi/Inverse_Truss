"""Check two keys before opening the full batches. They add no observations."""
from operators06 import *
from scipy.linalg import lstsq
def pilot():
    plan=js('plan.json')
    t,*keys=plan['first_check']
    assert sha(ROOT/'train_sample.csv')==plan['sample_sha']
    W,_=heads()
    x,ids,Y=get_batch(t,keys)
    ops=mechanics(x)
    G=b.graph(x);F=x['F'];L=b.features(x,F)
    report=[]
    for i,name in enumerate(keys):
        Fc=F[i,x['fixed']]
        a,spc=projection(G,L,Fc,Y,i,ops)
        X,M,y,T,d=spc
        # Independent solution via rank-revealing QR with explicit coefficients.
        qcheck=[]
        for q,m,r,den in zip(Q,X,T,d):
            opt=lstsq(m,r,cond=1e-12,lapack_driver='gelsy')[0]
            pred=m@opt-(Fc if q=='R' else 0.)
            qcheck.append(abs((norm(pred-Y[Q.index(q)][i])/den)**2-a[q+'_sq12']))
        u=X[0]@lstsq(M,y,cond=1e-12,lapack_driver='gelsy')[0]
        Z,_=b.o.recover(x,ops[0],F[i:i+1],u[None])
        qcheck.append(abs(np.mean([(norm(z[0]-v[i])/k)**2 for z,v,k in zip(Z,Y,d)])-a['J_sq12']))
        assert max(qcheck)<1e-9,qcheck
        for s,w in W.items():
            P,coef,checks=direct(x,G,F,w,L)
            independently=b.prediction(x,G,F,w,explicit=True)
            H,sts=recover(x,F,Y,P,ops)
            r=dict(tag=t,key=name,seed=s,**{k:v[i] for k,v in {**checks,**sts}.items()})
            compare_space(P,H,coef,i,Fc,spc,a,r)
            r.update(alt_fit_diff=max(qcheck),Fc_norm=norm(Fc),R_den=d[2],shifted_R_norm=norm(T[2]),
                     ungated_vs_explicit=max(norm(z[i]-p[i])/k for z,p,k in zip(independently,P,d)),
                     omit_Fc=norm(P[2][i]+Fc-Y[2][i])/d[2],
                     double_Fc=norm(P[2][i]-Fc-Y[2][i])/d[2],
                     wrong_den=norm(P[2][i]-Y[2][i])/max(norm(T[2]),1))
            assert r['ungated_vs_explicit']<1e-10
            if name=='C06':
                assert norm(Fc)>0 and all(abs(r[k]-r['direct_R'])>1e-8 for k in ('omit_Fc','double_Fc','wrong_den'))
            report.append(r)
        print(t,name,'Fc',norm(Fc),'R',d[2],'fit cross',max(qcheck),'rank/sq',
              [(q,a[q+'_rank12'],a[q+'_sq12'],a[q+'_reliable']) for q in (*Q,'J')])
    table('pilot.csv',report)
if __name__=='__main__':pilot()
