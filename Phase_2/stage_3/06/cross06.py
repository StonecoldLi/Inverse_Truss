"""Independent coefficient/endpoint check for every 06.1A graph-load."""
from base06 import *
from scipy.linalg import lstsq

def cross():
    archive=keyed(read('representation.csv'),'tag','key')
    rows=[]
    for m in read('roster.csv'):
        t=m['tag']
        view=b.train if t in b.tr else b.dev
        keys=templates if m['group'].endswith('template') else inner
        x=view.inputs(t,keys); Y=view.targets(t,keys); F=x['F']
        g=b.graph(x);l=b.features(x,F)
        k=x['E_Pa']*x['area_m2']/x['length_m']
        for i,key in enumerate(keys):
            ref=archive.pop((t,key))
            info=dict(group=m['group'],tag=t,key=key)
            Fc=F[i,x['fixed']]
            den=np.maximum([norm(Y[q][i]) for q in Q],floors)
            target=[Y['u'][i],Y['N'][i],Y['R'][i]+Fc]
            U=np.hstack((g['U'],l[0][i]))
            # Apply the original forward-end operator to all columns. No external
            # term on the columns. Apply the full force to the fitted displacement.
            hh,_=b.o.recover(x,k,np.zeros((U.shape[1],F.shape[1])),U.T)
            M=np.vstack([z.T/v for z,v in zip(hh,den)])
            y=np.concatenate([a/v for a,v in zip(target,den)])
            for j,q in enumerate('uNRJ'):
                if q!='J':
                    A0=np.hstack((g['UNT'[j]],l[j][i]))
                    a,_,rank,_=lstsq(A0,target[j],cond=1e-12,lapack_driver='gelsy')
                    out=A0@a
                    if q=='R':out=out-Fc
                    loss=(norm(out-Y[q][i])/den[j])**2
                else:
                    a,_,rank,_=lstsq(M,y,cond=1e-12,lapack_driver='gelsy')
                    out,_=b.o.recover(x,k,F[i:i+1],(U@a)[None])
                    loss=np.mean([(norm(z[0]-Y[h][i])/v)**2 for z,h,v in zip(out,Q,den)])
                error=abs(loss-float(ref[q+'_sq12']))
                info.update({q+'_gelsy_rank':rank,q+'_gelsy_sq':loss,q+'_gelsy_diff':error})
                # CPQR rank selection can differ for ill-conditioned rows. Never
                # count a disagreement as a reliable exceedance.
                if int(ref[q+'_reliable']):
                    assert error<=1e-9 and rank==int(ref[q+'_rank12']),(t,key,q,error,rank)
                    if int(ref[q+'_over2']):assert loss>.0004+1e-9
            rows.append(info)
    assert len(rows)==930 and not archive
    table('independent.csv',rows)
    print('Independent QR and endpoint checks',len(rows),{q:max(z[q+'_gelsy_diff'] for z in rows) for q in 'uNRJ'})
if __name__=='__main__':cross()
