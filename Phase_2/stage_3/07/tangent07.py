"""Post hoc development-only directional sensitivity, matching the 01.4B swap. No test inputs or model changes."""
from common07 import *
import model03 as b
from scipy.sparse.linalg import splu
def run():
    cases=read(S/'01/section_B/selection.csv');assert len(cases)==9
    old={(r['tag'],int(r['seed'])):r for r in read(S/'01/section_swap.csv') if r['delta_E']}
    assert len(old)==27
    W={}
    for r in read(R/'models.csv'):
        if r['arm']=='B11' and r['mode']=='fixed':
            src=S/r['source'];assert sha(src)==r['sha']
            with np.load(src) as z:W[int(r['seed'])]=[z['w'+str(i)][199] for i in range(9)]
    results=[];tests=[]
    for c in cases:
        t=c['tag'];x=b.dev.inputs(t,['C06']);F=x.pop('F')
        assert b.digest(F)==c['force_C06']
        ids=b.dev.ids(t)['member_ids']
        ij=[int(c[k]) for k in ['row1_0','row2_0']]
        assert list(map(int,ids[ij]))==[1,2]
        base=x['area_m2'];sign=np.zeros_like(base);sign[ij]=[1,-1]
        assert base[ij[0]]==base[ij[1]]
        B,A,K=b.o.matrix(x,k=x['E_Pa']*base/x['length_m'])
        k=base*x['E_Pa']/x['length_m'];f=x['free'];g=x['fixed']
        lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
        Bf=B[:,f];Bc=B[:,g]
        u=lu.solve(F[0,f]);n=k*(Bf@u)
        du=lu.solve(-(Bf.T@(n*sign)))
        dn=k*(Bf@du)+sign*n
        dr=Bc.T@dn
        exact=[du,dn,dr]
        residual=norm(Bf.T@dn)/norm(n*sign)
        assert residual<1e-9
        def evaluate(a):
            z=dict(x,area_m2=base*(1+sign*a))
            G=b.graph(z);L=b.features(z,F)
            Z={s:[v[0] for v in b.prediction(z,G,F,w,features0=L)] for s,w in W.items()}
            k0=k*(1+sign*a);K0=(Bf.T@Bf.multiply(k0[:,None])).tocsc()
            u0=splu(K0,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True}).solve(F[0,f])
            Z['FE']=[p[0] for p in b.o.recover(z,k0,F,u0[None,:])[0]]
            return Z
        delta={}
        for step in [.15,.002,.001,.0005]:
            plus=evaluate(step);minus=evaluate(-step)
            delta[step]={s:[(a-bb)/(2*step) for a,bb in zip(plus[s],minus[s])] for s in plus}
        for j,(q,y,fl) in enumerate(zip(Q,exact,floors)):
            assert norm(y)>fl
            tests.append(dict(tag=t,channel=q,reference_norm=norm(y),residual=residual,
                          coarse=rel(delta[.002]['FE'][j],y,fl),medium=rel(delta[.001]['FE'][j],y,fl),
                          fine=rel(delta[.0005]['FE'][j],y,fl),secant=rel(delta[.15]['FE'][j],y,fl)))
            for s in seeds:
                z=delta[.0005][s][j];source=old[t,s]
                diff=rel(delta[.15][s][j],delta[.15]['FE'][j],fl)
                results.append(dict(tag=t,family=c['family'],scale=c['scale'],channel=q,seed=s,fe_norm=norm(y),pred_norm=norm(z),
                     rel=rel(z,y,fl),ratio=norm(z)/norm(y),cos=(y@z)/(norm(y)*norm(z)),flip=int(y@z<0),
                     step_change=rel(delta[.001][s][j],z,fl),step_change_vs_FE=norm(delta[.001][s][j]-z)/norm(y),
                     secant=diff,archived_delta=source['delta_'+q],replay=abs(diff-float(source['delta_'+q]))))
    print([(q,max(r[q] for r in tests)) for q in ('residual','coarse','medium','fine','secant')])
    print([(q,max(r[q] for r in results)) for q in ('replay','step_change','step_change_vs_FE')])
    for q in Q:
        items=[r for r in results if r['channel']==q]
        print(q,[(k,np.median([r[k] for r in items]),np.mean([r[k] for r in items])) for k in ('rel','ratio','cos','flip')])
    assert max(r['replay'] for r in results)<1e-5 and max(r['fine'] for r in tests)<1e-5
    assert max(r['step_change_vs_FE'] for r in results)<1e-5
    table(R/'dev/tangent_check.csv',tests);table(R/'dev/tangent.csv',results)
if __name__=='__main__':run()
