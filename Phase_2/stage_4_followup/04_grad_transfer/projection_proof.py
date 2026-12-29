"""Audit the single linearly reproducible half-span load; provide an independent least-squares certificate."""
from load_basis import *
def main():
    v=view('dev');t='dev_C2_S1_01';x=v.inputs(t);f=x['free'];keys,C=coeffs();F,_=basic(x)
    H=simulate(t,x,F,C);p=holdout(x)[0][0]
    n=[r['key'] for r in read(S/'02/load_plan.csv') if r['part']=='train']
    choice=np.array(list(range(8))+list(range(38,50)))
    G=H[choice][:,f].T
    norms=norm(G,axis=0)
    Q=G/norms
    y,_,rank,_=np.linalg.lstsq(Q,p[f],rcond=1e-10);y/=norms
    # Provide the numerically independent representation, the full force and the reaction-only remainder.
    ref=y@H[choice]
    print('rank',rank,'relative',relative(ref[f],p[f]),'including constrained components',relative(ref,p))
    assert relative(ref[f],p[f])<1.e-11
    table(GRAD/'overlap_coefficients.csv',[dict(tag=t,basis=n[i],scale=d) for i,d in zip(choice,y)])
    np.savez(GRAD/'overlap_certificate.npz',tag=t,basis=np.array(n)[choice],coefficients=y,F=H[choice],free=f,actual=p)
    dump(GRAD/'overlap.json',dict(tag=t,key='half',relative_free=relative(ref[f],p[f]),relative_full=relative(ref,p),
        rank=int(rank),size=len(x['xyz_m']),criterion=1e-10,interpretation='Reproducible on the free DOFs, on this graph only.'))
if __name__=='__main__':main()
