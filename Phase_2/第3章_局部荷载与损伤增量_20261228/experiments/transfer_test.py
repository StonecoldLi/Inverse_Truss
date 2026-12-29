"""Exact rational small truss and deliberately inconsistent outputs."""
from bridge import *
from enclose_test import simple,solve,frac
from transfer_certificate import TransferAudit,Ball,Q,upper
def test(out):
    assert_fresh(out)
    x=simple();I=np.array([0,1,2,4,5,8]);S=np.array([0,1,2,3,4]);bg=x['F'];f=x['free']
    T=frac(uplift(x,I,*WEIGHT))
    b,_,k,_=system(x);k=frac(k);B=frac(b.toarray());K=B.T@(k[:,None]*B)
    obj=TransferAudit(x,I,S,bg,WEIGHT)
    records=[];rng=np.random.default_rng(49220)
    for r in (1,2,4,6):
        for j in range(10):
            idx=rng.choice(len(I),r,replace=False);d=rng.uniform(.0001,.25,r)
            if j==3:d[0]=.93
            if j==6:d[-1]=.0000003
            z=rng.integers(0,len(x['xyz_m']),size=5);z[2:4]=[4,4]
            forces=rng.normal(size=(5,3));coeff=rng.normal(size=2)
            if j==0:forces*=0.;coeff*=0.
            if j==8:forces*=1.e7
            g=coeff[0] if j%2 else None
            ref=obj.evaluate(z,forces,idx,d,coeff,g)
            F=frac(coeff)@frac(bg)
            for a,y in zip(z,forces):F[3*a:3*a+3]+=frac(y)
            gamma=Q(0) if g is None else Q(float(g))
            DF=gamma*(T[:,idx]@frac(d))
            Kd=k.copy();Kd[I[idx]]*=1-frac(d)
            A=B.T@(Kd[:,None]*B)
            before=solve(K,F[f,None]);after=solve(A,(F+DF)[f,None])
            Jac=solve(A,B[I].T*((B[I]@after)[:,0]*k[I])[None,:]+gamma*T[f,:])
            real=[before[S,0],(after-before)[S,0],after[S,0],*list(Jac[S].T)]
            balls=[*ref[:3],*ref[3]]
            for p,(ball,a) in enumerate(zip(balls,real)):
                den=1<<ball.bits
                radius=Q(ball.rad,den);e=max(abs(Q(c,den)-v) for c,v in zip(ball.values,a))
                assert e<=radius and Q(ball.small**2,den**2)<=sum(v*v for v in a)<=Q(ball.large**2,den**2)
                signal=sum(v*v for v in a)
                step=10000 if p>=3 else 1
                active=signal>step**2*max(Q(1,10**24),sum(v*v for v in real[0])*Q(1,10**18))
                status=ball.strong(balls[0],step)
                assert not status or active==(status>0)
                for delta in (0.,2.e-8*step):
                    trial=np.asarray([float(v)+delta for v in a])
                    q=ball.compare(trial,step=step,details=True)
                    diff=frac(trial)-a;err=max(abs(diff))/step
                    assert Q(q['abs_lower_m'])<=err<=Q(q['abs_upper_m'])
                    assert q['absolute']==(1 if not delta else -1)
                    if signal and q['relative_lower'] is not None:
                        z2=sum(t*t for t in diff)/signal
                        assert Q(q['relative_lower'])**2<=z2<=Q(q['relative_upper'])**2
                        if q['relative']:assert (q['relative']==1)==(z2<=Q(1,2500))
                records.append(dict(rank=r,trial=j,field=p,exact_difference=upper(e),radius=upper(radius),active=status,ok=1))
    # The reference may include zero. No definite relative verdict may be made here.
    c=Ball([Q(0)]*5,Q(1,1000),128)
    assert c.compare(np.zeros(5))[:2]==(0,0)
    assert c.strong(c)==0
    assert len(records)==360
    table(out/'rational.csv',records);provenance(out/'environment.json',[__file__,ENGINE/'transfer_certificate.py'])
    print('40 rational cases / 360 vectors, peak radius',max(z['radius'] for z in records))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True)
    test(a.parse_args().out)

