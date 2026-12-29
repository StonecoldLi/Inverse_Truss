"""Rational tests of projected row bounds including repeated point terms, background and weight."""
from bridge import *
from enclose_test import frac,solve,simple
from row_certificate import RowAudit,Q,upper,verdict
def toy():
    x=simple();I=np.array([0,1,2,4,5,8]);S=np.array([0,1,2,3,4]);bg=x['F']
    T=uplift(x,I,*WEIGHT)
    v=RowAudit(x,I,S,bg,WEIGHT)
    b,c,k,_=system(x);k=frac(k);B=frac(b.toarray());K=B.T@(k[:,None]*B)
    tests=[];rng=np.random.default_rng(4628)
    for r in (1,2,4,6):
        for j in range(8):
            idx=rng.choice(len(I),r,replace=False);d=rng.uniform(.0001,.25,r)
            if j==3:d[0]=.93
            z=rng.integers(0,len(x['xyz_m']),size=5)
            forces=rng.normal(size=(5,3));coeff=rng.normal(size=2)
            gravity=coeff[0] if j%2 else None
            u,p,h=v.centre(z,forces,idx,d,coeff,gravity)
            F=frac(coeff)@frac(bg)
            for a,y in zip(z,forces):F[3*a:3*a+3]+=frac(y)
            DF=0 if gravity is None else Q(float(gravity))*(frac(T[:,idx])@frac(d))
            Kd=k.copy();Kd[I[idx]]*=1-frac(d)
            A=B.T@(Kd[:,None]*B)
            f=x['free']
            before=solve(K,F[f,None]);after=solve(A,(F+DF)[f,None])
            real=(after-before)[S,0];span=max(abs(Q(m,1<<p)-l) for m,l in zip(u,real))
            assert span<=h,(r,j,float(span),float(h))
            y=np.asarray([float(w) for w in real])
            lo,hi,t=verdict((u,p,h),y)
            assert lo<=max(abs(m-Q(float(w))) for m,w in zip(real,y))<=hi and t==1
            assert verdict((u,p,h),y+2.e-8)[2]==-1
            assert verdict((u,p,h+Q(1,10**6)),y)[2]==0
            tests.append(dict(rank=r,row=j,gravity=gravity,peak_m=upper(span),bound_m=upper(h),
                                   within=True,false_accepted=0))
    return tests
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();r=toy();assert_fresh(a.out);table(a.out/'solves.csv',r)
    provenance(a.out/'environment.json',[__file__,ENGINE/'row_certificate.py'])
    print(len(r),max(u['bound_m'] for u in r))

