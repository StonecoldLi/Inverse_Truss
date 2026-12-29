"""Independent full fraction solution vs the two-state comparison."""
from bridge import *
from enclose_test import simple,solve,frac
from state_distance import CertifiedSingles,assess,evaluate_pair,Distance,Q,single_values,degree_values
import itertools

def verify():
    x=simple();F=x['F'];I=np.array([0,4,8]);S=np.array([4,1,0,2,5])
    cert=CertifiedSingles(x,F,I);ic=Influence(x,F,I)
    B,K=frac(ic.B.toarray()),frac(ic.k)
    rhs=frac(F[:,x['free']]).T
    def y(member=None,d=0.):
        k=K.copy()
        if member is not None:k[member]*=(1-Q(d))
        return solve(B.T@(k[:,None]*B),rhs)[S,:].T.ravel()
    def contains(a,ball):
        c=[Q(z,1<<ball.bits) for z in ball.vals]
        diff=sum((v-t)**2 for v,t in zip(a,c))
        assert diff<=ball.err**2
        z=sum(v*v for v in a);m,n=ball.size()
        assert m*m<=z<=n*n
    base=cert.baseline(S)
    u0=y();contains(u0,base)
    states={}
    for j,i in enumerate(I):
        for d in [.0001,.1,.1001,.25,.90]:
            exact_change=y(i,d)-u0
            ball=cert.state(j,d,S);contains(exact_change,ball)
            T,V=single_values(ic,j,d)
            r=assess(ball,base.size(),{k:a[:,S].ravel() for k,a in V.items()})
            states[(j,d)]=(exact_change,r,T[:,S].ravel())
    details=[]
    for a,b in itertools.combinations(states,2):
        u,l,A=states[a];v,r,B=states[b]
        diff=v-u
        ball=r[0].ball.minus(l[0].ball);contains(diff,ball)
        other=degree_values(ic,a[0],a[1],b[1]) if a[0]==b[0] else {}
        more={k:z[:,S].ravel() for k,z in other.items()}
        q=evaluate_pair(base.size(),l,r,A,B,more)
        g2=sum(h*h for h in diff)
        count=0
        for k,z in dict({k:B-A if k=='total' else r[1][k]-l[1][k] for k in l[1]},**more).items():
            dev=diff-frac(z)
            err=sum(h*h for h in dev)
            aa,bb,cc,dd=ball.error(z)
            assert aa*aa<=err<=bb*bb and cc<=max(abs(dev))<=dd
            if q['active']==1:
                assert err<=Q(q[k+'_rel'])**2*g2
                assert (q[k+'_relative']==1)==(err*2500<=g2)
            assert (q[k+'_absolute']==1)==(max(abs(dev))*10**8<=1)
            if k in l[1]:
                le=u-frac(l[1][k]);re=v-frac(r[1][k])
                se=max(sum(h*h for h in le),sum(h*h for h in re))
                assert (q[k+'_separate']==1)==(4*se<g2)
            count+=1
        details.append(dict(first_index=a[0],second_index=b[0],dA=a[1],dB=b[1],methods=count,
             active=q['active'],clear=1,norm_upper_um=q['norm_hi_um'],radius_um=q['radius_um']))
    same=evaluate_pair(base.size(),l,l,A,A)
    assert same['active']==-1 and same['total_relative']=='' and same['update_absolute']==1
    # Include an intentionally biased example with an accurate difference.
    p=l[1]['update']+1.e-3;w=r[1]['update']+1.e-3
    ex=evaluate_pair(base.size(),assess(l[0].ball,base.size(),{'biased':p}),
           assess(r[0].ball,base.size(),{'biased':w}),A,B)
    assert ex['biased_separate']==-1 and ex['biased_absolute']==1
    controls=0
    for j,d,s in [(-1,.1,S),(0,-.1,S),(0,1.,S),(1,.05,[1,1])]:
        try:cert.state(j,d,s)
        except ValueError:controls+=1
    assert controls==4 and len(details)==105 and sum(v['methods'] for v in details)==375
    return details

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert_fresh(a.out);v=verify()
    table(a.out/'fraction.csv',v);print('Two states:',len(v),'pairs,',sum(z['methods'] for z in v),'exact tests, 4 input rejections, bias, zero.')

