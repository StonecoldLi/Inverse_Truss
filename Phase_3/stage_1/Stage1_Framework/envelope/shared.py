"""Tighter two-amplitude bounds and conservative model-only score checks.
No outcomes, reference scores, labels, sample indicators, or calibrated thresholds are read here.
"""
from scipy.optimize import brentq
from scipy.special import expit
basic=['geo10','gain10','geo100','fix01','full_fix01','strain','projbase']
more=['mixGain','mixGain2','zGain2','axFull','bothFull']
alpha=.05
def mixture(D):
    # log mean of the two collinear LRs. Invert with Newton from the upper bracket
    # where the larger LR alone is twice the target. The function is convex.
    a,b=D.T
    assert np.min(a)>0 and (a<=b).all() and np.max(b/a)<4
    v=(b-a)
    h=(a+b)*.5
    def parts(z):
        return a*(z-a*.5),b*(z-b*.5)
    def invert(logtarget):
        t=logtarget+math.log(2)
        z=np.minimum(a*.5+t/a,b*.5+t/b)
        for k in range(8):
            u,w=parts(z)
            dz=(np.logaddexp(u,w)-t)/(a+v*expit(v*(z-h)))
            z=z-dz
            if np.max(np.abs(dz)/(1+abs(z)))<3e-13:break
        return z
    return parts,invert

def joint_budget(D,w,budget,limit):
    # The same event under the null has the same q for both amplitudes.
    # Any split of its dual price yields an upper certificate; the feasible
    # solution below is for this RELAXATION, not for a simultaneous classifier.
    assert 0<budget<limit*len(w) and abs(w.sum()-1.)<1e-11
    assert np.isfinite(D).all() and D.min()>=0 and np.all(D[:,0]<=D[:,1])
    assert min(w)>0
    ds=np.maximum(D,1e-9)
    parts,invert=mixture(ds)
    zmax=-ndtri(limit)
    lw=np.log(w)
    def q_at(L):
        return np.maximum(zmax,invert(L-lw))
    def residual(L):return float(ndtr(-q_at(L)).sum()-budget)
    l,r=lw.min()-55.,lw.max()+20.
    logprice=brentq(residual,l,r,xtol=4e-14,rtol=8e-15) if residual(l)>0 else l
    price=math.exp(logprice)
    z=q_at(logprice)
    u,v=parts(z)
    # Keep an explicit positive price split even for saturated LR ratios.
    frac=np.clip(expit(u-v),1e-14,1-1e-14)
    upper=price*budget
    for d,pr in zip(ds.T,(frac*price,(1-frac)*price)):
        # Positive part at the optimal tail for a single amplitude after the split.
        zx=np.maximum(zmax,d*.5+(np.log(pr)+math.log(2)-lw)/d)
        upper+=np.maximum(.5*w*ndtr(d-zx)-pr*ndtr(-zx),0.).sum()
    # Feasibility at the actual D (including exact zero). Concavity allows uniform
    # scaling of all tail masses; use the lower chord, not rounded inverse CDFs.
    qs=ndtr(-z)
    used=float(qs.sum())
    lb=(w*.5)@(ndtr(D[:,0]-z)+ndtr(D[:,1]-z))
    lb*=min(1.,budget/max(1.e-300,used))
    upper=min(1.,upper+2e-11)
    assert abs(upper-lb)<3e-6 and upper+1e-11>=lb,(upper,lb,budget,limit)
    return dict(upper=upper,feasible_relaxation=lb,gap=upper-lb,price=price,
                sum_q_before_scaling=used,max_allocated_q=float(qs.max())*min(1.,budget/max(1.e-300,used)))

def safe_cut(D,w):
    # If log(top three masses) > log(3)+L, at least one log mass > L.
    # Construct a separately checked sufficient cutoff for a one-sided per-graph union bound.
    m=len(w)
    a0=-ndtri(alpha/m)
    pos=np.all(D>0,axis=1)
    assert np.all((D[:,0]==0)==(D[:,1]==0)) and pos.any()
    lw=np.log(w[pos])
    parts,invert=mixture(D[pos])
    def res(L):return float(ndtr(-invert(L-lw)).sum()-alpha)
    right=max(np.log(w).max()+20.,0.)
    left=np.log(w).min()-55.
    logt=brentq(res,left,right,xtol=1.e-14,rtol=1.e-14) if res(left)>0 else left
    if not pos.all():logt=max(logt,np.log(w[~pos]).max())
    logt+=1.e-8
    # Explicit lower bound on the standardized normal score needed for each rod.
    # Verify the log weight at every point, including the near-zero templates.
    z=invert(logt-lw-2e-10)
    u,v=parts(z)
    gap=logt-(lw+np.logaddexp(u,v)-math.log(2))
    if gap.min()<1e-12:
        bad=(gap<1e-12)
        d=D[pos][bad]
        z[bad]=np.min(.5*d+(logt-lw[bad]-1e-8)[:,None]/d,axis=1)
        u,v=parts(z);gap=logt-(lw+np.logaddexp(u,v)-math.log(2))
    union=ndtr(-z).sum()
    assert gap.min()>0 and union<=alpha and m*ndtr(-a0-1.e-10)<=alpha
    return dict(A0=(a0+1e-10)**2,Class2=math.log(3)+logt,Class2_null_bound=union,
        min_certified_log_margin=gap.min(),A0_null_bound=m*ndtr(-a0-1e-10),degenerate=int((~pos).sum()))

def get_data():
    f=X/'templates.json'
    assert sha(f)=='7a565bb34aec5927c9b6935e060cb3d46283b181cafc0a850d500ae027f88bad'
    src=json.loads(f.read_bytes());data={};prior=[];more_data=defaultdict(list)
    for name in basic:
        a=R/('D0_'+name+'.npy')
        data[name]=np.load(a,allow_pickle=False)
        info['inputs'][a.name]=sha(a)
    for g in graphs:
        t=X/'templates'/(g+'.npz')
        p=X/'distances'/(g+'.npz')
        assert sha(t)==src['templates'][g] and sha(p)==src['distances'][g]
        with np.load(t,allow_pickle=False) as m:
            role=m['role']
            cnt=Counter(role)
            assert set(cnt)==set(roles) and len(role)==int(split[g]['members'])
            prior.append(np.array([1./(3*cnt[r]) for r in role]))
        with np.load(p,allow_pickle=False) as m:
            for name in more:more_data[name].append(m[name])
    for name,v in more_data.items():data[name]=np.vstack(v)
    assert all(d.shape==(53488,2) for d in data.values())
    return data,prior

def test_budget():
    checks=[]
    for n in [6,120,336]:
        for a,b in [(0.,0.),(1.e-6,2.8e-6),(.4,1.1),(2.,5.),(10.,30.)]:
            for lim in (1.,alpha):
                r=joint_budget(np.tile([a,b],(n,1)),np.full(n,1/n),.15,lim)
                x=ndtri(.15/n)
                target=.5*(ndtr(a+x)+ndtr(b+x))
                assert abs(r['upper']-target)<2e-8
                checks.append(dict(n=n,weak=a,strong=b,limit=lim,upper=r['upper'],closed_form=target))
    table(Y/'analytic_tests.csv',checks)

def do_envelope():
    test_budget()
    config=Y/'plan.md'
    info['code']['envelope/plan.md']=sha(config)
    D,priors=get_data()
    grouped=[];total=[];cuts=[]
    w=np.concatenate(priors)/30
    for name,dd in D.items():
        global_limit=joint_budget(dd,w,alpha*3*30,1.)
        local=[];j=0
        for g,r in zip(graphs,priors):
            m=len(r);d=dd[j:j+m];j+=m
            rloc=joint_budget(d,r,alpha*3,alpha)
            detect=(r*.5)@(ndtr(ndtri(alpha)+d[:,0])+ndtr(ndtri(alpha)+d[:,1]))
            rec=dict(condition=name,g=g,rods=m,detect=detect,**rloc)
            assert rloc['upper']<=detect+2e-8
            local.append(rec)
            if name not in ('full_fix01','axFull','bothFull'):
                cuts.append(dict(condition=name,g=g,rods=m,**safe_cut(d,r)))
        grouped.extend(local)
        pergraph=sum(v['upper'] for v in local)/30
        assert pergraph<=global_limit['upper']+2.e-7 and j==len(w)
        item=dict(condition=name,**global_limit,per_graph_top=pergraph,per_graph_detect=sum(v['detect'] for v in local)/30,
            max_local_gap=max(v['gap'] for v in local))
        total.append(item)
        print(name,round(item['upper'],6),round(pergraph,6),flush=True)
    assert len(grouped)==360 and len(total)==12 and len(cuts)==270
    table(Y/'shared.csv',total)
    table(Y/'local.csv',grouped)
    table(Y/'diagnostic_cuts.csv',cuts)
    dump(Y/'receipt.json',dict(plan=sha(config),code=sha(Y/'shared.py'),inputs=info['inputs'],
        outputs={n:sha(Y/n) for n in ['shared.csv','local.csv','diagnostic_cuts.csv','analytic_tests.csv']}))
