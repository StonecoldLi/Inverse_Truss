"""Layout sees nominal templates and scales only. All observations remain unopened."""
def nominal(g):
    assert g in graphs
    with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
        x={k:f[k] for k in ['ids','nodes','T','rho','sigma','p','rand']}
    with np.load(C/f'registry/{g}.npz',allow_pickle=False) as f:
        assert np.array_equal(f['member_ids'],x['ids'])
        assert np.array_equal(f['sigma'],x['sigma'])
        assert np.array_equal(f['rho'],x['rho'])
        assert np.array_equal(f['T'],x['T'][:,:int(x['p'])])
        x['role']=f['member_role']
    m,n,b=x['T'].shape
    assert b==2 and n==int(split[g]['free_z']) and m==int(split[g]['members'])
    assert len(set(x['nodes']))==n and len(set(x['ids']))==m and len(x['role'])==m and set(x['role'])==set(roles)
    assert np.array_equal(np.sort(x['rand']),np.arange(n)) and (n+9)//10==int(x['p'])
    assert x['sigma'].shape==(2,) and np.isfinite(x['T']).all() and np.min(x['sigma'])>0
    assert x['rho'].shape==(m,) and np.min(x['rho'])>0 and np.max(x['rho'])<=1+1e-10
    return x

def class_prior(role):
    counts=Counter(role)
    assert set(counts)==set(roles)
    p=np.array([1/(3*counts[r]) for r in role])
    assert abs(p.sum()-1)<1.e-12
    return p

def matrix(x):
    coef=.25/(1-.25*x['rho'])
    W=np.einsum('ijk,k->ij',np.square(x['T']),.5/x['sigma']**2)
    return np.ascontiguousarray((W*coef[:,None]**2).T)
def greedy(V,w,k):
    # Lazy greedy over a monotone submodular sum. Old marginal gains upper-bound later gains.
    n,m=V.shape
    assert 0<k<=n and V.min()>=0
    gains=np.log1p(V)@w
    q=[(-v,i,-1) for i,v in enumerate(gains)]
    heapq.heapify(q)
    s=np.ones(m)
    order=[];val=[];visits=0
    for h in range(k):
        while True:
            neg,i,it=heapq.heappop(q)
            if it==h:break
            v=float(np.log1p(V[i]/s)@w)
            assert 0<=v<=-neg+1.e-10
            heapq.heappush(q,(-v,i,h))
            visits+=1
        order.append(i)
        val.append(-neg)
        s+=V[i]
    assert np.all(np.diff(val)<1.e-10)
    assert abs(float(np.log(s)@w)-sum(val))<1.e-10
    return order,val,visits
def do_layout():
    data=[];stats=[];timing=[]
    for g in graphs:
        t=tms()
        x=nominal(g);w=class_prior(x['role'])
        n=len(x['nodes']);k=(n+1)//2
        t1=tms()
        V=matrix(x)
        order,gain,visits=greedy(V,w,k)
        elapsed=tms()-t1
        chosen=set(order)
        rest=[i for i in range(n) if i not in chosen]
        assert len(rest)==n-k
        perm=np.array(order+rest)
        for j,i in enumerate(perm):
            data.append(dict(g=g,rank=j+1,geo=x['nodes'][j],rand=x['nodes'][x['rand'][j]],gain=x['nodes'][i],
                geo_index=j,rand_index=x['rand'][j],gain_index=i,utility_gain=gain[j] if j<k else ''))
        stats.append(dict(g=g,m=len(w),n=n,p=int(x['p']),scored_prefix=k,visits=visits,
            J10=float(np.log1p(V[order[:int(x['p'])]].sum(axis=0))@w),J50=sum(gain),J100=float(np.log1p(V.sum(axis=0))@w)))
        timing.append(dict(g=g,load_ms=t1-t,layout_ms=elapsed))
    table(R/'placement.csv',data)
    table(log/'cost.csv',timing)
    save(R/'split.csv',(A/'split.csv').read_bytes())
    dump(R/'config.json',dict(graphs=graphs,roles=roles,sizes=sizes,methods=methods,
        search_domain=[0.,.8],levels=[.1,.25],wide=[.1,.25,.50,.80],layout_design_level=.25,
        cal_offset=1,rank=115,healthy=120,seed=50321,resamples=2000,percentile=[.025,.975],
        overall_FPR=.05,desired_coverage=.8,single_static=['C06','WX'],training=False))
    dump(R/'layout.json',dict(stats=stats,placement=sha(R/'placement.csv'),model=sha(R/'layout.py'),config=sha(R/'config.json')))
    print('layout',len(data),'positions, members',sum(v['m'] for v in stats),'last prefix',stats[-1]['scored_prefix'],flush=True)
def positions():
    j=json.loads((R/'layout.json').read_bytes())
    assert j['placement']==sha(R/'placement.csv') and j['model']==sha(R/'layout.py') and j['config']==sha(R/'config.json')
    d=defaultdict(list)
    for v in rows(R/'placement.csv'):d[v['g']].append(v)
    assert list(d)==graphs
    out={}
    for g,r in d.items():
        n=int(split[g]['free_z'])
        assert len(r)==n
        out[g]={method:np.array([int(x[method+'_index']) for x in r]) for method in ('geo','rand','gain')}
        assert all(np.array_equal(np.sort(ar),np.arange(n)) for ar in out[g].values())
    return out
def nesting(orders,n):
    for method,z in orders.items():
        for size in sizes:
            k=(n*size+99)//100
            yield f'{method}{size:02d}',z[:k]
