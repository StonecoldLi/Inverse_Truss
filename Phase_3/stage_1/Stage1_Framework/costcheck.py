"""Implementation-only comparison on identical observations. No score table is available here."""
def do_costcheck():
    info['code']['tradeoffs.md']=sha(R/'tradeoffs.md')
    checks=[];timing=[]
    for g in graphs:
        x=nominal(g);p=int(x['p'])
        tem=nominal_view(x,'geo10',np.arange(p),False)
        with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
            full={'delta':f['delta'],'row':f['row']}
        samples=[sample(full,j,np.arange(p),'delta',tem) for j in range(40)]
        for form in (True,False):estimate_one(tem,samples[0],form)
        for j,obs in enumerate(samples):
            record=defaultdict(list)
            for r in range(3):
                out={}
                for direct in ((True,False) if (j+r)%2==0 else (False,True)):
                    out[direct],cost=estimate_one(tem,obs,direct)
                    if direct:record['A0_direct'].append(cost['A0'])
                    else:
                        for method in methods:record[method].append(cost[method])
            a=out[True]['A0'];b=out[False]['A0']
            same=all(a[k]==b[k] for k in ('top','first','tol_ok','group_n','failed'))
            rates=[abs(float(u)-float(v)) for u,v in zip(a['amplitudes'].split('|'),b['amplitudes'].split('|')) if u and v]
            gap=abs(a['score']-b['score'])
            assert same and gap<1e-7 and not any(rates)
            k=dict(g=g,row=full['row'][j],rods=len(x['ids']),stations=p)
            checks.append(dict(**k,match=int(same),top=a['top'],first=a['first'],direct=a['score'],quadratic=b['score'],gap=gap))
            for m,v in record.items():
                assert len(v)==3
                timing.append(dict(**k,method=m,rep1=v[0],rep2=v[1],rep3=v[2],median_ms=np.median(v)))
    assert len(checks)==1200 and len(timing)==6000
    table(R/'residual_check.csv',checks)
    table(log/'timing.csv',timing)
    print(len(checks),max(v['gap'] for v in checks))
