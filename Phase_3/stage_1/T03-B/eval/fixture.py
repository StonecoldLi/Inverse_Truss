"""In-memory artificial records for shape and counting regression. No project inputs."""
def exercise():
    one=dict(g='25',row=6,member='1',member2='',d=.25,d2=0.,members=100)
    x=dict(score='5',method='B',seed='11',group_n='1',tol_ok='1',candidates='100',screen='',
            top='1|2|3',amplitudes='.24|.2|.1',first='1',rate='.24',ms='1',
            prob='.72',lo='.1',hi='.3',order50='1|2|3',k10='3')
    def mk(g,j,kind,scope,d=0.,role='',ns='main',held=False):
        t=dict(one,g=str(g+25),row=j,kind=kind,scope=scope,role=role,noise=ns,fold=g%3,
            d=d,member='1' if d else '',member2='2' if kind=='pair' else '',d2=.10 if kind=='pair' else 0.,
            family=('F1','C1','C2')[g//10],scale='S'+str(g//2%5+1),design=int(g in (10,20)),
            pool='held' if held else 'dev',stratum='S1-S3' if g//2%5<3 else 'S4-S5',
            sigma_C06=.01 if ns=='fixed' else .02,D0=d if kind=='single' and not held else None)
        if held:t['g']=str(g).zfill(2)
        return case(t,x,4+(j%3))
    rows=[]
    for g in range(30):
        for ns,j in [('main',0),('fixed',40)]:
            for h in range(12):rows.append(mk(g,j+h,'healthy','healthy',ns=ns))
            for h in range(4):rows.append(mk(g,j+12+h,'pair','pair',d=.25,ns=ns))
            j+=16
            for d in (.10,.25,.5,.8):
                for role in ('a','b','c'):
                    for h in range(2):
                        rows.append(mk(g,j,'single','primary' if d<.5 else 'strong',d,role,ns));j+=1
    for j in range(4):
        rows.append(mk(0,j,'healthy','healthy',held=True))
        rows.append(mk(0,j+4,'bias','bias_support',d=.25 if j<2 else 0.,held=True))
        rows.append(mk(0,j+8,'single','primary',d=.25,held=True))
    orig=pd.DataFrame(rows)
    blocks=[]
    for s in (0,*seeds):
        for m in fixed if s==0 else nets+branches:
            v=(orig[orig.pool=='held'] if m=='A1' else orig).copy()
            v['method']=m;v['seed']=s
            if m in ('C95','C99'):v['fallback']=1
            if m in ('PairC','PairP'):v['pair_count']=45
            if m in ('PairC','PairP','Simple','A1'):v[['prob','brier','lo','hi','covered','width']]=np.nan
            blocks.append(v)
    a=pd.concat(blocks,ignore_index=True)
    del blocks
    aggregate(a)
    return dict(artificial_rows=len(a),checks=len(outputs),in_memory_only=True)
