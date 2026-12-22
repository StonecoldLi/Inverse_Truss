"""Independent timing including the complete Simple projection, without borrowing A0 matvec."""
def timing():
    q=[]
    for g in graphs:
        x=cache_load(g);ids=x['ids'];h=x['rho'];m=len(ids)
        gold={(r['condition'],int(r['row']),r['method']):r for r in rows(f'pred/{g}.csv')}
        idx=np.arange(m)
        for name,Y,T,cost in conditions(x):
            a=np.einsum('ij,ij->i',T,T)
            for i,y in zip(x['row'],Y):
                t=tic();z=np.linalg.norm(y);cf=.1/(1-.1*h)
                if name in ('geo10','fix01','prop05'):r=np.linalg.norm(y-T*cf[:,None],axis=1)
                else:r=np.sqrt(np.maximum(0,z*z+cf*(a*cf-2*(T@y))))
                simple,k=rank(r,np.full(m,.1),z,idx,ids)
                ms=elapsed(t);b=T[k]@y;c,d=coef(a[k],b,h[k])
                p,_=rank(np.linalg.norm(y-T[k]*c[:,None],axis=1),d,z,k,ids)
                end=elapsed(t)
                for met,v,tm in [('Simple',simple,ms),('P10',p,end)]:
                    ref=gold[name,i,met]
                    assert v['top']==ref['top'] and float(ref['score'])==v['score'] and ref['screen']==v['screen']
                    q.append(dict(g=g,row=i,condition=name,method=met,standalone_ms=tm))
    table('standalone.csv',q)
    return dict(n=len(q),sha=sha('standalone.csv'))
