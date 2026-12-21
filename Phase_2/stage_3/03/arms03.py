from model03 import *
def reverse(x,rng):
    p=rng.permutation(len(x['xyz_m']));b=rng.permutation(len(x['connectivity']))
    idx=(3*p[:,None]+np.arange(3)).ravel()
    z={k:x[k][b] for k in ['member_role','E_Pa','area_m2','length_m']}
    z.update(xyz_m=x['xyz_m'][p],connectivity=np.argsort(p)[x['connectivity'][b,::-1]])
    rev=[]
    for k in ['free','fixed']:
        z[k]=np.flatnonzero(np.isin(idx,x[k]))
        rev.append(np.argsort(idx[z[k]]))
    return z,idx,[rev[0],np.argsort(b),rev[1]]

def test(t):
    x=dev.inputs(t,['C06','S350'])
    G=graph(x);W=init(11,G,True)
    sh,_,old=legacy_half(t)
    for k in ('xyz_m','free','fixed','area_m2','E_Pa','connectivity'):assert np.array_equal(x[k],old[k])
    assert np.array_equal(G['N'],o.graph(old,o.state(old,'H'))['N'])
    item=next(r for r in rows(S/'01/point_keys.csv') if r['tag']==t)
    f=np.zeros_like(sh);f[int(item['dof0'])]=-1000
    rng=np.random.default_rng(3104)
    a,b=x['F'];c=np.zeros_like(a);c[x['fixed']]=rng.normal(0,100,len(x['fixed']))
    F=np.stack([a,b,a+b,-a,2*a,c,0*a,f,sh])
    z,idx,rev=reverse(x,rng)
    rec=[]
    for w in (W[:5],W):
        ref=o.predict(G,W[:5],F,old,o.state(old,'H'))
        off=prediction(x,G,F,w,local=False)
        y=prediction(x,G,F,w)
        y1=prediction(x,G,F,w,explicit=True)
        perm=prediction(z,graph(z),F[:,idx],w,explicit=True)
        for j,(q,v) in enumerate(zip(Q,y)):
            out=dict(**meta(t),arm='B1' if len(w)>5 else 'B0',q=q)
            for key,r,s in [('zero',v[6],0*v[6]),('support',v[5],-c[x['fixed']] if j==2 else 0*v[5]),
                            ('neg',v[3],-v[0]),('twice',v[4],2*v[0]),('add',v[2],v[0]+v[1]),
                            ('off',off[j],ref[j]),('permute',perm[j][:,rev[j]],v),('explicit',y1[j],v)]:
                out[key]=check(r,s,(t,key,q))
            rec.append(out)
    local=prediction(x,G,F,W,global_on=False,explicit=True)
    audit=[]
    for case,h in [('single',7),('S_half',8),('zero',6)]:
        trace=np.zeros((H,len(x['xyz_m'])))
        features(x,F[h:h+1],gate(W,G['g'])[0][0],trace)
        d=distance(x,sources(x,F[h]))
        for j in range(H):
            assert np.all(trace[j,d>j+1]==0)
        if case=='single':assert all(np.any(trace[j,d==j+1]>0) for j in range(H))
        for q,arr,D in zip(Q,local,reach(x,F[h])):
            v=arr[h].copy()
            if q=='R':v+=F[h,x['fixed']]
            far=D>H
            assert not v[far].any()
            audit.append(dict(**meta(t),case=case,channel=q,sources=len(sources(x,F[h])),far=int(far.sum()),
                local_nonzero=int(np.count_nonzero(v)),max_active_hop=int(D[v!=0].max()) if v.any() else '',
                max_far=float(abs(v[far]).max(initial=0)),trace='|'.join(str(int(np.count_nonzero(u))) for u in trace)))
    return rec,audit

if __name__=='__main__':
    p=read(OLD/'plan.json')
    assert all(sha(OLD/k)==h for k,h in p['code'].items())
    pre=rows(S/'01/manifest.csv')
    assert all(sha(S/'01'/r['path'])==r['sha256'] for r in pre)
    hashes=(S/'02/evidence.sha256').read_text().splitlines()
    assert all(sha(S/'02'/n)==h for h,n in (v.split('  ',1) for v in hashes))
    assert all(set(train.keys(t))==set(keys) for t in tr)
    assert set(sel)=={t for t in dv if t.split('_')[2] in ['S1','S2','S3']}
    for t in dv:
        y=dev.targets(t,['S350','S650','L_patch_1','L_patch_2'])
        assert all(len(v)==4 and np.isfinite(v).all() for v in y.values())
    assert len(tr)==130 and len(sel)==18 and len(dv)==30
    G=graph(train.inputs(tr[0]))
    rs=[];ar=[]
    for t in read(S/'02/plan.json')['cross']:
        r,a=test(t);rs.extend(r);ar.extend(a)
    table('algebra.csv',rs);table('reach.csv',ar)
    table('arms.csv',[dict(arm=a,backbone=a[:2],library='H+' if a[2]=='1' else 'H',layers=4*int(a[1]),
        width=64*int(a[1]),params=sum(v.size for v in init(11,G,a[1]=='1')),global_basis='0a-H',state='H',
        reaction='internal-Fc',dtype='float64',local_readout='endpoints' if a[1]=='1' else 'none') for a in A])
    dump('preflight.json',dict(stage01=len(pre),stage02=len(hashes),plan_sha=sha(OLD/'plan.json'),model=sha('model03.py'),
         selection=sel,development=dv,train=tr,go=True))
    print(len(rs),len(ar),'passed',flush=True)

