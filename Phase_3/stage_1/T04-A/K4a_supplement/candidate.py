"""Only the original geo10 A0 stream. Row routing stays outside the numerical fit."""
def main():
    Gate=code(V/'interface/gate.py')['ObservationGate']
    Located=code(D/'location.py')['LocatedZ']
    layout=rows(T/'layout.csv');orig=rows(S/'T03-A/layout.csv')
    out=[];tests=[];maps=0;timings=[]
    for g in range(25,55):
        with np.load(S/f'T03-A/registry/{g}.npz',allow_pickle=False) as x,np.load(S/f'T03-A/replay/{g}.npz',allow_pickle=False) as o,np.load(T/f'cache/{g}.npz',allow_pickle=False) as c:
            p=len(x['pick']);pick=x['pick'];ids=x['member_ids'];h=x['rho'];m=len(h)
            loc=x['xyz_m'][pick];s=x['sigma']
            assert np.array_equal(x['T'],c['T'][:,:p]) and np.array_equal(ids,c['ids'])
            assert np.array_equal(h,c['rho']) and np.array_equal(s,c['sigma'])
            assert np.array_equal(x['node_ids'][pick],c['nodes'][:p])
            assert set(o.files)=={'delta_mm','valid','sigma_mm'}
            original=[r for r in orig if r['g']==str(g)]
            positions=[r for r in layout if r['g']==str(g)][:p]
            assert len(positions)==len(original)==p and len(set(pick))==p
            for j,(a,b) in enumerate(zip(positions,original)):
                assert a['rank']==b['rank']==str(j+1) and a['slot']==b['slot']==str(pick[j])
                assert a['geo']==b['node']==x['node_ids'][pick[j]]
                assert a['dof']==b['dof']==str(3*pick[j]+2) and int(a['dof']) in x['free']
                assert np.array_equal([float(a[k]) for k in 'xyz'],loc[j]) and b['axis']=='Z' and b['unit']=='mm'
                maps+=1
            view=Located(loc,Gate('z',m,p,Z=x['T'],sigma=s))
            seq=np.random.default_rng([40427,g]).permutation(p)
            assert not np.array_equal(seq,np.arange(p))
            old=c['delta'][:,:p];idx=c['row'];d=o['delta_mm'];ok=o['valid'];sigma=o['sigma_mm']
            assert len(set(idx))==len(idx)==40 and np.array_equal(old,d[idx])
            for row in idx:
                z=dict(delta_mm=d[row],valid=ok[row],loads=('C06','W+X'),sigma_mm=sigma[row])
                geo=dict(coordinates=loc,axis='Z',units='mm')
                t=time.perf_counter()
                y,W=view(z,**geo)
                timings.append(1000*(time.perf_counter()-t))
                shuffled=view(dict(z,delta_mm=d[row][seq],valid=ok[row][seq]),coordinates=loc[seq],axis='Z',units='mm')
                assert np.array_equal(y,shuffled[0]) and W is shuffled[1]
                if row==idx[0]:
                    swapped=dict(z,delta_mm=d[row][seq])
                    assert not np.array_equal(view(swapped,**geo)[0],y)
                    dup=loc.copy();dup[0]=loc[-1]
                    wrong=loc.copy();wrong[0,0]+=1e-5
                    missing=ok[row].copy();missing[0,1]=False
                    nan=d[row].copy();nan[0,0]=np.nan
                    for name,packet,metadata in [
                        ('duplicate',z,dict(geo,coordinates=dup)),('unknown_point',z,dict(geo,coordinates=wrong)),
                        ('axis',z,dict(geo,axis='Y')),('unit',z,dict(geo,units='m')),
                        ('mask',dict(z,valid=missing),geo),('load',dict(z,loads=('W+X','C06')),geo),
                        ('hidden',dict(z,member=ids[0]),geo),('sigma',dict(z,sigma_mm=2*s),geo),
                        ('nan',dict(z,delta_mm=nan),geo),('case_key',dict(z,row=row),geo),
                        ('missing_point',z,dict(geo,coordinates=loc[:-1])),('extra_channel',dict(z,delta_mm=d[row][:,:1]),geo)]:
                        try:view(packet,**metadata)
                        except ValueError as e:tests.append(dict(g=g,case=name,rejected=1,reason=str(e)))
                        else:raise AssertionError((g,name))
                # Continuous coefficient fit. Full vector norm, and explicit complete tie groups.
                a=np.einsum('ij,ij->i',W,W);cap=.8/(1-.8*h)
                coef=np.clip(np.divide(W@y,a,where=a*cap*cap>1e-14,out=np.zeros(m)),0,cap)
                res=np.linalg.norm(y-W*coef[:,None],axis=1)
                order=np.argsort(res);l=np.linalg.norm(y);tol=1e-7+1.e-10*l
                n=0;lead=0
                while n<m and n<3:
                    end=n+1
                    while end<m and res[order[end]]<=res[order[n]]+tol:end+=1
                    if n==0:lead=end
                    if end>3:break
                    n=end
                j=order[0]
                out.append(dict(g=g,row=int(row),score=float(max(l*l-res[j]*res[j],0.)),tol_ok=int(l-res[j]>tol),
                          group_n=lead,first=ids[j] if lead==1 else '',top='|'.join(ids[order[:n]]),
                          rate=coef[j]/(1+h[j]*coef[j]) if lead==1 else ''))
    assert maps==1344 and len(out)==1200 and len(tests)==360
    table('proposals',out);table('point_checks',tests)
    res=dict(points=maps,rows=len(out),permutations=len(out),negative=len(tests),digest=sha(D/'proposals.csv'),script=sha(D/'candidate.py'),adapter=sha(D/'location.py'))
    save('submitted.json',res)
    info['adapter_only_ms']={'median':np.median(timings),'p95':np.quantile(timings,.95)}
    return res
