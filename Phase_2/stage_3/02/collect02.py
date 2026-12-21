"""Roll up only the planned graph IDs, preserving all planned keys and duplicate flags."""
from setup02 import *
from held_checks import check_denials
def assemble():
    combined=defaultdict(list);counts=[];sources=[];stability=[];supp=[]
    for t in order:
        root=OUT/'work'/t
        L=read(root/'loads.csv');I=read(root/'integration.csv');Q=read(root/'projection.csv');E=read(root/'equilibrium.csv')
        ss=tr if t in train else dv
        keys=list(ss)+([] if t in train else winds)
        assert [r['key'] for r in L]==[r['key'] for r in E]==keys
        assert all(r['tag']==t for r in L+I+E+Q)
        assert len(index(Q,'space','key'))==(16 if t in train else 224)
        z=unpack(root/'forces.npz');y=unpack(root/'targets.npz')
        assert list(z['keys'])==keys and all(hasharr(f)==r['sha256'] for f,r in zip(z['F'],L))
        assert not any(k.startswith('X_') for k in keys)
        count=dict(**meta(t),planned=50,auxiliary=len(keys)-50)
        for pre in ('full','free'):
            groups={k:{k} for k in ss}
            for r in L[:50]:
                if r[pre+'_duplicates']:
                    for k in r[pre+'_duplicates'].split('|'):
                        union=groups[r['key']]|groups[k]
                        for b in union:groups[b]=union
            count[pre+'_unique']=len(set(tuple(sorted(v)) for v in groups.values()))
            count[pre+'_min']=min(float(r[pre+'_distance']) for r in L[:50])
        count['overlap01']=sum(r.get('collision01')=='1' for r in L)
        count['overlap_C']=sum(r.get('collision_old_C')=='1' for r in L)
        counts.append(count)
        stability.append(js(root/'stability.json'))
        cat=lib[role(t)].items[t]
        sources.append(dict(**meta(t),geometry=records[t]['geometry_id'],inputs=cat['inputs_sha'],labels=cat['labels_sha'],
                     **{k:sha(root/(k+s)) for k,s in [('forces','.npz'),('targets','.npz'),('spaces','.json')]}))
        # Independent superposition check: C06 + the first spatial case, through endpoint recovery.
        x=geometry(t);b=stability[-1]['spatial_check']
        ij=[keys.index('C06'),keys.index(b)]
        f=z['F'][ij].sum(0);u,n,r=(y[k][ij].sum(0) for k in 'uNR')
        vec=np.zeros_like(f);vec[x['free']]=u
        a,h=x['connectivity'].T
        delta=x['xyz_m'][h]-x['xyz_m'][a]
        disp=vec.reshape(-1,3)
        g=delta/norm(delta,axis=1)[:,None]
        N=x['area_m2']*x['E_Pa']/x['length_m']*((disp[h]-disp[a])*g).sum(1)
        v=np.zeros_like(disp)
        np.add.at(v,a,-N[:,None]*g);np.add.at(v,h,N[:,None]*g)
        resid=v.ravel()-f
        err=norm(resid[x['free']])/norm(f[x['free']]);assert err<=1e-10
        supp.append(dict(tag=t,added=b,free=err,N=check(N,n,(t,'sumN'),floor=1e-6),
                         R=check(resid[x['fixed']],r,(t,'sumR'),floor=1)))
        for name,rows in [('loads',L),('integration',I),('projection_checks',Q),('equilibrium',E)]:
            combined[name]+=rows
    for name,rows in dict(combined,counts=counts,stability=stability,sources=sources,superposition=supp).items():
        table(name+'.csv',rows)
        print(name,len(rows))
    labels=defaultdict(list)
    for r in combined['projection_checks']:
        labels[tuple(r[k] for k in ('role','space','group','kind','side','derived'))].append(r)
    out=[]
    for (part,name,group,kind,side,derived),rs in sorted(labels.items()):
        qs=[r for r in rs if r.get('eta')]
        row=dict(role=part,space=name,group=group,kind=kind,side=side,derived=derived,planned=len(rs),
                 self_omitted=len(rs)-len(qs),projected=len(qs),independent=sum(int(r['new']) for r in rs))
        if qs:
            row.update(dual=sum(int(r['dual_ge_030']) for r in qs),duplicates=sum(int(r['duplicate']) for r in qs))
            for k in ['rank','raw_rank','eta','eta_raw']:
                v=[float(r[k]) for r in qs]
                row.update({k+'_min':min(v),k+'_max':max(v),k+'_median':np.median(v)})
        out.append(row)
    table('projection_summary.csv',out)
    mp=read(OUT/'mapdl.csv')
    assert set(index(mp,'tag','key'))==set(product(cross,js(OUT/'plan.json')['cross_loads']))
    loads=index(combined['loads'],'tag','key')
    assert all(r['F_sha']==loads[r['tag'],r['key']]['sha256'] for r in mp)
    assert len(read(OUT/'view_checks.csv'))==178
    check_denials(read(OUT/'denied.csv'))
    for fn,keys in [('wind_delta',[k for k,s in dv.items() if s['kind']=='W']),('coefficient_checks',[k for k,s in dv.items() if s['kind']=='coeff'])]:
        assert set(index(read(OUT/(fn+'.csv')),'tag','key','seed'))==set(product(dev,keys,('11','29','47')))
    print('all keys joined')
if __name__=='__main__':assemble()

