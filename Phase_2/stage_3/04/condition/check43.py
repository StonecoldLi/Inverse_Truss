"""Recompute totals and differences from saved vectors by padding to full 3N, not by slicing the union."""
from plan43 import *
def full(x,y,q):
    if q=='N':return y
    z=np.zeros(x['xyz_m'].size)
    z[x['free' if q=='u' else 'fixed']]=y
    return z
def validate():
    pairs=read(R/'condition_pairs.csv')
    ids=index(pairs,'tag','seed','condition','phase','key')
    baseline=index(read(HERE/'original_scores.csv'),'tag','seed','key')
    mat=index(read(HERE/'variants.csv'),'tag','condition')
    lds=index(read(HERE/'loads.csv'),'tag','condition','key')
    assert len(ids)==243 and len(baseline)==54 and len(mat)==27 and len(lds)==54
    worst=0.;rows=[]
    reg=index(read(HERE/'roster.csv'),'tag')
    for t in TAGS:
        x=original(t)
        y=b.dev.targets(t,LOADS);p=load(HERE/'predictions'/(t+'_original.npz'))
        for c in TRIALS:
            m=mat[t,c];file=HERE/m['path'];assert sha(file)==m['sha256']
            z=load(file);v=load(HERE/'predictions'/(t+'_'+c+'.npz'))
            assert np.array_equal(x['F'],z['F'][:2])
            assert np.array_equal(x['member_ids'],z['member_ids']) and np.array_equal(x['node_ids'],z['node_ids'])
            assert np.array_equal(x['connectivity'],z['connectivity']) and np.array_equal(z['E_Pa'],x['E_Pa'])
            assert np.array_equal(z['free'],np.setdiff1d(np.arange(x['xyz_m'].size),z['fixed']))
            if c=='support':
                assert np.array_equal(np.setdiff1d(z['fixed'],x['fixed']),[int(reg[t]['added_dof0'])])
                assert np.array_equal(x['xyz_m'],z['xyz_m']) and np.array_equal(x['area_m2'],z['area_m2'])
            else:assert np.array_equal(x['free'],z['free'])
            pos=x['xyz_m'][:,0];midx=pos[x['connectivity']].mean(1)-(min(pos)+max(pos))/2
            if c=='section':
                assert np.array_equal(x['xyz_m'],z['xyz_m'])
                assert np.allclose(z['area_m2']/x['area_m2'],np.where(midx< -1e-12,.85,1.15),atol=1.e-14,rtol=0)
            if c=='spacing':
                assert np.array_equal(x['area_m2'],z['area_m2'])
                assert np.array_equal(x['xyz_m'][:,[0,2]],z['xyz_m'][:,[0,2]])
                assert np.allclose(np.diff(z['xyz_m'][:,1]),1.1*np.diff(x['xyz_m'][:,1]),atol=1e-13,rtol=0)
            mass=lambda a:float((a['length_m']*a['area_m2']*a['density_kg_m3']).sum())
            rows.append(dict(tag=t,condition=c,member_mass_rel=mass(z)/mass(x)-1,
                centre_bars=int((abs(midx)<=1e-12).sum()),added_rows=len(z['keys'])-2))
            for i,(phase,k) in enumerate(zip(z['phase'],z['keys'])):
                j=LOADS.index(k)
                if i>=2:
                    assert int(lds[t,c,k]['reload_row0'])==i and phase=='rebuilt'
                    assert rel(z['F'][i],x['F'][j])>1e-10
                else:assert i==j and phase=='fixed'
                for s in SEEDS:
                    a=ids.pop((t,str(s),c,phase,k))
                    ref=baseline[t,str(s),k]
                    assert a['common']==a['valid']==a['original_valid']=='1' and a['new_failure']=='0'
                    errors=[];deltas=[]
                    for q,f in zip('uNR',(1e-12,1e-6,1.)):
                        y1=full(z,z[q][i],q);y0=full(x,y[q][j],q)
                        p1=full(z,v[q+'_'+str(s)][i],q);p0=full(x,p[q+'_'+str(s)][j],q)
                        d=y1-y0;delta=p1-p0
                        e=rel(p1,y1,f);de=rel(delta,d,f);errors.append(e);deltas.append(de)
                        for name,u in [(q,e),('delta_'+q,de),('original_'+q,rel(p0,y0,f)),(q+'_FE_change_rel',norm(d)/max(norm(y0),f))]:
                            worst=max(worst,abs(u-float(a[name])))
                        for name,err,truth in [(q,e,y1),('delta_'+q,de,d)]:
                            assert int(a[name+'_hit2'])==int(norm(truth)>f and err<=.02)
                            assert int(a[name+'_near'])==int(norm(truth)<=f)
                    worst=max(worst,abs(np.mean(errors)-float(a['E'])),abs(np.mean(deltas)-float(a['delta_E'])))
                    assert abs(float(ref['E'])-float(a['original_E']))<1.e-12
    assert not ids and worst<1e-10
    table(HERE/'mass_checks.csv',rows)
    limits=read(HERE/'threshold.csv')
    for a in limits:
        byseed=[]
        for s in SEEDS:
            subset=[r for r in pairs if r['condition']==a['condition'] and r['seed']==str(s) and r['phase']=='fixed']
            assert len(subset)==18
            g=sum(float(r['E']) for r in subset)/sum(float(r['original_E']) for r in subset)-1
            assert abs(g-float(a['deterioration_'+str(s)]))<1.e-12
            byseed.append(g)
        assert abs(np.median(byseed)-float(a['median_seed']))<1.e-12
        assert int(a['eligible_fixed'])==int(np.median(byseed)>.2)
    assert [a['condition'] for a in limits if int(a['eligible_fixed'])]==['support']
    oldfiles=read(HERE/'prior_manifest.csv')
    for a in oldfiles:
        path=R/a['path'] if a['path']!='RESULTS.md' else HERE/'prior_RESULTS.md'
        assert sha(path)==a['sha256'],a['path']
    # The only erratum inside the archived prefix is the rounded best-step M value.
    published=(HERE/'prior_RESULTS.md').read_bytes()
    assert published.count(b'M 18.771%')==1
    assert (R/'RESULTS.md').read_bytes().startswith(published.replace(b'M 18.771%',b'M 18.770%',1))
    print('original release intact',len(oldfiles),'paired',len(pairs),'worst difference',worst)
if __name__=='__main__':validate()
