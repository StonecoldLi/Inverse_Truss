"""06.3 one-time input staging; no labels, model evaluation or FE solves."""
from pathlib import Path
import io, sys, hashlib
from time import perf_counter as clock

P = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(P.parent))
from base06 import ST, np, b, norm, js, sha, table, read, dump, templates

OLD = ST.parent / 'stage_2/02'
DEV = OLD / 'learning/dev'
BASIS = ['D','Lr','W+X','W-X','W+Y','W-Y','S_half','S_full']
GRID = [('F1',f'S{i}') for i in range(1,6)] + [('C1','S5'),('C2','S5')]
ATOL, RTOL = 1.e-8, 1.e-12

def align(ids, source):
    """Return the source positions in the order of the target IDs."""
    row = {key:k for k,key in enumerate(source)}
    if len(row)!=len(source) or len(ids)!=len(row) or set(ids)!=set(row):
        raise ValueError('ID mismatch or duplicate')
    return np.array([row[key] for key in ids])

def equal(v,w):
    return np.array_equal(v,w)

def check_force(v,w):
    assert v.shape==w.shape
    err = v-w
    a = float(np.max(abs(err)))
    r = float(norm(err)/max(1.,norm(w)))
    assert a<=ATOL and r<=RTOL, (a,r)
    return a,r

def one(row, cat, C, out):
    tag=row['tag']
    start=clock()
    old=cat[tag]
    assert old['tag']==tag and old['role']=='dev'
    for k in ['parent','family','scale']:
        assert old[k]==row[k]
    state=old['states']['H']
    assert state['mode']=='H' and state['d']==0. and state['members']==[]
    ids=b.dev.ids(tag)
    x=b.dev.inputs(tag, templates+BASIS[2:6])
    F=x.pop('F')
    n,m=len(ids['node_ids']),len(ids['member_ids'])
    assert F.shape==(34,3*n) and np.isfinite(F).all()
    raw=(DEV/tag/'main_x.npz').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==old['inputs_sha']
    fields=list(ids)+list(x)+['H__A','H__E','H__direct_combo__C06_F']
    fields += [f'H__basis__{k}_F' for k in BASIS]
    fields += [f'H__reconstructed_combo__{k}_F' for k in templates]
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        d={k:z[k] for k in fields}
    loaded=clock()
    ni=align(ids['node_ids'],d['node_ids'])
    mi=align(ids['member_ids'],d['member_ids'])
    inv=np.argsort(ni)
    assert equal(d['xyz_m'][ni],x['xyz_m'])
    edges=d['connectivity'][mi]
    assert edges.min()>=0 and edges.max()<n
    assert equal(inv[edges],x['connectivity'])  # preserve endpoint order
    for k in ['length_m','member_role','E_Pa','area_m2']:
        assert equal(d[k][mi],x[k])
    assert equal(d['H__A'][mi],x['area_m2']) and equal(d['H__E'][mi],x['E_Pa'])
    assert equal(np.sort(np.r_[x['fixed'],x['free']]),np.arange(3*n))
    for k in ['fixed','free']:
        q=d[k]
        assert q.min()>=0 and q.max()<3*n
        assert equal(np.sort(3*inv[q//3]+q%3),np.sort(x[k]))
    fixed,free=x['fixed'],x['free']
    oldB=np.stack([d[f'H__basis__{k}_F'] for k in BASIS])
    assert oldB.shape==(8,n,3)
    B=oldB[:,ni].reshape(8,3*n).copy()
    # Retain the five exact 02 inputs. The other three come only from H main_x.
    for j,i in zip((0,2,3,4,5),(0,30,31,32,33)):
        assert equal(B[j],F[i])
        B[j]=F[i]
    for j,key in enumerate(BASIS):
        fx,fy,fz=B[j].reshape(n,3).sum(0)
        if key.startswith('W'):
            h,cross=(fx,fy) if key[-1]=='X' else (fy,fx)
            assert abs(cross)<=ATOL and h*(1 if key[1]=='+' else -1)>0 and fz>0
        else:
            assert max(abs(fx),abs(fy))<=ATOL and fz<0
        source = 'C01' if j==0 else key if 2<=j<=5 else ''
        out['basis_checks'].append(dict(tag=tag,index0=j,key=key,source='02/dev' if source else 'stage_2/H',
            view_key=source,old_H_key=f'H__basis__{key}_F',Fx_N=fx,Fy_N=fy,Fz_N=fz,
            Ff_norm_N=norm(B[j,free]),Fc_norm_N=norm(B[j,fixed]),force_sha=b.digest(B[j]),passed=1))
    combo=C@B
    for j,key in enumerate(templates):
        a,r=check_force(combo[j],F[j])
        f,fr=check_force(combo[j,free],F[j,free])
        c,cr=check_force(combo[j,fixed],F[j,fixed])
        ref=d[f'H__reconstructed_combo__{key}_F'][ni].ravel()
        old_abs,_=check_force(ref,F[j])
        direct=''
        if key=='C06':
            direct,_=check_force(d['H__direct_combo__C06_F'][ni].ravel(),F[j])
        out['combo_checks'].append(dict(tag=tag,key=key,index0=j,max_abs_N=a,rel=r,
            max_abs_free_N=f,rel_free=fr,max_abs_fixed_N=c,rel_fixed=cr,
            Fc_norm_N=norm(F[j,fixed]),old_reconstructed_max_abs_N=old_abs,
            old_direct_C06_max_abs_N=direct,passed=1))
    # Shuffle source nodes and bars separately; detect corrupt IDs and load order.
    for name,target,src,values in [('node_ids',ids['node_ids'],d['node_ids'],oldB.transpose(1,0,2)),
                                    ('member_ids',ids['member_ids'],d['member_ids'],d['connectivity'])]:
        p=np.roll(np.arange(len(src)),1)
        target_values=values[align(target,src)]
        assert equal(values[p][align(target,src[p])],target_values)
        assert not equal(values[p][align(target,src)],target_values)
        bad=src.copy()
        bad[1]=bad[0]
        try:
            align(target,bad)
        except ValueError:
            pass
        else:
            raise AssertionError('duplicate ID accepted')
        out['input_tests'].append(dict(tag=tag,case=name,shuffle_recovered=1,
                                       stale_order_rejected=1,duplicate_rejected=1,passed=1))
    dropped=F[5].copy()
    dropped[fixed]=0.
    for name,wrong in [('wind_X_reversed',C[5]@B[[0,1,3,2,4,5,6,7]]),
                       ('omit_Fc',dropped),('combo_index_shift',F[6])]:
        try:
            check_force(wrong,F[5])
        except AssertionError:
            out['input_tests'].append(dict(tag=tag,case=name,max_abs_N=np.max(abs(wrong-F[5])),
                                           rejected=1,passed=1))
        else:
            raise AssertionError(name)
    checked=clock()
    manifest=dict(tag=tag,parent=row['parent'],family=row['family'],scale=row['scale'],
                  nodes=n,bars=m,fixed=len(fixed),free=len(free),state_id=state['state_id'],
                  node_id_moves=np.count_nonzero(ni!=np.arange(n)),
                  member_id_moves=np.count_nonzero(mi!=np.arange(m)),old_x_sha=old['inputs_sha'],
                  view_x_sha=b.dev._cat[tag]['inputs'],view_ids_sha=b.dev._cat[tag]['ids'],
                  geometry_match=1,ordered_endpoints_match=1,support_match=1,healthy_match=1)
    size=0
    for stem,fields in [('geom',dict(**x,**ids)),('c06',dict(F=F[5:6])),
                        ('all',dict(F=F[:30])),('basis',dict(F=B,C=C))]:
        path=P/'inputs'/tag/(stem+'.npz')
        b.pack(path,**fields)
        manifest[stem+'_sha']=sha(path)
        size+=path.stat().st_size
    end=clock()
    out['input_manifest'].append(manifest)
    out['input_prep'].append(dict(tag=tag,read_verify_ms=(loaded-start)*1000,
        align_check_tests_ms=(checked-loaded)*1000,write_hash_ms=(end-checked)*1000,
        total_ms=(end-start)*1000,old_x_bytes=len(raw),prepared_bytes=size))

def main():
    t=clock()
    rows=read(ST/'04/dev_grid.csv')
    cat=js(DEV/'catalog.json')
    co=read(OLD/'coefficients.csv')
    assert [r['case'] for r in co]==templates and list(co[0])[2:]==BASIS
    C=np.array([[float(r[k]) for k in BASIS] for r in co])
    assert C.shape==(30,8) and equal(C[0],[1,0,0,0,0,0,0,0]) and equal(C[5],[1,.75,.45,0,0,0,0,0])
    chosen=[min((r for r in rows if (r['family'],r['scale'])==g),key=lambda r:r['tag']) for g in GRID]
    tags=[r['tag'] for r in chosen]
    assert tags==[f'dev_{f}_{s}_01' for f,s in GRID] and len({r['parent'] for r in chosen})==7
    setup=(clock()-t)*1000
    out={k:[] for k in ['input_manifest','basis_checks','combo_checks','input_tests','input_prep']}
    for r in chosen:
        one(r,cat,C,out)
    assert list(map(len,out.values()))==[7,56,210,35,7]
    out['input_prep'][0]['shared_setup_ms']=setup
    for name,data in out.items():
        path=P/(name+'.csv')
        if name!='input_prep' or not path.exists():
            table(path,data)
    gate=dict(passed=True,tags=tags,combos=templates,basis=BASIS,C06_index0=5,
        state='H',force_units='N',order='02/dev, xyz per node, including constrained DOFs',
        max_abs_tol_N=ATOL,relative_tol=RTOL,relative_floor_N=1.,
        max_abs_N=max(r['max_abs_N'] for r in out['combo_checks']),
        max_relative=max(r['rel'] for r in out['combo_checks']),
        coefficients_sha=sha(OLD/'coefficients.csv'),counts={k:len(v) for k,v in out.items()},
        csv_sha={k:sha(P/(k+'.csv')) for k in out},
        preparation='First run only. Wall time excludes interpreter/imports and report tables. Shared setup once.')
    dump(P/'inputs_gate.json',gate)
    print(tags,gate['max_abs_N'],gate['max_relative'])

if __name__=='__main__':
    main()

