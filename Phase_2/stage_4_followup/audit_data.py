"""Development and training parent separation, physical input, load mapping and FE replay."""
from core import *
def audit():
    tr=view('train');sel=view('select');dev=view('dev')
    src={r['tag']:r for r in read(S/'02/sources.csv')}
    assert not(set(tr.tags)&set(dev.tags)) and set(sel.tags)=={t for t in dev.tags if meta(t)['cohort']=='ID'}
    tags=tr.tags+dev.tags
    assert len({src[t]['parent'] for t in tags})==len({src[t]['geometry'] for t in tags})==160
    slots=read(S/'03/healthy_slots.csv')
    assert len(slots)>=6500
    rows=[]
    for j,t in enumerate(tags):
        lib=tr if t in tr.tags else dev
        x=lib.inputs(t);ids=lib.ids(t);Y=vals(lib.targets(t));p=x['xyz_m'];F=x['F'];fixed=x['fixed'];f=x['free']
        assert np.array_equal(np.sort(np.r_[fixed,f]),np.arange(p.size))
        assert len(np.unique(ids['member_ids']))==len(x['area_m2']) and len(np.unique(ids['node_ids']))==len(p)
        assert np.isfinite(p).all() and np.isfinite(F).all() and min(x['area_m2'])>0 and min(x['E_Pa'])>0
        if lib==tr:
            for i,key in enumerate(lib.keys(t)):
                r=slots[j*50+i];assert (r['tag'],r['key'],r['state'])==(t,key,'H')
                assert r['force_sha']==hashlib.sha256(F[i].tobytes()).hexdigest()
            base=F[:8];C=coeffs()[1];template=F[8:38]
        else:base,C=basic(x);template=F[:30]
        yy,(bf,bc,k,K,lu)=exact(x,return_lu=True)
        er=[relative(u,v) for u,v in zip(yy,Y)];assert max(er)<1e-8
        fu=relative(F[:,f],(bf.T@Y[1].T).T);fr=relative(F[:,fixed]+Y[2],(bc.T@Y[1].T).T)
        ec=relative(C@base,template)
        assert max(fu,fr,ec)<1e-8
        row=dict(tag=t,parent=src[t]['parent'],family=src[t]['family'],scale=src[t]['scale'],split=src[t]['split'],nodes=len(p),
            bars=len(x['E_Pa']),free=len(f),fixed=len(fixed),xmin=p[:,0].min(),xmax=p[:,0].max(),spanX=np.ptp(p[:,0]),spanY=np.ptp(p[:,1]),spanZ=np.ptp(p[:,2]),
            loads=len(F),min_pivot=lu.U.diagonal().min(),force_recombination=ec,free_balance=fu,fixed_balance=fr,
            ue=er[0],Ne=er[1],Re=er[2],key_rank=np.linalg.matrix_rank(template[:,f],tol=norm(template[:,f])*1e-10))
        if lib==dev:
            x1,ids1,keys1,y1=devget(next(r for r in devbook() if r['tag']==t))
            assert list(lib.keys(t))==keys1
            for k0 in GEOM:
                if x[k0].dtype.kind in 'Ui':assert np.array_equal(x[k0],x1[k0])
                else:assert relative(x[k0],x1[k0])<1e-10
            assert all(np.array_equal(ids[k0],ids1[k0]) for k0 in ids)
            row['label_02_07']=max(relative(v,w) for v,w in zip(Y,y1));assert row['label_02_07']<1e-8
        rows.append(row)
    return rows
if __name__=='__main__':
    rows=audit();table(ROOT/'data_audit.csv',rows)
    print('PASS',len(rows),{k:max(v[k] for v in rows) for k in ('free_balance','fixed_balance','ue','Ne','Re','force_recombination')})
    for split in set(q['split'] for q in rows):
        z=[r for r in rows if r['split']==split];print(split,len(z),{k:(min(r[k] for r in z),max(r[k] for r in z)) for k in ('nodes','bars','spanX','spanY')})
