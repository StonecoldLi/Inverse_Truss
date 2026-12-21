"""Official input builder only. No solve, targets, or parameter fitting."""
from common07 import *
from regions07 import spatial,o
import draw04 as d
import states02,produce02,forces
from view02 import FEATURES,IDS,View
from scipy.spatial.distance import pdist,squareform
def build():
    D=stage('test');assert not (D/'locked.json').exists()
    rs=[];rows=[];dist=[];older=[]
    held=sorted(set(a['seat_id'] for a in o.xhold))
    assert len(held)==9 and len(o.xhold)==36
    train=View('train')
    for m in read(D/'roster.csv')+[dict(seat_id=t) for t in held]:
        t=m['seat_id'];main=t not in held
        role='main' if main else 'seen'
        if main:
            p=D/'geometry'/t;r=js(p/'accepted.json')
            assert sha(p/'geometry.json.gz')==r['geometry_sha']
            o.records[t]=r
            h=d.b.fe.build(d.b.read(p/'geometry.json.gz'),r)
            x=produce02.nominal_arrays(h)
            base=states02.all_loads(h)
            raw=np.stack([base[k] for k in o.B])
            for name,arr in zip(o.B+o.C,np.vstack((raw,o.M@raw))):
                x[o.source(name)+'_F']=arr.reshape(-1,3)
            x['H__direct_combo__C06_F']=base['C06'].reshape(-1,3)
        else:
            r=o.records[t];x=o.geometry(t)
            raw=train.inputs(t,o.B)['F']
        # Rebuild the surface and self-weight from physical data via the earlier independent grid traversal.
        base=dict(zip(o.B+o.C,np.vstack([raw,o.M@raw])))
        fields,mixed,_,checks=forces.calculate(t,x)
        older.extend(checks)
        mapped,rr=spatial(t,x,base,'dev')
        ref,q=spatial(t,x,base,'train')
        for k in o.addtrain:assert rel(ref[k],mixed[k].ravel())<1e-10
        spatial_fields,j=spatial(t,x,base,'test' if main else 'seen')
        if main:
            for w in o.winds:spatial_fields[w]=base[w]
            for k in mapped:assert rel(mapped[k],fields[k].ravel())<1e-10,(t,k)
        else:
            assert all(k.startswith('X_') for k in spatial_fields)
            assert all(rel(ref[k],force)<1e-10 for k,force in zip(o.tr,train.inputs(t)['F']))
        loc={a['key']:{k:a[k] for k in ['x','y','i','j']} for a in j if 'x' in a}
        rows.extend(j+rr+q)
        pack(D/'forces'/(t+'.npz'),base=raw,reference=np.stack(list(base.values())[:8]+[ref[k] for k in o.addtrain]),
                   mapped_dev=np.stack(list(mapped.values())))
        dump(D/'forces'/(t+'.json'),loc)
        keys=list(spatial_fields);F=np.stack(list(spatial_fields.values()))
        for which,H in [('full',F),('free',F[:,x['free']])]:
            n=norm(H,axis=1);assert min(n)>1e-6
            v=squareform(pdist(H))/np.maximum.outer(n,n);np.fill_diagonal(v,np.inf)
            if main:assert v[:30,:30].min()>1e-8
            for k,row in zip(keys,v):
                dist.append(dict(tag=t,key=k,space=which,nearest=keys[row.argmin()],distance=row.min(),
                    duplicates=' '.join(keys[j] for j in np.flatnonzero(row<=1e-8))))
        inp={k:x[k] for k in FEATURES if k!='F'};inp['F']=F
        ids={k:x[k] for k in IDS}
        meta=dict(role=role,grid_class=m.get('grid_class','shared_train'),**{k:r[k] for k in ('parent','family','scale','m','n','bars')})
        rs.append(register('test',t,inp,ids,keys,meta))
        if len(rs)%10==0:print(len(rs),t,flush=True)
    assert len(rs)==69 and sum(a['nkeys'] for a in rs)==3276
    table(D/'inputs.csv',rs);table(D/'integration.csv',rows);table(D/'basis_audit.csv',older);table(D/'duplicates.csv',dist)
if __name__=='__main__':build()
