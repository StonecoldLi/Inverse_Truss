"""04.1 H only. Endpoint & residual audit adapted from 02/reference.py."""
from base04 import *
import forces,reference as ref
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(old.OLD))
import batch02 as batch,states02,produce02
from scipy.spatial.distance import pdist,squareform
from setup02 import B,C
def physical(t):
    root=work(t)
    a=js(root/'accepted.json')
    assert sha(root/'geometry.json.gz')==a['geometry_sha'] and not a['errors']
    r=batch.read(root/'geometry.json.gz')
    seat=next(d for d in js(R/'design.json')['seats'] if d['seat_id']==t)
    assert all(a[k]==v for k,v in seat.items())
    old.records[t]=a;old.ledger[t]=a
    if t not in old.train:old.train.append(t)
    h=batch.fe.build(r,a);x=produce02.nominal_arrays(h)
    x.update(H__A=h['A0'],H__E=h['E0'])
    p=x['xyz_m'];free=x['free'];fixed=x['fixed']
    # Load implementation 1 uses mechanics library. Implementation 2 integrates the grid and clipped triangles in forces.calculate.
    base=states02.all_loads(h)
    raw=np.stack([base[k] for k in B])
    for name,arr in zip(B+C,np.vstack((raw,old.M@raw))):
        x[old.source(name)+'_F']=arr.reshape(-1,3)
    x['H__direct_combo__C06_F']=base['C06'].reshape(-1,3)
    fields,spatial,loc,audits=forces.calculate(t,x)
    assert list(spatial)==keys[38:] and set(fields)==set(keys)
    F=np.array([fields[k].ravel() for k in keys])
    duplicates={}
    for which,A in [('full',F),('free',F[:,free])]:
        n=norm(A,axis=1)
        assert min(n)>1e-6
        dist=squareform(pdist(A))/np.maximum(1,np.maximum.outer(n,n))
        pairs=[keys[i]+'='+keys[j] for i,j in zip(*np.where(np.triu(dist<=1e-8,1)))]
        assert pairs==['D=C01'],(t,pairs)
        duplicates[which+'_alias']='|'.join(pairs)
        sv=np.linalg.svd(A,compute_uv=False)
        duplicates[which+'_rank']=int((sv>1e-10*sv[0]).sum())
        duplicates[which+'_unique']=50-len(pairs)
    D,K,H,LU,k,status=ref.model(t,x)
    # 8 basis, 12 spatial and direct component C06, all in one solve.
    G=np.vstack([F[:8],F[38:],base['C06']])
    U=np.zeros_like(G)
    U[:,free]=LU.solve(G[:,free].T).T
    Y0=dict(u=U[:,free],N=(D@U.T).T*k,R=(K[fixed]@U.T).T-G[:,fixed])
    Y={q:np.vstack((v[:8],old.M@v[:8],v[8:20])) for q,v in Y0.items()}
    prep=[{} for _ in keys]
    for q,floor in ref.floors.items():
        prep[13]['live_direct_'+q]=check(Y[q][13],Y0[q][-1],(t,q),floor=floor)
    U=np.zeros_like(F);U[:,free]=Y['u']
    assert all(np.isfinite(v).all() for v in Y.values())
    # Independent endpoint recovery (axial tension positive).
    i,j=x['connectivity'].T;d=p[j]-p[i];l2=np.sum(d**2,axis=1)
    dis=U.reshape(len(keys),-1,3)
    N=np.sum((dis[:,j]-dis[:,i])*d,axis=2)*(x['E_Pa']*x['area_m2']/l2)
    end=N[:,:,None]*(d/np.sqrt(l2[:,None]))
    internal=np.zeros((len(p),len(keys),3))
    np.add.at(internal,i,-end.transpose(1,0,2));np.add.at(internal,j,end.transpose(1,0,2))
    internal=internal.transpose(1,0,2).reshape(F.shape)
    reaction=internal[:,fixed]-F[:,fixed];balance=(K@U.T).T-F
    fromN=(D.T@Y['N'].T).T-F
    residual=internal-F
    external=F.copy();external[:,fixed]+=Y['R']
    ext=external.reshape(len(keys),-1,3);span=np.ptp(p,axis=0).max()
    if t in samples:
        ids=[keys.index('C06'),keys.index('S300')]
        alt,err=ref.independent(t,x,F[ids],{q:v[ids] for q,v in Y.items()})
        status.update(err,alt_K=ref.snorm(alt-K)/ref.snorm(K))
        assert status['alt_K']<1e-10
    rows=[]
    for h,b in enumerate(keys):
        denom=max(norm(F[h,free]),1e-12);scale=norm(F[h].reshape(-1,3),axis=1).sum()
        err=dict(K_free=norm(balance[h,free])/denom,free_from_N=norm(fromN[h,free])/denom,end_free=norm(residual[h,free])/denom,
            constitutive=rel(Y['N'][h],N[h],1e-6),reaction=rel(Y['R'][h],reaction[h],1),
            K_reaction=rel(balance[h,fixed],Y['R'][h],1),reaction_from_N=rel(fromN[h,fixed],Y['R'][h],1),
            force_balance=norm(ext[h].sum(0))/scale,moment_balance=norm(np.cross(p,ext[h]).sum(0))/(span*scale),**prep[h])
        assert max(err.values())<=1e-10,(t,b,err)
        rows.append(dict(**old.meta(t),key=b,route='basis' if b in B else 'reconstructed' if b in C or b.startswith('CP_') else 'direct',
            free_N=denom,fixed_N=norm(F[h,fixed]),u_m=norm(Y['u'][h]),N_N=norm(Y['N'][h]),R_N=norm(Y['R'][h]),
            max_N_abs=abs(Y['N'][h]-N[h]).max(),max_R_abs=abs(Y['R'][h]-reaction[h]).max(),**err))
    status.update(direct_check='C06',spatial_check="S300",factorizations=1,rhs=len(G))

    status.update(duplicates,attempt=a['attempt'],max_integration=max(z[j] for z in audits for j in ['node_rel','force_scaled','moment_scaled']),
                  min_clearance_m=a['min_clearance_margin_m'],min_angle_deg=a['min_angle_deg'])
    table(root/'equilibrium.csv',rows);table(root/'integration.csv',audits)
    table(root/'locations.csv',[dict(tag=t,key=name,**z) for (_,name),z in loc.items()])
    pack(root/'inputs.npz',**{name:v for name,v in x.items() if not name.startswith('H__')})
    pack(root/'targets.npz',**Y);pack(root/'forces.npz',keys=keys,F=F)
    dump(root/'stability.json',status)
    return t

def gather(ts):
    rows=[js(work(t)/'stability.json') for t in ts]
    fields=['K_free','free_from_N','end_free','constitutive','reaction','K_reaction','reaction_from_N','force_balance','moment_balance','live_direct_u','live_direct_N','live_direct_R']
    eq=[a for t in ts for a in read(work(t)/'equilibrium.csv')]
    assert [(a['tag'],a['key']) for a in eq]==[(t,k) for t in ts for k in keys]
    assert all(a['min_pivot']>0 and a['prior_min_eigen']>0 and a['max_integration']<1e-10 and a['free_unique']==a['full_unique']==49 and a['rhs']==21 for a in rows)
    assert all(max(a['alt_K'],a['alt_R'],a['alt_free'])<1e-10 for a in rows if a['tag'] in samples)
    worst=max(float(a[k]) for a in eq for k in fields if a.get(k))
    assert worst<=1e-10
    return rows,eq,worst

def main(mode):
    assert mode in ('six','check','rest')
    if mode=='check':
        rows,eq,worst=gather(samples)
        cross=read(R/'mapdl.csv')
        assert [(a['tag'],a['key']) for a in cross]==[(t,k) for t in samples for k in ['C06','S300']]
        vals={q:max(float(a[q+'_rel']) for a in cross) for q in ['u','N','R','native']}
        assert max(vals[q] for q in 'uNR')<=1e-6
        dump('six_pass.json',{'pass':True,'pilot':samples,'keys':len(eq),'max_rel':worst,'cross':vals,'mapdl_sha':sha(R/'mapdl.csv'),'plan':sha(R/'design.json')})
        print(worst,vals);return
    if mode=='rest':assert js(R/'six_pass.json')['pass']
    ts=[s['seat_id'] for s in js(R/'design.json')['seats'] if (s['seat_id'] in samples)==(mode=='six')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for t in pool.map(physical,[t for t in ts if not (work(t)/'stability.json').exists()]):print(t,flush=True)
    if mode=='rest':
        ts=[s['seat_id'] for s in js(R/'design.json')['seats']]
        rows,eq,worst=gather(ts)
        table('stability.csv',rows);table('equilibrium.csv',eq)
        table('locations.csv',[a for t in ts for a in read(work(t)/'locations.csv')])
        print(len(ts),len(eq),worst)
if __name__=='__main__':main(sys.argv[1])


