"""Healthy SI truss. One SPD check and shared factor per graph, independent endpoint audit."""
from setup02 import *
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.sparse.linalg import norm as snorm
from forces import grid

floors=dict(u=1e-12,N=1e-6,R=1.)
def model(t,x):
    grid(t,x)
    xyz=x['xyz_m'];links=x['connectivity'];i,j=links.T
    assert len(np.unique(np.sort(links,axis=1),axis=0))==len(i)==int(records[t]['bars'])
    assert len(np.unique(xyz,axis=0))==len(xyz)
    vec=xyz[j]-xyz[i];L=norm(vec,axis=1)
    assert min(L)>0 and np.max(abs(x['length_m']-L))<1e-12
    for q,k in [('E','E_Pa'),('A','area_m2')]:assert np.array_equal(x[k],x['H__'+q]) and min(x[k])>0
    a=vec/L[:,None];st=x['E_Pa']*x['area_m2']/L
    dofs=(links[:,:,None]*3+np.arange(3)).reshape(-1,6)
    D=coo_matrix((np.c_[-a,a].ravel(),(np.repeat(np.arange(len(i)),6),dofs.ravel())),shape=(len(i),xyz.size)).tocsr()
    K=(D.T@D.multiply(st[:,None])).tocsc()
    free=x['free'];fixed=x['fixed']
    H=K[free][:,free].tocsc();relative=snorm(H-H.T)/snorm(H)
    assert relative<1e-12
    LU=splu(H,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
    piv=LU.U.diagonal()
    assert np.array_equal(LU.perm_r,LU.perm_c) and min(piv)>0 and float(ledger[t]['lambda_min_n_per_m'])>0
    return D,K,H,LU,st,dict(**meta(t),bars=len(i),nodes=len(xyz),n_free=len(free),n_fixed=len(fixed),
        min_length=min(L),symmetry=relative,min_pivot=min(piv),positive_pivots=len(piv),
        prior_min_eigen=ledger[t]['lambda_min_n_per_m'],prior_kappa=ledger[t]['kappa'])

def independent(t,x,F,Y):
    # Assemble 3x3 element blocks from physical coordinates, no incidence matrix or LU.
    p=x['xyz_m'];i,j=x['connectivity'].T;rows=[];cols=[];vals=[]
    for h,(a,b) in enumerate(zip(i,j)):
        v=p[b]-p[a]
        block=np.outer(v,v)*(x['area_m2'][h]*x['E_Pa'][h]/(v@v)**1.5)
        ids=3*np.array([a,b])[:,None]+np.arange(3)
        rows.append(np.repeat(ids,6));cols.append(np.tile(ids.ravel(),6))
        vals.append(np.kron([[1.,-1.],[-1.,1.]],block).ravel())
    K=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(p.size,)*2).tocsr()
    U=np.zeros_like(F);U[:,x['free']]=Y['u']
    res=(K@U.T).T-F
    errs=dict(alt_free=rel(res[:,x['free']],np.zeros_like(Y['u']),norm(F[:,x['free']])),
              alt_R=rel(res[:,x['fixed']],Y['R'],1.))
    assert max(errs.values())<1e-10,(t,errs)
    return K,errs

def run(t):
    root=Path('work')/t
    assert (OUT/root/'projection.csv').is_file()
    data=unpack(root/'forces.npz');keys=list(data['keys']);F=data['F']
    x=geometry(t);old=oldtargets(t);p=x['xyz_m'];free=x['free'];fixed=x['fixed']
    D,K,H,LU,k,status=model(t,x)
    def previous(k):return {q:old[k+'_'+q] for q in floors}
    archive={b:previous(source(b)) for b in B+C}
    direct=previous('H__direct_combo__C06')
    recomputed={q:M@np.stack([archive[b][q] for b in B]) for q in floors}
    fresh=[b for b in keys if b not in archive and not b.startswith('CP_')]
    # Fresh single spatial loads plus the C06 check, one multi-RHS solve.
    ids=[keys.index(b) for b in ['C06']+fresh]
    G=F[ids];U=np.zeros_like(G)
    U[:,free]=LU.solve(G[:,free].T).T
    Y0=dict(u=U[:,free],N=(D@U.T).T*k,R=(K[fixed]@U.T).T-G[:,fixed])
    Y={q:[] for q in floors};prep=[]
    for b in keys:
        audit={}
        for q,floor in floors.items():
            if b in archive:
                y=archive[b][q]
                if b in C:audit['combo_'+q]=check(y,recomputed[q][C.index(b)],(t,b,q),floor=floor)
                if b=='C06':
                    audit['prior_direct_'+q]=check(y,direct[q],(t,b,'prior',q),floor=floor)
                    audit['live_direct_'+q]=check(y,Y0[q][0],(t,b,'direct',q),floor=floor)
            elif b.startswith('CP_'):
                y=archive['D'][q]+dv[b]['coef']*archive[dv[b]['wind']][q]
            else:y=Y0[q][fresh.index(b)+1]
            Y[q].append(y)
        prep.append(audit)
    Y={q:np.stack(v) for q,v in Y.items()};U=np.zeros_like(F);U[:,free]=Y['u']
    assert all(np.isfinite(v).all() for v in Y.values())
    # Independent endpoint recovery (axial tension positive).
    i,j=x['connectivity'].T;d=p[j]-p[i];l2=np.sum(d**2,axis=1)
    dis=U.reshape(len(keys),-1,3)
    N=np.sum((dis[:,j]-dis[:,i])*d,axis=2)*(x['E_Pa']*x['area_m2']/l2)
    end=N[:,:,None]*(d/np.sqrt(l2[:,None]))
    internal=np.zeros((len(p),len(keys),3))
    np.add.at(internal,i,-end.transpose(1,0,2));np.add.at(internal,j,end.transpose(1,0,2))
    internal=internal.transpose(1,0,2).reshape(F.shape)
    R=internal[:,fixed]-F[:,fixed];balance=(K@U.T).T-F
    fromN=(D.T@Y['N'].T).T-F
    residual=internal-F
    external=F.copy();external[:,fixed]+=Y['R']
    ext=external.reshape(len(keys),-1,3);span=np.ptp(p,axis=0).max()
    if t in pilot or t in cross:
        ids=[keys.index('C06'),keys.index(fresh[0])]
        alt,err=independent(t,x,F[ids],{q:v[ids] for q,v in Y.items()})
        status.update(err,alt_K=snorm(alt-K)/snorm(K))
        assert status['alt_K']<1e-10
    rows=[]
    for h,b in enumerate(keys):
        denom=max(norm(F[h,free]),1e-12);scale=norm(F[h].reshape(-1,3),axis=1).sum()
        err=dict(K_free=norm(balance[h,free])/denom,free_from_N=norm(fromN[h,free])/denom,end_free=norm(residual[h,free])/denom,
            constitutive=rel(Y['N'][h],N[h],1e-6),reaction=rel(Y['R'][h],R[h],1),
            K_reaction=rel(balance[h,fixed],Y['R'][h],1),reaction_from_N=rel(fromN[h,fixed],Y['R'][h],1),
            force_balance=norm(ext[h].sum(0))/scale,moment_balance=norm(np.cross(p,ext[h]).sum(0))/(span*scale),**prep[h])
        assert max(err.values())<=1e-10,(t,b,err)
        rows.append(dict(**meta(t),key=b,route='basis' if b in B else 'reconstructed' if b in C or b.startswith('CP_') else 'direct',
            free_N=denom,fixed_N=norm(F[h,fixed]),u_m=norm(Y['u'][h]),N_N=norm(Y['N'][h]),R_N=norm(Y['R'][h]),
            max_N_abs=abs(Y['N'][h]-N[h]).max(),max_R_abs=abs(Y['R'][h]-R[h]).max(),**err))
    status.update(direct_check='C06',spatial_check=fresh[0],factorizations=1,rhs=len(G))
    table(root/'equilibrium.csv',rows);dump(root/'stability.json',status)
    store(root/'targets.npz',**Y)

if __name__=='__main__':
    for i,t in enumerate(pilot if sys.argv[1]=='pilot' else order[len(pilot):]):
        run(t)
        if i%10==0:print(i,t,flush=True)

