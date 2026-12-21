"""04.3. Healthy 3-D pin-jointed axial bars in SI. One factorization per solve batch, shared by its load cases. Fixed and rebuilt loads use separate batches."""
import numpy as np
from numpy.linalg import norm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh, splu, norm as sparse_norm

TOL = 1.e-10


def _require(value, detail):
    if not value:
        raise ValueError(detail)


def _factor(Kff):
    """02.3 symmetric permutation and positive pivots, plus live spectral verification."""
    n = Kff.shape[0]
    symmetry = float(sparse_norm(Kff-Kff.T) / sparse_norm(Kff))
    _require(symmetry < 1.e-12, ('Kff symmetry', symmetry))
    lu = splu(Kff, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
              options={'SymmetricMode': True, 'Equil': False})
    pivot = lu.U.diagonal()
    _require(np.array_equal(lu.perm_r, lu.perm_c) and np.all(pivot > 0),
             ('Kff factorization', pivot.min()))
    # In the symmetric ordering, U should equal diag(pivot) L^T.
    ldl = float(sparse_norm(lu.U-lu.L.T.multiply(pivot[:, None]))/sparse_norm(lu.U))
    _require(ldl < TOL, ('LDL transpose relation', ldl))
    if n <= 2:
        spectrum, vectors = np.linalg.eigh(Kff.toarray())
        low, high, vec = spectrum[0], spectrum[-1], vectors[:, 0]
    else:
        # Reuse the very same LU for shift-invert instead of refactoring Kff.
        inv = LinearOperator((n,n), matvec=lu.solve, dtype=np.float64)
        v = np.random.default_rng(4303).normal(size=n)
        values, vectors = eigsh(Kff, k=1, sigma=0., which='LM', OPinv=inv, v0=v, tol=1.e-12)
        low, vec = values[0], vectors[:, 0]
        high = eigsh(Kff, k=1, which='LA', v0=v, tol=1.e-11, return_eigenvectors=False)[0]
    _require(0 < low <= high and np.isfinite(high), ('Kff spectrum', low, high))
    residual = float(norm(Kff @ vec - low*vec) / (high*norm(vec)))
    _require(residual < TOL, ('eigenpair backward error', residual))
    return lu, dict(spd=1, symmetry=symmetry, min_pivot=float(pivot.min()), positive_pivots=n,
                    ldl_relative=ldl, min_eigen=float(low), max_eigen=float(high),
                    kappa=float(high/low), eigen_backward=residual, factorizations=1)


def _reverse_blocks(xyz, links, EA):
    """Independently form four signed 3x3 blocks per bar with reversed ends."""
    a,b = links[:,1],links[:,0]
    d = xyz[b]-xyz[a]
    l2 = np.einsum('ij,ij->i',d,d)
    block = d[:,:,None]*d[:,None,:]*(EA/l2**1.5)[:,None,None]
    idx = 3*np.column_stack((a,b))[:,:,None]+np.arange(3)
    rows = np.repeat(idx.reshape(-1,6),6,axis=1)
    cols = np.tile(idx.reshape(-1,6),(1,6))
    pair = np.concatenate((block,-block),axis=2)
    data = np.concatenate((pair,-pair),axis=1)
    return coo_matrix((data.ravel(),(rows.ravel(),cols.ravel())),shape=(xyz.size,)*2).tocsr()


def solve(x,F):
    """Return (u_free, tension-positive N, R_fixed) as Y, stability and per-load checks.

    x uses the 02 view convention. F is an nload by 3*nnode complete external
    force matrix, including restrained components. Preserve x's order throughout.
    The restraint displacement is zero. No graph or load is generated here.
    """
    xyz, E, A, lengths = (np.asarray(x[k],dtype=np.float64)
                          for k in ('xyz_m','E_Pa','area_m2','length_m'))
    bars, free, fixed = (np.asarray(x[k]) for k in ('connectivity','free','fixed'))
    F = np.asarray(F,dtype=np.float64)
    _require(xyz.ndim==2 and xyz.shape[1]==3 and F.ndim==2 and F.shape[1]==xyz.size and len(F)>0,
             'expected xyz (nodes,3) and F (loads,3*nodes)')
    _require(all(np.isfinite(a).all() for a in (xyz,E,A,lengths,F)), 'nonfinite inputs')
    _require(all(a.dtype.kind in 'iu' for a in (bars,free,fixed)), 'integer connectivity and dofs')
    _require(free.ndim==fixed.ndim==1 and len(free)>0 and len(fixed)>0 and
             np.array_equal(np.sort(np.r_[free,fixed]), np.arange(xyz.size)), 'free/fixed partition')
    _require(bars.ndim==2 and bars.shape[1]==2 and len(bars)>0 and bars.min()>=0 and
             bars.max()<len(xyz), 'invalid connectivity')
    _require(len(np.unique(np.sort(bars,axis=1),axis=0))==len(bars) and
             len(np.unique(xyz,axis=0))==len(xyz),'duplicate bars or nodes')
    _require(E.shape==A.shape==lengths.shape==(len(bars),) and (A>0).all() and (E>0).all(),
             'positive Young moduli and areas required per bar')
    i,j = bars.T
    d = xyz[j]-xyz[i]
    L = norm(d,axis=1)
    _require((L>0).all() and np.max(abs(L-lengths))<1.e-12, 'stale or invalid lengths')
    axis = d/L[:,None]
    EA = E*A
    k = EA/L
    dofs = 3*bars[:,:,None]+np.arange(3)
    B = coo_matrix((np.c_[-axis,axis].ravel(),(np.repeat(np.arange(len(bars)),6),dofs.ravel())),
                   shape=(len(bars),xyz.size)).tocsr()
    K = (B.T @ B.multiply(k[:,None])).tocsc()
    alt = _reverse_blocks(xyz,bars,EA)
    alt_K = float(sparse_norm(K-alt)/sparse_norm(K))
    _require(alt_K<TOL, ('reversed 3x3 blocks',alt_K))
    lu, stability = _factor(K[free][:,free].tocsc())
    stability.update(nodes=len(xyz), bars=len(bars), n_free=len(free), n_fixed=len(fixed),
                     min_length=float(L.min()), alt_K=alt_K, rhs=len(F))
    U = np.zeros_like(F)
    U[:,free] = lu.solve(F[:,free].T).T
    residual = (K @ U.T).T-F
    Y = dict(u=U[:,free], N=(B @ U.T).T*k, R=residual[:,fixed])
    _require(all(np.isfinite(v).all() for v in Y.values()),'nonfinite response')

    # Reverse endpoints again, recover extension and internal force without B, K or k.
    direction = xyz[i]-xyz[j]
    squared = np.sum(direction**2,axis=1)
    disp = U.reshape(len(F),-1,3)
    N = np.sum((disp[:,i]-disp[:,j])*direction,axis=2)*(EA/squared)
    end = N[:,:,None]*(direction/np.sqrt(squared[:,None]))
    internal = np.zeros((len(xyz),len(F),3))
    np.add.at(internal,j,-end.transpose(1,0,2))
    np.add.at(internal,i, end.transpose(1,0,2))
    endpoint = internal.transpose(1,0,2).reshape(F.shape)-F
    recovered = (B.T @ Y['N'].T).T-F
    alternate = (alt @ U.T).T-F
    ext = F.copy()
    ext[:,fixed] += Y['R']
    ext = ext.reshape(len(F),-1,3)
    span = np.ptp(xyz,axis=0).max()
    checks = []
    for m in range(len(F)):
        denom = max(norm(F[m,free]),1.e-12)
        scale = max(norm(F[m].reshape(-1,3),axis=1).sum(),1.e-12)
        R = Y['R'][m]
        rscale = max(norm(R),1.)
        err = dict(K_free=norm(residual[m,free])/denom,
                   free_from_N=norm(recovered[m,free])/denom,
                   end_free=norm(endpoint[m,free])/denom,
                   constitutive=norm(N[m]-Y['N'][m])/max(norm(N[m]),1.e-6),
                   reaction=norm(endpoint[m,fixed]-R)/max(norm(endpoint[m,fixed]),1.),
                   K_reaction=norm((K[fixed]@U[m])-F[m,fixed]-R)/rscale,
                   reaction_from_N=norm(recovered[m,fixed]-R)/rscale,
                   force_balance=norm(ext[m].sum(0))/scale,
                   moment_balance=norm(np.cross(xyz,ext[m]).sum(0))/(span*scale),
                   alt_free=norm(alternate[m,free])/denom,
                   alt_R=norm(alternate[m,fixed]-R)/rscale)
        _require(all(0<=v<=TOL for v in err.values()), ('load row',m,err))
        checks.append({k:float(v) for k,v in err.items()})
    return Y, stability, checks
