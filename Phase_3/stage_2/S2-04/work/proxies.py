"""Two frozen, single-member Z response differences, in mm at the original p sites.

The operation graph below is analytic in d on [0,.8]. The single complex-step
evaluation returns both the real response and the current column of its Jacobian.
No complex-step perturbation goes through real-only code of the old reader.
"""
import numpy as np
from scipy import sparse
from types import SimpleNamespace


# Powers of (alpha,beta) in the edge correction. beta occurs at least once.
TERMS = [(a,b) for b in range(1,5) for a in range(5-b)]
IA, IB = np.asarray(TERMS).T
EXP = np.repeat(np.asarray([0., .5, 1., -.5]), 4)
DEG = np.arange(5)


def _bank(frozen, out, E, diag, U, ends, y, zsl):
    """Return coefficients of V (D+alpha E)^4 y and store the exact correction.

    For rod i the propagator is A+beta U_i where A = D + alpha E,
    U_i acts only at the two endpoints and V picks observed components.
    Write S_t = beta U_i (A+beta U_i)^t y.  Then the correction to A^4 y
    is sum_{t=0..3} A^(3-t) S_t.  Before each insertion we need powers
    of A through degree two restricted to the 8 x 8 endpoint block.
    Coefficients are computed algebraically, without a grid in d.
    """
    m = len(ends)
    ds = diag[ends]
    e = frozen.block_values(E, ends)
    ee = frozen.block_values((E @ E).tocsr(), ends)
    I = np.eye(8)
    blocks = [[I], [I * ds[:,:,None], e],
              [I * (ds**2)[:,:,None], e*(ds[:,:,None] + ds[:,None,:]), ee]]
    global_poly = [y]
    insertions = []
    for t in range(4):
        v = {(a,0): term[ends] for a,term in enumerate(global_poly)}
        for u,src in enumerate(insertions):
            for j,Q in enumerate(blocks[t-1-u]):
                for (a,b),term in src.items():
                    k = (a+j,b)
                    v[k] = v.get(k,0.) + Q @ term
        insertions.append({(a,b+1): U @ term for (a,b),term in v.items()})
        global_poly = frozen.nextpoly(global_poly,E,diag)
    # Project from each endpoint block to the selected Z stations.
    cols = ends.ravel()
    powers = [sparse.eye(len(diag),format="csr")[zsl]]
    for j in range(4):
        src = insertions[3-j]
        vals = np.stack(list(src.values()),axis=2).reshape(m*8,-1)
        for a,Q in enumerate(powers):
            coo = Q[:,cols].tocoo()
            if not coo.nnz:
                continue
            pairs, inv = np.unique(coo.row*m + coo.col//8,return_inverse=True)
            ip,im = divmod(pairs,m)
            op = sparse.csr_matrix((coo.data,(inv,coo.col)),shape=(len(ip),8*m))
            add = (op @ vals).reshape(len(ip),len(src),2)
            for k,(r,b) in enumerate(src):
                out[im,TERMS.index((a+r,b)),ip] += add[:,k]
        if j != 3:
            powers = frozen.nextpoly(powers,E,diag,reverse=True)
    return np.stack([v[zsl] for v in global_poly])


def _coefficients(frozen, x, force, k):
    """B11-S local branch, same four directional banks in each exponent group."""
    xyz = x["xyz_m"]
    n = len(xyz)
    i,j = x["connectivity"].T
    m = len(i)
    p = len(x["pick"])
    zsl = x["pick"]*4+2
    direction = (xyz[j]-xyz[i])/x["length_m"][:,None]
    ee = direction[:,:,None]*direction[:,None,:]
    support = np.zeros(3*n)
    support[x["fixed"]] = 1
    support = support.reshape(n,3)
    a,b,z = (2*(xyz-xyz.min(0))/np.maximum(np.ptp(xyz,axis=0),1e-9)-1).T
    top = np.zeros(n)
    top[np.unique(x["connectivity"][x["member_role"]=="upper_chord"])] = 1
    degree = np.bincount(np.r_[i,j],minlength=n)
    dg = np.sqrt(degree[i]*degree[j])
    ends = np.column_stack([4*i[:,None]+np.arange(4),4*j[:,None]+np.arange(4)])
    ii = 4*np.r_[j,i][:,None]+np.arange(4)
    jj = 4*np.r_[i,j][:,None]+np.arange(4)
    keys = (np.repeat(ii,4,axis=1).ravel(),np.tile(jj,(1,4)).ravel())
    constant = np.zeros((16,5,p,2))
    correction = np.zeros((m,12,len(TERMS),p,2))
    for c,ex in enumerate(EXP):
        g,mode = divmod(c,4)
        axis = [2,0,1,2][g]
        factor = (1+(.0,.25,-.25,.35)[mode]*z+.12*(a*a+b*b-1)*g/3+.15*(top-.5)*g)
        y = np.empty((n,4,2))
        y[:,:3] = (force * factor[None,:,None]).transpose(1,2,0)
        y[:,3] = force[:,:,axis].T * factor[:,None]
        y = y.reshape(-1,2)
        w = (k/k.mean())**ex/dg
        block = np.empty((m,4,4))
        block[:,:3,:3] = ((1.,.2,.45,-.1)[mode]*np.eye(3)+(0.,1.7,-1.2,2.)[mode]*ee)
        block[:,3,3] = (.65,.85,-.6,.55)[mode]
        block[:,3,:3] = direction*(.1+.15*g)
        block[:,:3,3] = direction*(.15+.14*mode)
        block *= w[:,None,None]
        rev = block.copy()
        rev[:,3,:3] *= -1
        rev[:,:3,3] *= -1
        diag = np.ones((n,4))*(1.,.6,-.35,.25)[mode]
        diag[:,:3] *= (1-.4*support)
        diag[:,3] += .08*z
        diag = diag.ravel()*.68
        E = sparse.coo_matrix((np.concatenate((block,rev)).ravel()*.68,keys),
                              shape=(4*n,4*n)).tocsr()
        E.eliminate_zeros()
        if ex == 0:
            for _ in range(4):
                y = E @ y + diag[:,None]*y
            constant[c,0] = y[zsl]
        else:
            U = np.zeros((m,8,8))
            U[:,:4,4:] = rev*.68
            U[:,4:,:4] = block*.68
            constant[c] = _bank(frozen,correction[:,c-4],E,diag,U,ends,y,zsl)
    side = (1+.25*z[x["pick"]])*(4/k.mean())
    return constant, correction, side


def setup(x, frozen, ops_path, model_path, w0_path, w1_path):
    """Read just the frozen historical arrays and pure prediction functions."""
    o = frozen.compiled(ops_path,"need state geom block graph code encode")
    model = frozen.compiled(model_path,"graph gate features prediction",o=o,K=16,H=4)
    with np.load(w0_path,allow_pickle=False) as a:
        w0 = [a["w%d"%i][99].copy() for i in range(5)]
    with np.load(w1_path,allow_pickle=False) as a:
        w1 = [a["w%d"%i][199].copy() for i in range(9)]
    x = dict(x,H__A=x["area_m2"],H__E=x["E_Pa"])
    xyz = x["xyz_m"]
    i,j = x["connectivity"].T
    n,m = len(xyz),len(i)
    pick = x["pick"]
    F = np.ascontiguousarray(x["force"].reshape(2,3*n),dtype=np.float64)
    EA = x["E_Pa"]*x["area_m2"]
    k = EA/x["length_m"]
    g = o.graph(x,k,heads=False)
    sl = np.searchsorted(x["free"],3*pick+2)
    assert np.array_equal(x["free"][sl],3*pick+2)
    U = g["U"][sl]
    z = o.code(g,F)
    force = np.zeros_like(F)
    force[:,x["free"]] = F[:,x["free"]]
    force = force.reshape(2,n,3)

    # 0a-P. The original damage input changes pool messages, four moments
    # of the gate and the endpoint strengths, while graph coordinates stay fixed.
    a,b = g["pool"][:,1:3].T * (2000*n)
    da,db = (a[i]+a[j])/2,(b[i]+b[j])/2
    dp = xyz[j]-xyz[i]
    e = dp/np.linalg.norm(dp,axis=1)[:,None]
    moments = np.column_stack((da,db,da*db,e[:,2]**2))
    att = g["pool"][:,6:10]
    deg = np.bincount(np.r_[i,j],minlength=n)
    dc = -((att[j]/deg[i,None])[:,None,:,None]*force[:,i].transpose(1,0,2)[:,:,None,:]+
           (att[i]/deg[j,None])[:,None,:,None]*force[:,j].transpose(1,0,2)[:,:,None,:]).reshape(m,2,12)
    anchor = ((pick[None]==i[:,None]) | (pick[None]==j[:,None]))
    h0,t0,u0 = z @ w0[0],g["g"] @ w0[1],w0[2] @ U.T
    dh,dt = dc @ w0[0][-12:],.02*moments @ w0[1][-4:]
    def first(ix,d):
        h = (h0+d[:,None,None]*dh[ix])*(1+np.tanh(t0+d[:,None]*dt[ix]))[:,None,:]
        return (h @ u0).transpose(0,2,1)*(1+.025*d[:,None]*anchor[ix])[:,:,None]

    # B11-S. Equivalent-area input updates the global mean EA, bank gates,
    # stiffness normalization and *both* directed blocks of the damaged rod.
    h1,t1,u1 = z @ w1[0],g["g"] @ w1[1],w1[2] @ U.T
    gate0 = g["g"] @ w1[5]
    share_e,share_k = EA/EA.sum(),k/k.sum()
    constant,correction,side = _coefficients(frozen,x,force,k)
    def second(ix,d):
        change = -d*share_e[ix]
        shift = change[:,None]*(EA.mean()/6.e8)
        h = h1*(1+np.tanh(t1+shift*w1[1][8]))[:,None,:]
        global_y = (h @ u1).transpose(0,2,1)/(1+change)[:,None,None]
        gates = 1+.5*np.tanh(gate0+shift*w1[5][8])
        mix = gates.reshape(len(ix),4,16).prod(axis=1)*w1[6]
        inv = 1/(1-d*share_k[ix])
        alpha = inv[:,None]**EXP
        beta = alpha*((1-d[:,None])**EXP-1)
        base = mix[:,:,None]*alpha[:,:,None]**DEG
        local = np.einsum("nca,caij->nij",base,constant)
        terms = mix[:,4:,None]*alpha[:,4:,None]**IA*beta[:,4:,None]**IB
        local += np.einsum("nca,ncaij->nij",terms,correction[ix])
        return global_y + local*side[None,:,None]*inv[:,None,None]

    functions = {"0a-P":first,"B11-S":second}
    nominal = {name:fn(np.array([0]),np.array([0.]))[0] for name,fn in functions.items()}
    reference = frozen.reference(x,F,w0,w1,o,model)
    healthy = reference(0,0.)
    def ref(i,d):
        return reference(i,d)-healthy
    def evaluate(name,ix,d):
        ix,d = np.asarray(ix,dtype=np.int64),np.asarray(d,dtype=float)
        if ix.ndim!=1 or ix.shape!=d.shape or np.any((ix<0)|(ix>=m)):
            raise ValueError("single-member index vector")
        if not np.all((0.<=d)&(d<=.8)):
            raise ValueError("d outside [0,.8]")
        h = 1.e-24
        y = functions[name](ix,d+1j*h)
        return 1000*(y.real-nominal[name]),(1000/h)*y.imag
    return SimpleNamespace(eval=evaluate,ref=ref)
