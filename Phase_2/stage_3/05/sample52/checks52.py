"""Independent ID, static equilibrium, signed end forces and renumbering checks."""
import numpy as np
from numpy.linalg import norm
from fe43 import solve
from geometry52 import finish

FLOORS = {'u':1e-12,'N':1e-6,'R':1.}


def rel(a,b,floor):
    return norm(a-b)/max(norm(b),floor)


def common(x,y):
    ids = {j:i for i,j in enumerate(y['node_ids'])}
    node = np.array([ids[j] for j in x['node_ids']])
    dof = (3*node[:,None]+np.arange(3)).ravel()
    assert len(node)==len(ids) and np.array_equal(x['xyz_m'],y['xyz_m'][node])
    for z in (x,y):
        assert np.array_equal(np.flatnonzero(z['mask']),z['fixed'])
        assert np.array_equal(np.flatnonzero(~z['mask']),z['free'])
    assert np.array_equal(x['mask'],y['mask'][node])
    assert np.array_equal(x['parts_N'],y['parts_N'][:5,dof])
    assert np.array_equal(x['keys'],y['keys'][:5]) and np.array_equal(x['F'],y['F'][:5,dof])
    # Member numbers in T are local slots. A changed brace has different endpoint IDs.
    def lookup(z):
        return {tuple(sorted(pair)):h for h,pair in enumerate(z['end_ids'])}
    a,b = lookup(x),lookup(y)
    matches = sorted(a.keys() & b.keys())
    ii,jj = [np.array([d[k] for k in matches]) for d in (a,b)]
    for q in ('member_role','E_Pa','area_m2','density_kg_m3','length_m'):
        assert np.array_equal(x[q][ii],y[q][jj]),q
    return node,ii,jj


def full(x,q,values):
    z = np.zeros_like(x['F'])
    z[:,x['free' if q=='u' else 'fixed']] = values
    return z.reshape(len(z),-1,3)


def renumber(x):
    # Change both numbering systems, permute rows and reverse every member.
    n,m = len(x['node_ids']),len(x['member_ids'])
    a = np.roll(np.arange(n),1)
    b = np.arange(m)[::-1]
    new_node = 10000+np.argsort(a)*3
    new_bar = 20000+np.argsort(b)*5
    y = {k:x[k][b] for k in ('E_Pa','area_m2','density_kg_m3','member_role')}
    y.update(node_ids=new_node[a],member_ids=new_bar[b],xyz_m=x['xyz_m'][a],mask=x['mask'][a],
             F=x['F'].reshape(len(x['F']),n,3)[:,a].reshape(-1,n*3))
    ids = {old:new for old,new in zip(x['node_ids'],new_node)}
    rows = {k:i for i,k in enumerate(y['node_ids'])}
    y['connectivity'] = np.array([[rows[ids[i]],rows[ids[j]]] for i,j in x['end_ids'][b,::-1]])
    finish(y)
    inv = {k:i for i,k in enumerate(y['member_ids'])}
    ia = np.array([rows[k] for k in new_node])
    ib = np.array([inv[k] for k in new_bar])
    assert np.array_equal(x['mask'],y['mask'][ia]) and np.array_equal(x['xyz_m'],y['xyz_m'][ia])
    assert np.array_equal(x['F'].reshape(-1,n,3),y['F'].reshape(-1,n,3)[:,ia])
    assert np.array_equal(x['area_m2'],y['area_m2'][ib]) and np.array_equal(x['direction'],-y['direction'][ib])
    return y,ia,ib


def check(case,x):
    Y,s,checks = solve(x,x['F'])
    y,a,b = renumber(x)
    P,t,alt = solve(y,y['F'])
    for status in (s,t):
        assert status['factorizations']==1 and status['rhs']==len(x['keys'])
        assert status['kappa']<=1e8 and status['min_eigen']>1e-10*status['max_eigen']
    u = full(x,'u',Y['u'])
    v = full(y,'u',P['u'])[:,a]
    r = full(x,'R',Y['R'])
    rr = full(y,'R',P['R'])[:,a]
    i,j = x['connectivity'].T
    elong = ((u[:,j]-u[:,i])*x['direction']).sum(2)
    axial = elong*x['E_Pa']*x['area_m2']/x['length_m']
    end = axial[:,:,None]*x['direction']
    internal = np.zeros_like(u)
    for k in range(len(u)):
        np.add.at(internal[k],i,-end[k])
        np.add.at(internal[k],j,end[k])
    net = internal.reshape(x['F'].shape)-x['F']
    results,inv = [],[]
    for h,key in enumerate(x['keys']):
        N = Y['N'][h]
        alpha = net[h,x['fixed']]
        err = dict(u_rel=rel(v[h],u[h],1e-12),N_rel=rel(P['N'][h,b],N,1e-6),R_rel=rel(rr[h],r[h],1.))
        assert max(err.values())<=1e-10,(case,key,err)
        inv.append(dict(case=case,key=key,dofs=x['xyz_m'].size,bars=len(i),**err,
                        reverse_check=max(alt[h].values()),reverse_kappa=t['kappa']))
        checks[h].update(signed_N=rel(axial[h],N,1e-6),signed_R=rel(alpha,Y['R'][h],1.),
                         end_balance=norm(net[h,x['free']])/max(norm(x['F'][h,x['free']]),1e-12))
        assert max(checks[h].values())<=1e-10
        peak = np.argmax(abs(u[h,:,2]))
        results.append(dict(case=case,key=key,ok=1,bars=len(i),max_check=max(checks[h].values()),
            **checks[h],N_abs_N=abs(N-axial[h]).max(),R_abs_N=abs(alpha-Y['R'][h]).max(),
            R_norm_N=norm(r[h]),peak_z_m=u[h,peak,2],peak_node=x['node_ids'][peak],
            tension_N=N.max(),tension_id=x['member_ids'][N.argmax()],
            compression_N=N.min(),compression_id=x['member_ids'][N.argmin()]))
    x.update(**Y,extension_m=elong)
    return s,results,inv


def changes(p,x,y,match):
    a,i,j = match
    for h,key in enumerate(y['keys']):
        extra = key=='W'
        old,k = (y,4) if extra else (x,h)
        f = y['F'][h]-old['F'][k]
        assert np.array_equal(old['node_ids'],y['node_ids'])
        assert extra or not np.any(f)
        v,w = (y['N'][h],old['N'][k]) if extra else (y['N'][h,j],x['N'][k,i])
        yield dict(base=p['base'],parent=p['parent'],family=p['family'],band=p['band'],
                   pattern=p['pattern'],key=key,comparison='self_weight_W_vs_D' if extra else 'primary_vs_control',
                   dofs=len(f),mask_mismatch=int((x['mask']!=y['mask'][a]).sum()),
                   xyz_mismatch=int(np.count_nonzero(x['xyz_m']!=y['xyz_m'][a])),
                   max_dF_N=abs(f).max(),norm_dF_N=norm(f),common_bars=len(w),
                   delta_u=rel(y['u'][h],old['u'][k],1e-12),delta_N=rel(v,w,1e-6),
                   delta_R=rel(y['R'][h],old['R'][k],1.))
