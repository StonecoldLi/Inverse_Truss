"""Mechanics checks on the three fixtures only. Reuse the 04.3 sparse solver."""
import numpy as np
from numpy.linalg import norm
import fe43
from inputs05 import KEYS, TARGET, need, alignment

FLOOR = dict(u=1.e-12, N=1.e-6, R=1.)
TOL = 1.e-10


def relative(v, ref, floor):
    return float(norm(v-ref)/max(norm(ref),floor))


def rank_check(x):
    i,j = x['connectivity'].T
    B = np.zeros((len(i),len(x['fixed_xyz']),3))
    B[np.arange(len(i)),i] = -x['direction']
    B[np.arange(len(i)),j] = x['direction']
    B = B.reshape(len(i),-1)
    rank = np.linalg.matrix_rank(B[:,x['free']])
    return len(x['free'])-rank, len(i)-rank


def fields(x, vectors):
    """Return full node arrays and signed axial forces, retaining optional feature axis."""
    out = {'N':vectors['N']}
    for q,which in [('u','free'),('R','fixed')]:
        v = vectors[q]
        full = np.zeros((len(v), x['xyz_m'].size, *v.shape[2:]))
        full[:,x[which]] = v
        out[q] = full.reshape(len(v),-1,3,*v.shape[2:])
    return out


def triangle(x, result):
    # External X,Z at the apex, plus the applied support force. Bars AB, AC, BC.
    X,Z = x['F'][:,[6,8]].T
    root = np.sqrt(2.)
    N = np.column_stack(((X-Z)/2, (X+Z)/root, (Z-X)/root))
    r = np.zeros_like(x['F'])
    r[:,0], r[:,2], r[:,5] = -X, -(X+Z)/2, (X-Z)/2
    r[:,x['fixed']] -= x['F'][:,x['fixed']]
    # Unit virtual loads at Bx, Cx, Cz. Independent lengths from the 4 x 2 m geometry.
    ext = N * [4.,2*root,2*root] / (x['E_Pa']*x['area_m2'])
    u = ext @ np.array([[1,.5,-.5],[0,1/root,1/root],[0,-1/root,1/root]])
    need(np.array_equal(x['free'],[3,6,8]), 'triangle DOFs')
    ref = dict(u=u,N=N,R=r[:,x['fixed']])
    return [{f'analytic_{q}':relative(result[q][h],ref[q][h],floor)
             for q,floor in FLOOR.items()} for h in range(len(KEYS))]


def direct(tag, state, x):
    mech, redundant = rank_check(x)
    need(mech==0 and redundant=={'P3':0,'P5':1,'T3':2}[tag], (tag,mech,redundant))
    Y, info, checks = fe43.solve(x,x['F'])
    need(info['kappa']<=1.e8 and info['min_eigen']>info['max_eigen']*1.e-10,info)
    need(info['factorizations']==1 and info['rhs']==len(KEYS), info)
    full = fields(x,Y)
    i,j = x['connectivity'].T
    elong = np.sum((full['u'][:,j]-full['u'][:,i])*x['direction'],axis=2)
    axial = elong*x['EA_over_L_Npm']
    end_j = axial[:,:,None]*x['direction']
    internal = np.zeros_like(full['u'])
    for k,(a,b) in enumerate(x['connectivity']):
        internal[:,a] -= end_j[:,k]
        internal[:,b] += end_j[:,k]
    fixed = x['fixed']
    reaction = internal.reshape(x['F'].shape)[:,fixed] - x['F'][:,fixed]
    analytical = triangle(x,Y) if tag=='P3' and not state.endswith('_rev') else None
    rows = []
    for h,key in enumerate(KEYS):
        err = checks[h]
        if analytical:
            err.update(analytical[h])
        if key=='C':
            for q,floor in FLOOR.items():
                err['superposition_'+q] = relative(Y[q][0]+.6*Y[q][1],Y[q][h],floor)
        # Peak absolute member discrepancy is also checked against the field scale.
        abs_n = np.max(np.abs(axial[h]-Y['N'][h]))
        abs_r = np.max(np.abs(reaction[h]-Y['R'][h]))
        err.update(member_max_scaled=abs_n/max(norm(Y['N'][h]),FLOOR['N']),
                   reaction_max_scaled=abs_r/max(norm(Y['R'][h]),FLOOR['R']))
        need(all(0<=v<=TOL for v in err.values()),(tag,state,key,err))
        z = full['u'][h,:,2]
        peak = np.argmax(abs(z))
        N = Y['N'][h]
        rows.append(dict(case=tag,state=state,load=key,mechanisms=mech,redundancy=redundant,
                         min_eigen_Npm=info['min_eigen'],kappa=info['kappa'],alt_K=info['alt_K'],
                         free_F_N=norm(x['F'][h,x['free']]),fixed_F_N=norm(x['F'][h,fixed]),
                         norm_u_m=norm(Y['u'][h]),norm_N_N=norm(N),norm_R_N=norm(Y['R'][h]),
                         peak_z_m=z[peak],peak_origin_node=x['origin_node_ids'][peak],
                         N_max_N=N.max(),N_min_N=N.min(),max_abs_dN_N=abs_n,max_abs_dR_N=abs_r,
                         max_rel_check=max(err.values()),**err))
    # Positive end convention is the nodal internal vector used in K u = F + R.
    return dict(**Y,extension_m=elong,end_i_N=-end_j,end_j_N=end_j,stability=info),rows


def negative(tag,x,Y):
    # Preserve the three counts, move a single Z restraint to a different node.
    mask = x['fixed_xyz'].copy()
    old, new = np.flatnonzero(mask[:,2])[0], np.flatnonzero(~mask[:,2])[0]
    mask[[old,new],2] = [False,True]
    need(np.array_equal(mask.sum(0),x['fixed_xyz'].sum(0)), 'counts')
    try:
        alignment(x,dict(x,fixed_xyz=mask,fixed=np.flatnonzero(mask),free=np.flatnonzero(~mask)),tag)
    except ValueError as e:
        need(str(e)=='fixed_xyz', e)
    else:
        raise ValueError('missed Z swap')
    # Releasing the sole X restraint must expose a mechanism before solving.
    released = x['fixed_xyz'].copy()
    released[:,0] = False
    mech,_ = rank_check(dict(x,free=np.flatnonzero(~released)))
    need(mech==1, 'missed X translation')
    uncorrected = np.zeros_like(x['xyz_m'])
    for pos,field in enumerate(('end_i_N','end_j_N')):
        np.add.at(uncorrected,x['connectivity'][:,pos],Y[field][0])
    missed = norm(uncorrected.ravel()[x['fixed']]-Y['R'][0])
    need(abs(missed-300)<1.e-7,'missing Fc control')
    return dict(case=tag,move_Z_from=x['node_ids'][old],move_Z_to=x['node_ids'][new],
                changed_mask_entries=int((x['fixed_xyz']!=mask).sum()),swap_rejected=True,
                mechanisms_after_X_release=mech,V_omit_Fc_error_N=missed)


def solve_all(data):
    answers, rows, controls = {}, [], []
    for tag,group in data.items():
        results = answers[tag] = {}
        for state,x in group.items():
            results[state],checks = direct(tag,state,x)
            rows.extend(checks)
        controls.append(negative(tag,group['base'],results['base']))
    need(len(rows)==len({(r['case'],r['state'],r['load']) for r in rows})==36,'FE keys')
    return answers,rows,controls


def compare(data,answers,features=None):
    rows = []
    for tag,g in data.items():
        for left,right,rev in [('base','base_rev',True),('area','area_rev',True),
                               ('base','area',False)]:
            x,y = g[left],g[right]
            a,b = alignment(x,y,tag,renamed=rev,enlarged=not rev)
            diffs = [{} for _ in KEYS]
            for prefix,source in [('',answers),('feature_',features)]:
                if source is None:
                    continue
                X = fields(x,source[tag][left])
                Y = fields(y,source[tag][right])
                for q,floor in FLOOR.items():
                    mapped = Y[q][:,b if q=='N' else a]
                    for h,row in enumerate(diffs):
                        row[prefix+q] = relative(mapped[h],X[q][h],floor if not prefix else 1.e-12)
            for h,key in enumerate(KEYS):
                err = diffs[h]
                need(all(np.isfinite(list(err.values()))),err)
                if rev:
                    need(max(err.values())<=TOL,(tag,left,key,err))
                elif tag=='P3':
                    need(max(err['N'],err['R'])<=TOL and (key!='V' or err['u']>TOL),err)
                elif tag=='P5' and key=='V':
                    need(err['N']>TOL,err)
                rows.append(dict(case=tag,left=left,right=right,load=key,
                                 comparison='relabel_reverse' if rev else 'single_area',
                                 changed_bar='' if rev else TARGET[tag],
                                 matched_dofs=len(x['fixed'])+len(x['free']),
                                 fixed_mask_diff=0,full_force_diff_N=0,**err))
    need(len(rows)==len({(r['case'],r['right'],r['load']) for r in rows})==27,'comparison keys')
    return rows
