"""Represented areas/lengths in plan, with full forces including restrained components."""
import numpy as np
from numpy.linalg import norm

PARTS = dict(V=(0.,1.,2,-1000.), A=(.20,.30,2,-1000.),
             B=(.25,.35,2,-1000.), H=(0.,1.,1,200.))


def intervals(stations):
    return np.r_[0.,(stations[:-1]+stations[1:])/2,1.]


def load_parts(x):
    # For G, project to XY area. For T use the two loaded corners at internal stations.
    a = x['load_grid']
    xyz = x['xyz_m']
    L,W,_ = np.ptp(xyz,axis=0)
    xs = (xyz[a[:,0],0]-xyz[:,0].min())/L
    xbound = intervals(xs)
    truss = a.shape[1]==2
    if truss:
        wy = np.array([.5,.5])
    else:
        ys = (xyz[a[0],1]-xyz[:,1].min())/W
        wy = W*np.diff(intervals(ys))
    assert np.all(wy>0) and np.all(np.diff(xbound)>0)
    parts,errors = [],[]
    for key,(l,r,d,q) in PARTS.items():
        dx = np.minimum(xbound[1:],r)-np.maximum(xbound[:-1],l)
        dx = np.where(dx>1e-12,dx,0.)
        F = np.zeros_like(xyz)
        F[a,d] = q*L*dx[:,None]*wy
        # Second calculation in integer station coordinates, not from the preceding bounds.
        m = len(a)+1 if truss else len(a)-1
        n = a.shape[1]-1
        other = np.zeros_like(F)
        for i,row in enumerate(a):
            station = i+int(truss)
            start = 0. if i==0 else (station-.5)/m
            end = 1. if i==len(a)-1 else (station+.5)/m
            width = max(0.,min(end,r)-max(start,l))
            for j,k in enumerate(row):
                width_y = .5 if truss else W/n*(.5 if j in (0,n) else 1.)
                other[k,d] = q*width*L*width_y
        expected = q*L*(r-l)*(1. if truss else W)
        error = max(norm(F-other),abs(F[:,d].sum()-expected),
                    norm(np.cross(xyz,F-other).sum(0))/x['Lref_m'])/abs(expected)
        assert error<1e-10 and np.all(F[np.setdiff1d(np.arange(len(xyz)),a)]==0)
        parts.append(F.ravel())
        errors.append(error)
    return np.stack(parts), errors


def weight(x):
    bars = x['connectivity']
    w = -9.81*x['density_kg_m3']*x['area_m2']*x['length_m']
    F = np.zeros_like(x['xyz_m'])
    for k in (0,1):
        np.add.at(F[:,2],bars[:,k],w*.5)
    mid = x['xyz_m'][bars].mean(1)
    couple = np.cross(mid,np.column_stack([np.zeros((len(w),2)),w])).sum(0)
    assert abs(F[:,2].sum()-w.sum())<=1.e-10*abs(w.sum())
    assert norm(np.cross(x['xyz_m'],F).sum(0)-couple)<=1.e-10*abs(w.sum())*x['Lref_m']
    return F.ravel()


def attach(x,ref_weight,primary):
    F,errors = load_parts(x)
    weights = np.stack([ref_weight,weight(x)]) if primary else ref_weight[None,:]
    parts = np.vstack([F,weights])
    coeff = np.eye(len(parts))
    coeff[4:,0] = 1.
    x.update(keys=np.array(list(PARTS)+(['D','W'] if primary else ['D'])),
             parts_N=parts,coefficients=coeff,F=coeff@parts)
    assert np.array_equal(x['F'][4],F[0]+ref_weight)
    return errors


def info(case,x,errors):
    F = x['F']
    f = F[:,x['free']]
    assert np.min(norm(f,axis=1))>1e-12
    loadrows,unique = [],[]
    for h,key in enumerate(x['keys']):
        forces = F[h].reshape(-1,3)
        pts = x['node_ids'][norm(forces,axis=1)>0]
        moment = np.cross(x['xyz_m'],forces).sum(0)
        alias = next((i for i in unique if norm(f[h]-f[i]) <= 1e-10*norm(f[i])),None)
        if alias is None:
            unique.append(h)
        loadrows.append(dict(case=case,key=key,loaded_nodes=len(pts),
                             node_ids=' '.join(map(str,pts)),free_norm_N=norm(f[h]),
                             fixed_norm_N=norm(F[h,x['fixed']]),free_alias='' if alias is None else x['keys'][alias],
                             Fx_N=forces[:,0].sum(),Fy_N=forces[:,1].sum(),Fz_N=forces[:,2].sum(),
                             Mx_Nm=moment[0],My_Nm=moment[1],Mz_Nm=moment[2],
                             map_error=errors[h] if h<4 else ''))
    def rank(k):
        s = np.linalg.svd(f[:k],compute_uv=False)
        return int((s>1e-10*s[0]).sum())
    return loadrows,dict(rank4=rank(4),unique4=sum(i<4 for i in unique),
                         rank5=rank(5),unique5=sum(i<5 for i in unique),
                         AB_same_nodes=int(loadrows[1]['node_ids']==loadrows[2]['node_ids']),
                         AB_free_rel=norm(f[1]-f[2])/norm(f[1]),
                         rank_all=rank(len(f)),unique_all=len(unique))
