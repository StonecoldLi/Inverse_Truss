"""Bounded nonnegative lasso, Gaussian ARD, and finite-element residual pursuit."""
import numpy as np
import scipy.linalg as la
from core import project,groups
from driver import cfg
def choose(primary,secondary,k=10):
    positive=np.flatnonzero(primary>1.e-9)
    ix,_=groups(primary[positive],k)
    h=positive[ix]
    if len(h)<k and len(ix)==len(positive):
        neg=np.setdiff1d(np.arange(len(primary)),h)
        ext,_=groups(secondary[neg],k-len(h))
        h=np.r_[h,neg[ext]]
    return h
def lasso(t,y,a,b,rho):
    norms=np.sqrt(a);visible=norms>1e-9
    U=np.divide(t,norms[:,None],out=np.zeros_like(t),where=visible[:,None])
    cap=norms/(1.25-rho);cap[~visible]=0.
    q=U@y;peak=max(0.,q.max())
    lam=peak*cfg['l1']['lambda_relative']
    coeff=np.zeros(len(t));res=y.copy();active=np.empty(0,dtype=int)
    tol=cfg['l1']['tol']*max(1.,peak);stop=cfg['l1']['max_sweeps']
    # Greedy active set; periodically check all KKT residuals. Only changes in the
    # active coordinates affect the residual between scans.
    for k in range(stop):
        if k%8==0 or k==stop-1:
            g=U@res-lam
            violation=abs(np.clip(coeff+g,0.,cap)-coeff)
            if np.max(violation)<=tol:break
            extra=np.argsort(-violation)[:12]
            active=np.unique(np.r_[np.flatnonzero(coeff>0),extra[violation[extra]>tol]])
        for j in active:
            after=min(cap[j],max(0.,coeff[j]+U[j]@res-lam))
            diff=after-coeff[j]
            if diff:
                res-=diff*U[j];coeff[j]=after
    res=y-coeff@U;bb=t@res
    err=float(max(abs(np.clip(coeff+U@res-lam,0.,cap)-coeff)))/max(1.,peak)
    return choose(coeff,project(a,bb,rho)[2]),dict(sweeps=k+1,kkt=err,nonzero=int(np.count_nonzero(coeff>1.e-9)),
                     converged=int(err<=cfg['l1']['tol']*1.0001),scans=3+k//8)
def ard(t,y,a,b,rho):
    gamma=np.full(len(t),cfg['ard']['prior_initial_std']**2)
    k=cfg['ard']['iterations']
    for _ in range(k):
        C=t.T@(gamma[:,None]*t)
        C.flat[::len(y)+1]+=1.
        L=la.cho_factor(C,lower=True,check_finite=False)
        v=la.cho_solve(L,t.T,check_finite=False).T
        mean=gamma*(v@y)
        diag=gamma-gamma**2*np.einsum('ij,ij->i',t,v)
        assert np.min(diag)>-1e-8
        gamma=np.maximum(cfg['ard']['prior_floor'],mean**2+np.maximum(diag,0.))
    pos=np.clip(mean,0.,1/(1.25-rho))
    assert np.isfinite(pos).all()
    return choose(pos*np.sqrt(a),project(a,b,rho)[2]),dict(sweeps=k,nonzero=int(np.count_nonzero(pos>1.e-9)),scans=k)
def pursuit(t,y,model,scale,order,anchors,c):
    h=model.H;N=model.N;V=model.V;k=model.k;rho=model.x['rho']
    l10=list(anchors);visited=set();ab=[]
    for i in anchors:
        delta=c[i]
        res=y-t[i]*delta
        hi=(h[i]+h[:,i])/2
        rr=rho+delta*k[i]*k*hi**2
        rr[i]=0.
        assert np.max(rr)<1+1e-7
        n=N+(k*delta*hi)[:,None]*N[i]
        v=V+(k[i]*delta*hi)[:,None]*V[i]
        tt=(v[:,:,None]*(n/scale)[:,None,:]).reshape(len(N),-1)
        gain=project(np.einsum('ij,ij->i',tt,tt),tt@res,rr)[2]
        gain[i]=-1.
        remaining=np.ones(len(tt),bool);remaining[l10]=False
        subset=np.flatnonzero(remaining)
        js=groups(gain[subset],1)[0]
        if len(js):l10.append(subset[js[0]])
        available=np.ones(len(tt),bool);available[i]=False
        for u,v0 in visited:
            if u==i:available[v0]=False
            if v0==i:available[u]=False
        subset=np.flatnonzero(available)
        js=groups(gain[subset],9)[0]
        for j in subset[js]:
            p=tuple(sorted((int(i),int(j))))
            assert p not in visited
            visited.add(p);ab.append(p)
    # Only complete profile groups may fill unused slots; practically k=10.
    if len(l10)<10:
        remaining=np.setdiff1d(order,np.array(l10,int))
        rem=np.linalg.norm(y-c[remaining,None]*t[remaining],axis=1)
        js=groups(-rem,10-len(l10),1e-7+1e-10*np.linalg.norm(y))[0]
        l10.extend(remaining[js])
    return np.array(l10,int),np.array(ab,int).reshape(-1,2)
