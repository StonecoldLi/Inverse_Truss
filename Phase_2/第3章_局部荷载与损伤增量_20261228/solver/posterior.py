"""Residual certificates for known M/G changes. The measurement bound uses
neither a reference solution, observations, nor a lower eigenvalue bound for K.
In exact arithmetic, conditional on verified coverage and the spectral floor
for the deflated operator. Roundoff and model error are separate issues.
"""
from core import np,norm
from stations import mkrows
from model_io import require

class Channels:
    def __init__(self,op,selected,tau,rows=None,mu=None):
        self.op=op
        self.selected=ix=np.asarray(selected,dtype=int)
        require(ix.ndim==1 and ix.size>0 and ix.min()>=0 and ix.max()<op.n and len(set(ix))==len(ix),'Invalid free components')
        require(tau>0 and (mu is None or mu>0),'Invalid eigenvalue bounds')
        self.tau=tau;self.mu=mu
        zr,xr=mkrows(op) if rows is None else rows
        self.row=np.sqrt(zr[ix]**2+xr[ix]**2/tau)
        self.nc=np.sqrt(abs(op.Bc).sum(axis=0).max()*abs(op.Bc).sum(axis=1).max())
    def dual(self,r):
        # upper bound on ||K^{-1/2} r||. Loads occupy columns.
        op=self.op
        p=op.Z.T@r
        q=op.JT@(r-op.Y@p)
        return np.sqrt((p*p).sum(axis=0)+(q*q).sum(axis=0)/self.tau)
    def baseline(self,F,y):
        op=self.op
        nhat=op.k[:,None]*(op.B@y[0].T)
        return nhat,self.dual(F[:,op.f].T-op.B.T@nhat)
    def change(self,base,I,d,DF,Delta):
        N0,E0=base
        op=self.op;d=np.asarray(d,dtype=float)
        require(d.ndim==1 and len(d)==len(I)>0 and np.all((d>=0)&(d<1)),'Invalid change')
        du,dn,dr=Delta
        n=op.k[:,None]*(op.B@du.T)
        n[I]-=d[:,None]*(n[I]+N0[I])
        ED=self.dual(DF[:,op.f].T-op.B.T@n)
        maxd=max(d)
        D=(ED+maxd*E0)/(1-maxd)
        out=dict(dual0=E0,dualD=ED,energy=D,peak_m=D*max(self.row))
        if self.mu is not None:
            # The same energy estimate also bounds the *global* channels.
            U=D/np.sqrt(self.mu)
            N=np.sqrt(op.k.max())*(D+maxd*E0)+norm(dn.T-n,axis=0)
            R=self.nc*N+norm(dr.T+DF[:,op.c].T-op.Bc.T@dn.T,axis=0)
            out['global_bounds']=[U,N,R]
        return out

