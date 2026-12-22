"""Independent nominal rebuild; only the two recorded forces are used."""
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu

class Model:
    def __init__(self,x,compute=False):
        xyz=x['xyz_m'];ij=x['connectivity'];m=len(ij)
        self.x=x;self.f=x['free']
        assert np.array_equal(self.f,np.setdiff1d(np.arange(xyz.size),x['fixed']))
        self.sl=np.searchsorted(self.f,x['pick']*3+2)
        assert np.array_equal(self.f[self.sl],x['pick']*3+2)
        l=np.linalg.norm(xyz[ij[:,1]]-xyz[ij[:,0]],axis=1)
        assert np.allclose(l,x['length_m'],rtol=1.e-12,atol=1.e-12)
        e=(xyz[ij[:,1]]-xyz[ij[:,0]])/l[:,None]
        cols=(3*ij[:,:,None]+np.arange(3)).ravel()
        self.b=csr_matrix((np.c_[-e,e].ravel(),cols,np.arange(0,6*m+1,6)),shape=(m,xyz.size))[:,self.f]
        self.k=x['E_Pa']*x['area_m2']/l
        self.F=x['force'].reshape(2,-1).T[self.f]
        self.lu=splu(self.matrix(self.k))
        self.u=self.lu.solve(self.F)
        self.base=self.u[self.sl]*1000
        assert np.max(abs(self.base-x['base']))<1.e-7
        self.sigma=np.maximum(.01,.005*np.sqrt(np.mean((1000*self.u[self.f%3==2])**2,axis=0)))
        assert np.max(abs(self.sigma-x['sigma']))<=1.e-9
        self.N=self.k[:,None]*(self.b@self.u)
        sensor=np.zeros((len(self.f),len(self.sl)));sensor[self.sl,np.arange(len(self.sl))]=1.
        self.sensor=self.lu.solve(sensor)
        self.V=1000*(self.b@self.sensor)
        self.terror=np.max(abs(self.N[:,None,:]*self.V[:,:,None]-x['T']))
        assert self.terror<1.e-7
        if compute:
            self.H=self.b@self.lu.solve(self.b.T.toarray())
            self.rerr=np.max(abs(self.k*np.diag(self.H)-x['rho']))
            assert self.rerr<1.e-8
    def matrix(self,w):return (self.b.T@diags(w)@self.b).tocsc()
    def direct(self,bars=(),rates=(),support=None,stiffness=None):
        w=self.k.copy()
        if len(bars):w[list(bars)]*=1.-np.asarray(rates)
        mat=self.matrix(w)
        if support is None:u=splu(mat).solve(self.F)
        elif stiffness is not None:
            q=np.zeros(len(self.f));q[support]=stiffness
            u=splu((mat+diags(q)).tocsc()).solve(self.F)
        else:
            ix=np.delete(np.arange(len(self.f)),support);u=np.zeros_like(self.F)
            u[ix]=splu(mat[ix][:,ix].tocsc()).solve(self.F[ix])
        return (u[self.sl]-self.u[self.sl])*1000
    def discrete(self,js,alpha):
        """Additional X constraint: alpha=k_s H_jj/(1+k_s H_jj), including alpha=1."""
        z=np.zeros(len(self.f));z[js]=1.
        h=self.lu.solve(z);h0=h[js];f=alpha/h0
        bb=self.b@h
        V=self.V-1000*f*np.outer(bb,h[self.sl])
        N=self.N-f*(self.k*bb)[:,None]*self.u[js]
        diff=-1000.*f*np.outer(h[self.sl],self.u[js])
        rho=self.x['rho']-self.k*f*bb**2
        return diff,V[:,:,None]*N[:,None,:],rho,h0
