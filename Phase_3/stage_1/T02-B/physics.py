from run import *
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
G=('C2','F1')
loads=['C06','W+X','W+Y','W-X']
def data(file):
    with np.load(D/file,allow_pickle=False) as v:return dict(v)
def reg(g):return data('registry/'+g+'.npz')
def psize(x):return len(x['pick'])//10+(len(x['pick'])%10!=0)
def layout(x):
    n=x['free'];pool=n[n%3==2]//3;xyz=x['xyz_m'][pool]
    q=[];j=0;ds=np.full(len(pool),np.inf)
    for _ in pool:
        q.append(pool[j]);ds=np.minimum(ds,((xyz-xyz[j])**2).sum(1));ds[j]=-1;j=int(np.argmax(ds))
    return np.array(q)
class Truss:
    def __init__(self,x,F=None):
        self.x=x
        f=self.f=x['free'];ij=x['connectivity'];m=len(ij);L=x['length_m'];xyz=x['xyz_m']
        e=(xyz[ij[:,1]]-xyz[ij[:,0]])/L[:,None]
        need(max(abs(np.linalg.norm(e,axis=1)-1))<1e-12,'length')
        self.b=b=sparse.csr_matrix((np.c_[-e,e].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(m+1)*6),shape=(m,xyz.size))[:,f]
        self.k=k=x['area_m2']*x['E_Pa']/L
        self.F=np.asarray(x['force'] if F is None else F).reshape(-1,xyz.size).T[f]
        self.F=np.ascontiguousarray(self.F)
        self.lu=splu(self.stiff(k))
        self.u=self.lu.solve(self.F);self.N=k[:,None]*(b@self.u)
        self.V=self.lu.solve(b.T.toarray())
        self.rho=k*np.sum(b.toarray()*self.V.T,axis=1)
        self.rows=np.array([list(f).index(3*i+2) for i in x['pick']])
        self.base=self.u[self.rows]*1e3
        self.T=self.V[self.rows].T[:,:,None]*self.N[:,None,:]*1e3
        self.sigma=np.maximum(.005*np.sqrt(np.mean(self.base**2,axis=0)),.01)
        self.den=min(1-.8*self.rho)
        self.balance=np.linalg.norm(self.stiff(k)@self.u-self.F,axis=0)/np.linalg.norm(self.F,axis=0)
        self.bres=np.max(np.linalg.norm(self.stiff(k)@self.V-b.T.toarray(),axis=0))
        need(self.den>1e-8 and max(self.balance)<=1e-9 and self.bres<=1e-9,'ill-conditioned, require refactor')
    def stiff(self,k):return (self.b.T@sparse.diags(k)@self.b).tocsc()
    def direct(self,i,d):
        k=self.k.copy();k[i]*=1-d
        return splu(self.stiff(k)).solve(self.F)
    def inc(self,i,d):return self.V[:,i,None]*(self.N[i]*d/(1-d*self.rho[i]))
def actions(x):
    p=psize(x);n=len(x['pick'])
    return [(i,l,kind) for kind,pts,ls in [('new',range(p,n),[0,1]),('load',range(p),[2,3]),('repeat',range(p),[0,1])] for i in pts for l in ls]
def scales(x,noise):return np.full(4,.01) if noise=='fixed' else x['sigma']
def save(name,**arrays):np.savez_compressed(path(name),**arrays)
