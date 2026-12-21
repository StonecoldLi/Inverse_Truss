"""Nominal SI algebra. No file operations or input labels."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import hashlib,json
def check(ok,why):
    if not ok:raise ValueError(why)
def token(x):
    return hashlib.sha256(json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
keys='xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa density_kg_m3 length_m ball_mass_kg other_mass_kg gravity_m_s2'.split()
loads=['C06','W+X']
def physical(x):
    check(set(x)==set(keys+['units','loads','force_N','sensors','sigma_mm']),'model keys')
    check(x['units']=='m,N,kg,Pa' and x['loads']==loads,'units/loads')
    for f,n in [('member_ids',336),('node_ids',98),('sensors',72)]:
        a=x[f];check(len(a)==len(set(a))==n and all(type(v)==str and v for v in a),f)
    check(all(type(v)==int for v in x['fixed']+x['free']) and
          sorted(x['fixed']+x['free'])==list(range(294)) and len(x['free'])==260,'partition')
    ij=np.array(x['connectivity'])
    check(ij.dtype.kind in 'iu' and ij.shape==(336,2) and ij.min()>=0 and ij.max()<98,'topology')
    xyz=x['xyz_m'];idx=x['node_ids'];order=sorted(range(98),key=xyz.__getitem__)
    pos={old:new for new,old in enumerate(order)}
    check(len(set(map(tuple,xyz)))==98,'coordinates')
    lens=np.linalg.norm(np.asarray(xyz)[ij[:,0]]-np.asarray(xyz)[ij[:,1]],axis=1)
    check(np.max(abs(lens-np.array(x['length_m'])))<1.e-12,'length')
    check(all(np.asarray(x[k]).shape==(336,) and np.min(x[k])>0 for k in ['length_m','E_Pa','area_m2','density_kg_m3']),'material')
    check(all(len(x[k])==98 and np.min(x[k])>=0 for k in ['other_mass_kg','ball_mass_kg']),'joint mass')
    check(len(x['member_role'])==336 and np.shape(x['force_N'])==(2,98,3),'size')
    fix=sorted(3*pos[i//3]+i%3 for i in x['fixed'])
    nodes=[[xyz[i],x['ball_mass_kg'][i],x['other_mass_kg'][i],*[f[i] for f in x['force_N']]] for i in order]
    bars=sorted([sorted([pos[i],pos[j]]),*[x[k][m] for k in ['member_role','area_m2','E_Pa','density_kg_m3','length_m']]]
                for m,(i,j) in enumerate(ij))
    pts=[idx.index(v) for v in x['sensors']]
    check(set(3*q+2 for q in pts)=={i for i in x['free'] if i%3==2},'sensor support')
    return token([nodes,bars,fix,x['gravity_m_s2'],[pos[i] for i in pts],x['sigma_mm']])

class Structure:
    def __init__(self,x):
        self.x=x
        self.free=f=np.array(x['free']);self.fixed=c=np.array(x['fixed'])
        self.ids=np.array(x['member_ids'])
        self.pick=np.array([list(f).index(3*x['node_ids'].index(q)+2) for q in x['sensors']])
        ij=np.array(x['connectivity'])
        L=np.array(x['length_m'])
        e=(np.array(x['xyz_m'])[ij[:,1]]-np.array(x['xyz_m'])[ij[:,0]])/L[:,None]
        self.B=sparse.csr_matrix((np.c_[-e,e].ravel(),(3*ij[:,:,None]+np.arange(3)).ravel(),np.arange(337)*6),shape=(336,294))
        self.b=self.B[:,f];self.k=np.array(x['area_m2'])*x['E_Pa']/L
        self.F=np.asarray(x['force_N']).reshape(2,294).T
        self.K=self.stiff(self.k)
        self.lu=splu(self.K)
        self.u=self.lu.solve(self.F[f]);self.base=self.u[self.pick]*1e3
        self.sigma=np.maximum(.005*np.sqrt(np.mean(self.base**2,axis=0)),.01)
        self.scale=np.sqrt(2)*self.sigma
        self.N=self.k[:,None]*(self.b@self.u)
        self.V=self.lu.solve(self.b.T.toarray())
        self.rho=self.k*np.sum(self.b.toarray()*self.V.T,axis=1)
        self.T=(self.V[self.pick].T[:,:,None]*self.N[:,None,:]*(1e3/self.scale)).reshape(336,-1)
        self.norm=np.linalg.norm(self.T,axis=1)
        self.resid=np.linalg.norm(self.K@self.u-self.F[f],axis=0)/np.linalg.norm(self.F[f],axis=0)
        self.bres=np.linalg.norm(self.K@self.V-self.b.T.toarray(),axis=0)
        check(max(self.resid)<1e-9,'healthy balance')
    def stiff(self,k):return (self.b.T@sparse.diags(k)@self.b).tocsc()
    def direct(self,i,d,F=None):
        k=self.k.copy();k[i]*=1-d
        return splu(self.stiff(k)).solve((self.F if F is None else F)[self.free])
    def expand(self,u,i=None,d=0.):
        k=self.k.copy()
        if i is not None:k[i]*=1-d
        N=k[:,None]*(self.b@u)
        R=(self.B.T@N-self.F)[self.fixed]
        U=np.zeros_like(self.F);U[self.free]=u
        return U.T,N.T,R.T
    def update(self,i,d):
        den=1-d*self.rho[i]
        if den>1e-8 and self.bres[i]<=1e-9:
            u=self.u+self.V[:,i,None]*(self.N[i]*d/den)
            k=self.k.copy();k[i]*=1-d
            residual=self.b.T@(k[:,None]*(self.b@u))-self.F[self.free]
            if max(np.linalg.norm(residual,axis=0)/np.linalg.norm(self.F[self.free],axis=0))<=1e-9:
                return u,False
        return self.direct(i,d),True
