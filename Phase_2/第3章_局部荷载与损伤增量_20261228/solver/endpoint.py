"""Exact rank test for single-node unit-extension modes of axial members.

For a stable pin truss, B h_i=e_i implies K h_i=k_i b_i and
N_i=h_i^T F.  Under a fixed force change of several such stiffnesses
the displacement increments add and all member forces and reactions
stay unchanged.  No load data, inverse stiffness, or tolerance enters
the local rank test. Only the two stored directions and the input
geometry are tested, not survey/model uncertainty.
"""
from dataclasses import dataclass
from math import gcd
from functools import reduce
import numpy as np

def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def cross(a,b):
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]
def primitive(v):
    d=reduce(gcd,v)
    return tuple(x//d for x in v) if d else (0,0,0)
def dyad(v):
    terms=[float(q).as_integer_ratio() for q in v]
    s=max(q[1] for q in terms)
    return tuple(n*(s//d) for n,d in terms),s
def directions(x,unit):
    if unit:
        return [primitive(dyad(row)[0]) for row in unit_vectors(x)]
    points=[dyad(row) for row in x['xyz_m']]
    out=[]
    for i,j in x['connectivity']:
        a,r=points[i];b,s=points[j]
        t=max(r,s)
        out.append(primitive([q*(t//s)-p*(t//r) for p,q in zip(a,b)]))
    return out
def unit_vectors(x):
    i,j=x['connectivity'].T
    return (x['xyz_m'][j]-x['xyz_m'][i])/x['length_m'][:,None]
def essential(x,unit):
    rows=[[] for _ in x['xyz_m']]
    for p in x['fixed']:
        rows[p//3].append((-1,tuple(int(p%3==a) for a in range(3))))
    for i,(v,ends) in enumerate(zip(directions(x,unit),x['connectivity'])):
        if not any(v):raise ValueError('Zero length member')
        for j in ends:rows[j].append((i,v))
    found={}
    for j,star in enumerate(rows):
        # Choose 3 linearly independent directions. Only one of these
        # rows can be indispensable when deleting a specified row.
        basis=[];other=[]
        for entry in star:
            e,v=entry
            if (not basis or (len(basis)==1 and any(cross(v,basis[0][1]))) or
                (len(basis)==2 and dot(v,cross(basis[0][1],basis[1][1])))):
                basis.append(entry)
            else:other.append(v)
        if len(basis)<3:raise ValueError('Nodal mechanism at node index '+str(j))
        for a,(e,v) in enumerate(basis):
            if e<0:continue
            h=primitive(cross(basis[(a+1)%3][1],basis[(a+2)%3][1]))
            if any(dot(h,y) for y in other):continue
            if e in found:raise ValueError('Mechanism involving both ends of a bar')
            found[e]=(j,h)
    return found

@dataclass
class Modes:
    bars:np.ndarray
    nodes:np.ndarray
    h:np.ndarray
    k:np.ndarray
    geometry_only:list
    direction_only:list
    both:np.ndarray
    def fixed(self,F,d):
        """One or more loads as rows, all listed bars folded into one change.
        Return local values N0, du and exact derivative at d. For inactive bars
        d=0 returns the corresponding derivative at zero. Displacements at
        coincident nodes must be accumulated with np.add.at. Delta N=Delta R=0.
        """
        d=np.broadcast_to(np.asarray(d,dtype=float),self.k.shape)
        if not np.all((0<=d)&(d<1.-1e-8)):raise ValueError('Require 0 <= d < 1-1e-8')
        f=np.atleast_2d(F).reshape((-1,np.asarray(F).shape[-1]//3,3))[:,self.nodes]
        N=np.einsum('lbi,bi->lb',f,self.h)
        c=N/self.k
        du=(c*d/(1.-d))[:,:,None]*self.h
        derivative=(c/(1.-d)**2)[:,:,None]*self.h
        return N,du,derivative
    def assemble(self,du,n):
        U=np.zeros((n,len(du),3))
        np.add.at(U,self.nodes,du.transpose(1,0,2))
        return U.transpose(1,0,2).reshape(len(du),-1)

def modes(x,strict=False):
    # Direction cosines are unit-scaled coordinate differences. Scaling any
    # row by a nonzero number cannot affect exact incidence ranks. Rounding
    # the individual components of that row, however, may affect exact rank.
    # By default use exact input-coordinate geometry and record both tests.
    # strict=True retains only the intersection of the two sufficient sets.
    a,b=essential(x,False),essential(x,True)
    agree={i for i in set(a)&set(b) if a[i][0]==b[i][0]}
    approved=sorted(agree if strict else a)
    bars=np.array(approved,dtype=np.int64)
    nodes=np.array([a[i][0] for i in approved],dtype=np.int64)
    h=np.array([[q/max(map(abs,a[i][1])) for q in a[i][1]] for i in approved],dtype=float).reshape(-1,3)
    sign=np.where(x['connectivity'][bars,0]==nodes,-1.,1.)
    diag=np.einsum('bi,bi->b',unit_vectors(x)[bars],h)*sign
    if not np.all(abs(diag)>1.e-10):raise ValueError('Ill-conditioned local mode, use full FE instead')
    h=h/diag[:,None]
    k=(x['E_Pa']*x['area_m2']/x['length_m'])[bars]
    return Modes(bars,nodes,h,k,sorted(set(a)-agree),sorted(set(b)-agree),np.array([i in agree for i in approved],bool))

