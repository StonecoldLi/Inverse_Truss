"""High cost offline certification of a small set of response directions.
Each new sparse force and known reduction needs only integer dot products and a small
rational system. No measurement or high-dimensional solve is used for the new query.
The certified target is the increment, for fixed binary primitives as documented.
"""
from enclosure import (Q,upper,lower,Enclosure,exact_ints,require,isqrt,product,norm_inf,
                       norm_range,defect,stiffness)
from reanalysis import np,Influence,ids_valid,uplift
from core import system
from repeat import output_index,batchdata

def exact_solve(A,b):
    """Exact scalar elimination with row interchanges. Used only on changed members."""
    n=len(b);V=[list(a)+[y] for a,y in zip(A,b)]
    for j in range(n):
        if not V[j][j]:
            k=next((k for k in range(j+1,n) if V[k][j]),None)
            require(k is not None,'Unresolved rational centre. Use the full residual check.')
            V[j],V[k]=V[k],V[j]
        r=V[j];diag=r[j]
        for t in range(j,n+1):r[t]/=diag
        for k in range(j+1,n):
            u=V[k];m=u[j]
            if m:
                for t in range(j+1,n+1):u[t]-=m*r[t]
                u[j]=Q(0)
    y=[Q(0)]*n
    for j in range(n-1,-1,-1):
        y[j]=V[j][-1]-sum(V[j][k]*y[k] for k in range(j+1,n))
    require(all(sum(t*v for t,v in zip(a,y))==r for a,r in zip(A,b)),'Small-system verification failed')
    return y

def ceil_sqrt(n):
    h=isqrt(n)
    return h+int(h*h!=n)

def dyad_row(a,forcebits,columns,q):
    # a and all columns consist of Python integers.
    return [Q(sum(x*y for x,y in zip(row,a)),1<<(q+forcebits)) for row in columns]

class RowAudit:
    """Fixed coefficients, observation rows and candidate subset.
    Coordinates of background columns and one full bare-weight removal per candidate
    are treated as binary inputs. Their combinations are formed exactly here.
    """
    def __init__(self,x,I,S,background,weight=None):
        b,c,k,K=system(x)
        I=ids_valid(I,len(k));S=output_index(S,len(x['free']))
        require(len(set(S))==len(S),'Repeated station')
        self.nodes=len(x['xyz_m']);self.m=m=len(S);self.n=len(I)
        self.lookup={int(k):p for p,k in enumerate(x['free'])}
        F=np.zeros((m+len(I),x['xyz_m'].size))
        F[np.arange(m),x['free'][S]]=1.
        F[m:,x['free']]=b[I].toarray()
        # Enclosure checks the K associated with the full, unsquared binary
        # bar directions. No rounded square root of k is used in a bound.
        ic=Influence(x,F,I)
        u=Enclosure(ic)
        self.status=u.diagnostics()
        self.eps=eps=u.b*max(u.res0)
        self.status.update(unit_dir_bound_m=upper(eps),candidate_count=len(I),station_count=m)
        self.scale=q=u.q
        self.h=h=u.u0[m:]
        self.z=u.u0[:m]  # station unit-load columns for certifying absolute readings
        self.k=[Q(float(k[i])) for i in I]
        def dot(row,col):return sum(v*col[j] for j,v in row)
        self.Bnorm=Q(norm_inf([u.B[i] for i in I]),1<<u.bp)
        self.P=[[Q(dot(u.B[i],col),1<<(q+u.bp)) for col in h] for i in I]
        self.W=[[Q(col[int(s)],1<<q) for col in h] for s in S]
        def bank(z):
            a,p=exact_ints(z[x['free']])
            return dyad_row(a,p,u.u0,q),Q(sum(map(abs,a)),1<<p)
        self.base=[bank(z) for z in background]
        self.T=None if weight is None else [bank(z) for z in uplift(x,I,*weight).T]

    def centre(self,nodes,loads,idx,d,coeff=None,gravity=None):
        """Internal indices (0-based), in candidate order. Returns a dyadic centre
        and a common infinity-norm radius in metres. Bound operations are exact."""
        I=[int(i) for i in idx];s=len(I)
        d=[Q(float(v)) for v in d];dstar=max(d)
        require(len(set(I))==len(I)==len(d)>0 and min(I)>=0 and max(I)<self.n and min(d)>0 and dstar<1,
                'Positive reductions only. Omit zero changes.')
        require(len(nodes)==len(loads),'Point shape')
        p=[];a=[]
        for node,vec in zip(nodes,loads):
            require(0<=node<self.nodes and len(vec)==3,'Point position')
            for axis,value in enumerate(vec):
                coord=3*int(node)+axis
                if value and coord in self.lookup:
                    a.append(float(value));p.append(self.lookup[coord])
        raw,bits=exact_ints(a)
        size=Q(sum(map(abs,raw)),1<<bits)
        q=[Q(sum(self.h[i][j]*v for j,v in zip(p,raw)),1<<(self.scale+bits)) for i in I]
        if coeff is not None:
            require(len(coeff)==len(self.base),'Mismatch in background columns')
            for ci,(g,z) in zip(coeff,self.base):
                c=Q(float(ci));size+=abs(c)*z
                if c:
                    for t,i in enumerate(I):q[t]+=c*g[self.m+i]
        df=[Q(0)]*self.m;dg=Q(0)
        if gravity is not None:
            require(self.T is not None,'Missing weight definition')
            g=Q(float(gravity))
            for i,v in zip(I,d):
                h,z=self.T[i];r=g*v
                dg+=abs(r)*z
                if r:
                    for t in range(self.m):df[t]+=r*h[t]
                    for t,j in enumerate(I):q[t]+=r*h[self.m+j]
        # Unscaled dipoles. Unknowns have units of force.
        A=[[(1/(d[a]*self.k[i]) if i==j else Q(0))-self.P[i][j] for j in I] for a,i in enumerate(I)]
        force=exact_solve(A,q)
        norm1=sum(map(abs,force))
        # Each true column error in Euclidean norm is <= eps. Thus every
        # residual in the exact system is <= eps*(size+dg+||B||_inf*||force||_1).
        maxr=self.eps*(size+dg+self.Bnorm*norm1)
        inverse=max(self.k[i]*v for i,v in zip(I,d))/(1-dstar)
        df_force=inverse*ceil_sqrt(s)*maxr
        w=max(sum(abs(row[i]) for i in I) for row in self.W)
        radius=self.eps*(dg+norm1)+(w+s*self.eps)*df_force
        exact=[v+sum(row[i]*t for i,t in zip(I,force)) for row,v in zip(self.W,df)]
        factor=1<<self.scale
        # Rounding at most one last unit, always included.
        z=[v.numerator*factor//v.denominator for v in exact]
        cap=Q((radius.numerator*factor+radius.denominator-1)//radius.denominator+1,factor)
        return z,self.scale,cap

def verdict(ball,pred,tol=Q(1,10**8)):
    z,q,b=ball
    require(len(z)==len(pred) and tol>0,'Bounds dimensions/tolerance')
    y,p=exact_ints(pred,q)
    m=Q(max(abs(u-(v<<(p-q))) for u,v in zip(y,z)),1<<p)
    lo=max(Q(0),m-b);hi=m+b
    return lo,hi,1 if hi<=tol else -1 if lo>tol else 0

