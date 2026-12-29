"""A posteriori enclosures of all selected displacements and Jacobian columns.
The full-direction checks are those of RowAudit. The small inverse is an arbitrary
dyadic approximation, checked by an independent exact residual. SI units only.
All loads, full bare end weights, factors, unscaled directions and k are held fixed.
No reassembled damaged solution, target observation or finite difference is used.
"""
from row_certificate import (RowAudit,ceil_sqrt,Q,require,exact_ints,upper,lower,np,isqrt)

def magnitude(x):return max(map(abs,x),default=0)
def rnorm(M):return max((sum(map(abs,row)) for row in M),default=0)
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def matmul(X,Y):return [[dot(v,w) for w in zip(*Y)] for v in X]
def floor_scaled(x,s):return (x.numerator*s)//x.denominator
def ceil_scaled(x,s):return -floor_scaled(-x,s)

def inverse_bound(A,tau,row_error,bits):
    """tau bounds the true inverse infinity norm, row_error bounds ||A-true||_inf.
    Candidate generation need not be accurate. The returned radius covers an
    arbitrary inverse residual. Scaling truncates A by < one unit per entry.
    """
    n=len(A);s=1<<bits
    U=[[floor_scaled(a,s) for a in row] for row in A]
    x=np.linalg.inv(np.asarray(A,dtype=float))
    require(np.isfinite(x).all(),'Cannot start small-inverse check')
    R=[[floor_scaled(Q(float(a)),s) for a in row] for row in x]
    for _ in range(2):
        diff=[[int(i==j)*s*s-t for j,t in enumerate(row)] for i,row in enumerate(matmul(U,R))]
        E=matmul(R,diff)
        R=[[a+b//(s*s) for a,b in zip(v,w)] for v,w in zip(R,E)]
    diff=[[int(i==j)*s*s-t for j,t in enumerate(row)] for i,row in enumerate(matmul(U,R))]
    size=Q(rnorm(R),s)
    radius=tau*(Q(rnorm(diff),s*s)+(row_error+Q(n,s))*size)
    return [[Q(a,s) for a in row] for row in R],size,radius

class Ball:
    """Vector with common component error, integer centres and outward bounds.
    Physical value = integer * 2^(-bits). Lengths use Euclidean norms."""
    __slots__=('values','bits','rad','small','large','enorm')
    def __init__(self,centre,radius,bits):
        self.bits=bits;s=1<<bits
        require(radius>=0 and len(centre)>0,'Invalid component radius')
        self.values=[floor_scaled(v,s) for v in centre]
        self.rad=ceil_scaled(radius,s)+1
        self.enorm=ceil_sqrt(len(centre))*self.rad
        z=isqrt(sum(v*v for v in self.values))
        self.small=max(0,z-self.enorm);self.large=z+1+self.enorm
    def strong(self,baseline,step=1):
        """1 certified active, -1 weak, 0 undecided at multiplier 1/step."""
        require(isinstance(step,int) and step>0 and self.bits==baseline.bits,'Incompatible scaling')
        if self.small*10**12>step*(1<<self.bits) and self.small*10**9>step*baseline.large:return 1
        if self.large*10**12<=step*(1<<self.bits) or self.large*10**9<=step*baseline.small:return -1
        return 0
    def compare(self,test,abs_tol=Q(1,10**8),step=1,details=False):
        """Check componentwise absolute tolerance after scaling and unscaled
        relative two-norm tolerance 2%. 1 = pass, 0 = unresolved, -1 = fail.
        For zero reference length a relative error is undefined.
        """
        require(len(test)==len(self.values) and step>0 and abs_tol>0,'Invalid comparison')
        x,b=exact_ints(test,self.bits)
        shift=b-self.bits;U=1<<b
        err=[v-(w<<shift) for v,w in zip(x,self.values)]
        mx=magnitude(err);pad=self.rad<<shift
        a=max(0,mx-pad);c=mx+pad
        at=abs_tol.numerator*step*U;ad=abs_tol.denominator
        ab=1 if c*ad<=at else -1 if a*ad>at else 0
        z=isqrt(sum(v*v for v in err))
        v=max(0,z-(self.enorm<<shift));w=z+1+(self.enorm<<shift)
        n0=self.small<<shift;n1=self.large<<shift
        rel=0 if not n0 else (1 if 50*w<=n0 else -1 if 50*v>n1 else 0)
        if not details:
            return ab,rel,upper(Q(c,step*U)),upper(Q(w,n0)) if n0 else None
        return dict(absolute=ab,relative=rel,abs_lower_m=lower(Q(a,step*U)),abs_upper_m=upper(Q(c,step*U)),
            norm_lower_m=lower(Q(n0,step*U)),norm_upper_m=upper(Q(n1,step*U)),
            relative_lower=lower(Q(v,n1)) if n0 else None,relative_upper=upper(Q(w,n0)) if n0 else None,
            radius_m=upper(Q(pad,step*U)))

class TransferAudit(RowAudit):
    """Certifies the specified finite input, including queries with repeated points."""
    def evaluate(self,nodes,loads,idx,d,coeff=None,gravity=None):
        I=[int(i) for i in idx];r=len(I);n=self.n;m=self.m;bits=self.scale
        d=[Q(float(x)) for x in d]
        require(len(set(I))==r==len(d)>0 and min(I)>=0 and max(I)<n and min(d)>0 and max(d)<1,
                'Use distinct candidates with positive reductions below one')
        require(len(nodes)==len(loads),'Mismatched loads')
        p=[];a=[]
        for node,w in zip(nodes,loads):
            require(0<=node<self.nodes and len(w)==3,'Invalid load point')
            for j,v in enumerate(w):
                ix=3*int(node)+j
                if v and ix in self.lookup:
                    p.append(self.lookup[ix]);a.append(float(v))
        raw,t=exact_ints(a)
        force=Q(sum(map(abs,raw)),1<<t)
        y=[Q(sum(h[j]*v for j,v in zip(p,raw)),1<<(bits+t)) for h in self.z+self.h]
        if coeff is not None:
            require(len(coeff)==len(self.base),'Background mismatch')
            for c,(col,len1) in zip(coeff,self.base):
                c=Q(float(c))
                if c:
                    force+=abs(c)*len1
                    y=[u+c*v for u,v in zip(y,col)]
        g=Q(0) if gravity is None else Q(float(gravity))
        w=[Q(0)]*(m+n);delta=Q(0)
        if g:
            require(self.T is not None,'Weight columns absent')
            for i,factor in zip(I,d):
                col,len1=self.T[i];u=g*factor
                delta+=abs(u)*len1
                w=[a+u*v for a,v in zip(w,col)]
        # R maps pristine extensions of the selected bars into equivalent forces.
        q=[u+v for u,v in zip(y[m:],w[m:])]
        kd=[self.k[i]*z for i,z in zip(I,d)]
        A=[[(1/kd[j] if i==h else Q(0))-self.P[i][h] for h in I] for j,i in enumerate(I)]
        tau=ceil_sqrt(r)*max(kd)/(1-max(d))
        eps=self.eps;eta=self.Bnorm*eps
        R,nR,er=inverse_bound(A,tau,r*eta,bits)
        qi=[q[i] for i in I]
        t=[dot(z,qi) for z in R]
        eq=eps*(force+delta)
        et=nR*eq+er*(magnitude(qi)+eq)
        W=[[row[i] for i in I] for row in self.W]
        nw=rnorm(W)
        dy=[u+dot(v,t) for u,v in zip(w[:m],W)]
        e0=eps*force
        ed=eps*delta+nw*et+r*eps*(magnitude(t)+et)
        out=[Ball(y[:m],e0,bits),Ball(dy,ed,bits),
             Ball([v+z for v,z in zip(y,dy)],e0+ed,bits)]
        # Phi= W R. Jacobian j = n_j * W'_j + gamma * Y'_j.
        Phi=matmul(W,R);np0=rnorm(Phi)
        ep=nw*er+r*eps*(nR+er)
        jac=[]
        for j in range(n):
            left=[self.P[j][i] for i in I]
            right=[self.P[i][j] for i in I]
            nj=self.k[j]*(q[j]+dot(left,t))
            en=self.k[j]*(eq+sum(map(abs,left))*et+r*eta*(magnitude(t)+et))
            v=[row[j]+dot(phi,right) for row,phi in zip(self.W,Phi)]
            ev=eps+np0*eta+ep*(magnitude(right)+eta)
            a=[z*nj for z in v]
            delta_j=ev*(abs(nj)+en)+en*magnitude(v)
            if g:
                col,cnorm=self.T[j];h=[col[i+m] for i in I]
                a=[v+g*(b+dot(phi,h)) for v,b,phi in zip(a,col[:m],Phi)]
                delta_j+=abs(g)*(eps*cnorm*(1+np0+ep)+ep*magnitude(h))
            jac.append(Ball(a,delta_j,bits))
        return (*out,jac)

