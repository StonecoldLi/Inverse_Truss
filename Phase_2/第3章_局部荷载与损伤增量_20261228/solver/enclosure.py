"""Independent a posteriori arithmetic enclosures for a fixed linear bar model.

B, Bc, k, F, DF and reduction fractions are the FINITE BINARY INPUT DATA.
No intervals for omitted physics, measurement error or load generation are implied.
All accepted comparisons use Python integers and fractions. Floating operations
supply candidate centres and columns only. This is an offline audit, not a timer.
"""
from fractions import Fraction as Q
from math import isqrt,ldexp,inf,nextafter,isfinite
import numpy as np

def require(test,why):
    if not test:raise ValueError(why)

def lower(q):
    x=float(q)
    require(isfinite(x),'Nonfinite conversion')
    if Q(x)>q:x=nextafter(x,-inf)
    require(Q(x)<=q,'Lower rounding')
    return x
def upper(q):
    x=float(q)
    require(isfinite(x),'Nonfinite conversion')
    if Q(x)<q:x=nextafter(x,inf)
    require(Q(x)>=q,'Upper rounding')
    return x
def rootup(x,bits=120):
    require(x>=0,'Negative radicand')
    q=Q(x)
    z=q.numerator<<(2*bits);a=isqrt(z//q.denominator)
    return Q(a+int(a*a*q.denominator!=z),1<<bits)
def norm_range(nums,bits):
    z=sum(v*v for v in nums);a=isqrt(z)
    return Q(a,1<<bits),Q(a+int(a*a!=z),1<<bits)
def exact_ints(a,minbits=0):
    z=[float(x).as_integer_ratio() for x in a]
    p=max(minbits,max((v[1] for v in z),default=1).bit_length()-1)
    return [n << (p+1-d.bit_length()) for n,d in z],p
def one_scale(a,bits):
    z,p=exact_ints(a,bits)
    require(p==bits,'Increase centre precision to encode force values')
    return z
def dyadic_candidate(a,p):
    # Rounding here selects a candidate only. The residual is checked exactly.
    return [round(ldexp(float(x),p)) for x in a]
def to_double(nums,bits):
    scale=1<<bits
    return [v/scale for v in nums]
def product(A,x):
    return [sum(k*x[j] for j,k in row) for row in A]
def transpose(A,n):
    y=[[] for _ in range(n)]
    for i,row in enumerate(A):
        for j,v in row:y[j].append((i,v))
    return y
def sparse(a):
    R=a.copy().tocsr();R.eliminate_zeros();R.sort_indices()
    require(R.has_canonical_format,'Use canonical sparse coefficients')
    return [[(int(R.indices[j]),float(R.data[j]).as_integer_ratio()) for j in range(s,e)]
            for s,e in zip(R.indptr[:-1],R.indptr[1:])]
def sparse_pair(b,c):
    a,d=sparse(b),sparse(c)
    bits=max(v[1] for m in (a,d) for r in m for i,v in r).bit_length()-1
    def ints(A):
        return [[(j,n<<(bits+1-den.bit_length())) for j,(n,den) in row] for row in A]
    return ints(a),ints(d),bits

def stiffness(B,k,n):
    # Integer-scaled K, assembled by individual dyadic bar contributions.
    rows=[{} for _ in range(n)]
    for row,w in zip(B,k):
        for j,s in row:
            y=rows[j];u=w*s
            for i,v in row:y[i]=y.get(i,0)+u*v
    return [[(j,v) for j,v in r.items() if v] for r in rows]
def norm_inf(A):
    return max((sum(abs(v) for j,v in r) for r in A),default=0)

def defect(K,p,solve,width=64,t=72):
    """Use any columns H. Compute the exact infinity norm defect in blocks.
    t bits follow the binary point in the chosen H. No full dense copy."""
    n=len(K);sr=[0]*n;hr=[0]*n;unity=1<<(p+t)
    require(n>0 and width>=1 and p>=0 and t>0,'Defect arguments')
    for i in range(0,n,width):
        end=min(n,i+width);w=end-i;V=np.zeros((n,w),order='F')
        np.fill_diagonal(V[i:end],1.)
        candidate=solve(V)
        require(candidate.shape==V.shape and np.isfinite(candidate).all(),'Invalid inverse columns')
        H=[dyadic_candidate(r,t) for r in candidate]
        for j,r in enumerate(H):hr[j]+=sum(map(abs,r))
        for j,row in enumerate(K):
            v=[0]*w
            for l,a in row:
                v=[u+a*b for u,b in zip(v,H[l])]
            if i<=j<end:v[j-i]-=unity
            sr[j]+=sum(map(abs,v))
    m=max(sr);h=max(hr)
    require(m<unity,'Inverse defect >= 1. No conclusion.')
    return Q(h<<p,unity-m),Q(m,unity),Q(h,1<<t)

def compare_ball(center,scale,radius,prediction):
    """Return absolute and relative 2-norm error ranges for each candidate."""
    s0,s1=norm_range(center,scale)
    s0=max(Q(0),s0-radius);s1+=radius
    bounds={}
    for name,y in prediction.items():
        require(len(center)==len(y),'Candidate size mismatch')
        ints,p=exact_ints(y,scale)
        diff=[a-(b<<(p-scale)) for a,b in zip(ints,center)]
        a,b=norm_range(diff,p);a=max(Q(0),a-radius);b+=radius
        bounds[name]=(a,b,a/s1 if s1>0 else None,b/s0 if s0>0 else None)
    return (s0,s1),bounds

class Enclosure:
    """One reusable check for a given geometry and immutable force matrix."""
    def __init__(self,ic,rounds=3,q=190,width=64):
        require(rounds>=0 and q>=96,'Use q>=96 and nonnegative correction count')
        self.ic=ic;self.rounds=rounds;self.q=q
        self.n=n=len(ic.f)
        self.B,self.C,self.bp=sparse_pair(ic.B,ic.Bc)
        self.T=transpose(self.B,n);self.U=transpose(self.C,len(ic.c))
        self.k,self.kp=exact_ints(ic.k)
        require(len(self.k)==len(self.B)==len(self.C) and min(self.k)>0,'Positive bar stiffnesses required')
        self.nscale=q+self.bp+self.kp
        self.fscale=self.nscale+self.bp
        K=stiffness(self.B,self.k,n)
        self.b,self.rho,self.h=defect(K,self.bp*2+self.kp,ic.lu.solve,width)
        self.c=rootup(Q(norm_inf(self.C)*norm_inf(self.U),1<<(2*self.bp)))
        self.s=rootup(self.b*Q(max(self.k),1<<self.kp))
        require(ic.F.ndim==2 and len(ic.F)>0 and np.isfinite(ic.F).all(),'Invalid forces')
        self.F=[one_scale(y,self.fscale) for y in ic.F[:,ic.f]]
        self.N0=[];self.u0=[];self.res0=[]
        for f,y in zip(self.F,ic.Y[0]):
            u=dyadic_candidate(y,q)
            for it in range(rounds+1):
                N=self.bar(u)
                r=[v-w for v,w in zip(f,product(self.T,N))]
                if it==rounds:break
                su=ic.lu.solve(np.asarray(to_double(r,self.fscale)))
                u=[v+w for v,w in zip(u,dyadic_candidate(su,q))]
            self.N0.append(N);self.u0.append(u);self.res0.append(norm_range(r,self.fscale)[1])
    def diagnostics(self):
        return dict(n=self.n,ndirection_bits=self.bp,stiffness_bits=self.kp,centre_bits=self.q,corrections=self.rounds,
              inverse_defect_inf=upper(self.rho),approx_inverse_inf=upper(self.h),inverse_bound=upper(self.b),
              max_baseline_r_N=upper(max(self.res0)),reaction_factor=upper(self.c),bar_factor=upper(self.s))
    def bar(self,u):
        return [k*v for k,v in zip(self.k,product(self.B,u))]
    def evaluate(self,I,d,DF,guess):
        """Yield dyadic centres and safe radii for each load row."""
        ic=self.ic
        I=[int(i) for i in I];d=np.asarray(d,dtype=float)
        require(len(I)>0 and d.shape==(len(I),) and len(set(I))==len(I) and min(I)>=0 and max(I)<len(self.k)
                and min(d)>=0 and max(d)<1 and np.isfinite(d).all(),'Invalid prescribed change')
        require(DF.shape==ic.F.shape and np.isfinite(DF).all() and guess.shape==(len(DF),self.n),'Invalid force increments/guess')
        di,db=exact_ints(d);m=Q(max(di),1<<db)
        seq=list(zip(I,di));fs=self.fscale+db
        ii=[ic.pos[i] for i in I]
        rt=np.sqrt(d)
        M=np.eye(len(I))-rt[:,None]*ic.S[np.ix_(ii,ii)]*rt
        W=np.linalg.solve(np.linalg.cholesky(M),(ic.H[:,ii]*rt).T)
        for j,v in enumerate(DF):
            f=one_scale(v[ic.f],fs);c=one_scale(v[ic.c],fs)
            u=dyadic_candidate(guess[j],self.q)
            for it in range(self.rounds+1):
                w=self.bar(u)
                N=[t<<db for t in w]
                for i,a in seq:N[i]-=a*(w[i]+self.N0[j][i])
                r=[s-t for s,t in zip(f,product(self.T,N))]
                if it==self.rounds:break
                rhs=np.asarray(to_double(r,fs))
                su=ic.lu.solve(rhs)+W.T@(W@rhs)
                u=[s+t for s,t in zip(u,dyadic_candidate(su,self.q))]
            R=[s-t for s,t in zip(product(self.U,N),c)]
            rd=norm_range(r,fs)[1]
            a=(rd+m*self.res0[j])/(1-m)
            nr=self.s*(a+m*self.res0[j])
            yield [(u,self.q,self.b*a),(N,self.nscale+db,nr),(R,fs,self.c*nr)],rd

