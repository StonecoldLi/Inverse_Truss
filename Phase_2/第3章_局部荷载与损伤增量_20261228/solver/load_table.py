"""Finite menu of load patterns, a fixed set of outputs, known candidate reductions.
Use either load columns, observation columns, or first-use caching to build the same table.
Internal coordinates and candidate positions are 0-based. Input forces are in N.
"""
from joint_load import np, check, ids_valid, output_index, batchdata, rows, batches, uplift, unit_loads, condensed

class LoadTable:
    """For stable linear trusses only. G optional and associated with given bare bar density."""
    def __init__(self,x,sy,I,S,F,weight=None,choice='auto'):
        B,C,k,K,lu=sy
        self.I=I=ids_valid(I,len(k));self.S=S=output_index(S,B.shape[1])
        check(len(set(S))==len(S),'Duplicate readout')
        f=x['free'];m=len(S);A=rows(B,k,I)
        F=np.asarray(F,float)
        check(F.ndim==2 and len(F)>0 and F.shape[1]==x['xyz_m'].size and np.isfinite(F).all(),'Force array')
        check(choice in ('auto','stations','loads','cache'),'Choice must be auto, loads, stations or cache')
        self.n=len(F)
        t=len(I) if weight is not None else 0
        self.choice=('loads' if self.n+t<=m else 'stations') if choice=='auto' else choice
        self.min_rhs=min(m,self.n+t)
        Y=batches(lu,A.T.toarray())
        G=A@Y
        check(np.max(abs(G-G.T))<1.e-7,'Check work reciprocity')
        self.G=.5*(G+G.T)
        e=np.linalg.eigvalsh(self.G);self.max_g=max(1.,float(e[-1]))
        check(e[0]>=-1.e-8 and e[-1]<=1.+1.e-8,'Invalid influence map')
        self.H=np.ascontiguousarray(Y[S])
        L=uplift(x,I,*weight).T[:,f] if weight is not None else None
        self.L=None
        self.ready=np.ones(self.n,bool)
        self.rhs=len(I)
        def transfer(Q):
            u=batches(lu,Q.T)
            return np.column_stack([u[S].T,(A@u).T])
        if self.choice=='stations':
            self.rhs+=m
            # Work in blocks to avoid an n_dof by n_observed allocation.
            def station_table(v):
                dst=np.empty((len(v),m+len(I)))
                dst[:,m:]=v@Y
                return dst
            sub=np.ascontiguousarray(F[:,f])
            self.V=station_table(sub)
            if L is not None:self.L=station_table(L)
            for i in range(0,m,32):
                cols=S[i:i+32];W=lu.solve(unit_loads(len(f),cols))
                sl=slice(i,i+len(cols))
                self.V[:,sl]=sub@W
                if L is not None:self.L[:,sl]=L@W
        elif self.choice=='loads':
            self.rhs+=self.n+t
            self.V=transfer(F[:,f])
            if L is not None:self.L=transfer(L)
        else:
            self.rhs+=t
            self.V=np.zeros((self.n,m+len(I)))
            self.ready[:]=False
            if L is not None:self.L=transfer(L)
            self._transfer=transfer;self._source=np.ascontiguousarray(F[:,f])
        if self.choice!='cache':
            check(np.isfinite(self.V).all(),'Nonfinite table')
        if self.L is not None:check(np.isfinite(self.L).all(),'Nonfinite gravity response')
    def _fill(self,coeff):
        if self.choice=='cache' and not self.ready.all():
            take=np.flatnonzero((~self.ready)&np.any(coeff!=0.,axis=0))
            if take.size:
                self.V[take]=self._transfer(self._source[take])
                self.ready[take]=True;self.rhs+=len(take)
    def _solve(self,coeff,idx,d,gravity=None,jacobian=False):
        if self.choice=='cache':self._fill(coeff)
        V=coeff@self.V
        return condensed(self.G,self.H,V,self.L,idx,d,gravity,jacobian)
    def batch(self,coeff,idx,d,gravity=None,jacobian=False):
        """coeff: b x n_loads; idx, d: b x n_changes; gravity: b coefficients of bare weight."""
        idx,d=batchdata(idx,d,len(self.I));coeff=np.asarray(coeff,float)
        check(coeff.shape==(len(idx),self.n) and np.isfinite(coeff).all(),'Force coefficients')
        check(self.max_g*d.max()<1.-1.e-8,'Reassemble near loss of a member')
        if gravity is not None:
            gravity=np.asarray(gravity,float)
            check(self.L is not None and gravity.shape==(len(idx),) and np.isfinite(gravity).all(),'Bare-weight data')
        ans=self._solve(coeff,idx,d,gravity,jacobian)
        check(all(np.isfinite(y).all() for y in ans),'Nonfinite result')
        return ans
    def table_bytes(self):
        """Only the numerical response tables. Excludes any retained factor and inputs for cache."""
        return sum(m.nbytes for m in (self.G,self.H,self.V,self.L) if m is not None)

